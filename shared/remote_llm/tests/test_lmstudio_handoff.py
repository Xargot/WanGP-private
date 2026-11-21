# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, call, patch

from shared.remote_llm import lmstudio_handoff as handoff
from shared.remote_llm.opencode_backend import OpenCodeBackend


PROFILE = {"base_url": "http://127.0.0.1:4096", "provider": "lmstudio", "model": "selected"}
CONFIG = {"deepy_enabled": 1, "deepy_type": "prime", "llm_engines": {"deepy": "opencode", "profiles": {"opencode": PROFILE}}}
CONNECTION = ("http://127.0.0.1:1234", {})
LOADED = {"models": [{"key": "selected", "loaded_instances": [{"id": "selected-id"}]},
                     {"key": "unrelated", "loaded_instances": [{"id": "other-id"}]}]}
UNLOADED = {"models": [{"key": "selected", "loaded_instances": []}, LOADED["models"][1]]}


class LMStudioHandoffTests(unittest.TestCase):
    def test_open_code_provider_discovery_can_lag_server_startup(self):
        backend = Mock(base_url=PROFILE["base_url"], _api=2)
        provider = Mock(status_code=200)
        provider.json.return_value = {"data": {"id": "lmstudio", "settings": {"baseURL": "http://localhost:4321/v1"}}}
        with patch.object(handoff.requests, "get", side_effect=[Mock(status_code=404), provider]) as get, patch.object(handoff.time, "sleep"):
            self.assertEqual(handoff._native_connection(backend), ("http://localhost:4321", {}))
        self.assertEqual(get.call_count, 2)

    def test_unload_waits_for_instance_and_vram_before_loading_generation(self):
        memory = Mock(side_effect=[100, 200, 100, 300])
        with patch.object(handoff, "_native_request", side_effect=[LOADED, {"instance_id": "selected-id"}, LOADED, UNLOADED, UNLOADED]) as request, patch.object(handoff.time, "sleep"):
            handoff._unload_model(CONNECTION, "selected", memory)
        self.assertEqual(request.call_args_list, [
            call(CONNECTION, ""), call(CONNECTION, "/unload", {"instance_id": "selected-id"}),
            call(CONNECTION, ""), call(CONNECTION, ""), call(CONNECTION, ""),
        ])

    def test_unload_without_confirmed_cuda_release_refuses_generation(self):
        with patch.object(handoff, "_native_request", side_effect=[LOADED, {"instance_id": "selected-id"}, UNLOADED]), patch.object(handoff, "_RELEASE_TIMEOUT", 0):
            with self.assertRaisesRegex(RuntimeError, "CUDA memory"):
                handoff._unload_model(CONNECTION, "selected", lambda: 100)

    def test_unload_can_race_lm_studio_idle_eviction(self):
        memory = Mock(side_effect=[100, 200])
        with patch.object(handoff, "_native_request", side_effect=[LOADED, RuntimeError("HTTP 404"), UNLOADED, UNLOADED]):
            handoff._unload_model(CONNECTION, "selected", memory)

    def test_exact_instance_wins_over_sibling_and_ambiguous_key_is_rejected(self):
        models = {"models": [{"key": "selected", "loaded_instances": [{"id": "selected"}, {"id": "sibling"}]}]}
        remaining = {"models": [{"key": "selected", "loaded_instances": [{"id": "sibling"}]}]}
        with patch.object(handoff, "_native_request", side_effect=[models, {"instance_id": "selected"}, remaining]) as request:
            handoff._unload_model(CONNECTION, "selected", lambda: None)
        self.assertEqual(request.call_args_list[1], call(CONNECTION, "/unload", {"instance_id": "selected"}))
        ambiguous = {"models": [{"key": "selected", "loaded_instances": [{"id": "first-custom"}, {"id": "sibling"}]}]}
        with patch.object(handoff, "_native_request", return_value=ambiguous) as request:
            with self.assertRaisesRegex(RuntimeError, "multiple instances"):
                handoff._unload_model(CONNECTION, "selected", lambda: None)
        request.assert_called_once()

    def test_generation_does_not_resolve_or_unload_for_other_providers(self):
        config = {**CONFIG, "llm_engines": {"deepy": "opencode", "profiles": {"opencode": {**PROFILE, "provider": "ollama"}}}}
        with patch.object(handoff, "_native_connection") as native:
            with self._generation(config) as ready:
                self.assertTrue(ready)
        native.assert_not_called()

    def _generation(self, config=CONFIG, release_generator=lambda: None):
        return handoff.generation_vram_handoff(config, should_stop=lambda: False, free_vram=lambda: None, release_generation_vram=release_generator, report=lambda _msg: None)

    def test_tool_can_start_generation_but_open_code_cannot_resume_until_it_ends(self):
        tool_started, finish_tool, tool_returning = (threading.Event() for _ in range(3))
        generation_claimed, finish_generation = threading.Event(), threading.Event()
        request_entered = threading.Event()

        def call_tool(_name, _args):
            tool_started.set()
            finish_tool.wait(4)
            tool_returning.set()
            return {"status": "done"}

        def queue():
            with self._generation() as ready:
                self.assertTrue(ready)
                generation_claimed.set()
                self.assertTrue(finish_generation.wait(4))

        def second_turn():
            with handoff.lmstudio_inference(PROFILE, call_tool, lambda: False):
                request_entered.set()

        with patch.object(handoff, "_native_connection", return_value=CONNECTION), patch.object(handoff, "_unload_model") as unload, ThreadPoolExecutor(max_workers=3) as pool:
            with handoff.lmstudio_inference(PROFILE, call_tool, lambda: False) as tool:
                gen = pool.submit(queue)
                self.assertFalse(generation_claimed.wait(0.1))
                callback = pool.submit(tool, "wangp_generate", {})
                self.assertTrue(tool_started.wait(1))
                self.assertTrue(generation_claimed.wait(1))
                unload.assert_called_once()
                pending = pool.submit(second_turn)
                finish_tool.set()
                self.assertTrue(tool_returning.wait(1))
                self.assertFalse(request_entered.wait(0.1))
                self.assertFalse(callback.done())
                finish_generation.set()
                self.assertEqual(callback.result(2), {"status": "done"})
                gen.result(2)
                pending.result(2)
        self.assertTrue(request_entered.is_set())

    def test_aborted_generation_releases_guard_and_inline_enhancement_yields_gpu(self):
        actions = []
        with patch.object(handoff, "_native_connection", return_value=CONNECTION), patch.object(handoff, "_unload_model", side_effect=lambda *_: actions.append("unload Deepy")):
            with self.assertRaisesRegex(RuntimeError, "test abort"):
                with self._generation(release_generator=lambda: actions.append("unload generator")):
                    with handoff.lmstudio_inference(PROFILE, lambda *_: {}, lambda: False):
                        actions.append("enhance")
                    raise RuntimeError("test abort")
        self.assertEqual(actions, ["unload Deepy", "unload generator", "enhance", "unload Deepy", "unload generator"])
        self.assertTrue(handoff._handoff.inference_allowed())

    def test_cancelled_open_code_turn_does_not_send_a_prompt_while_generation_owns_gpu(self):
        backend = OpenCodeBackend(PROFILE)
        self.addCleanup(backend.close)
        with patch.object(handoff, "_native_connection", return_value=CONNECTION), patch.object(handoff, "_unload_model"), patch.object(backend, "_run_turn") as dispatch, ThreadPoolExecutor(max_workers=1) as pool:
            with self._generation():
                result = pool.submit(backend.run_turn, "request", system_prompt="", tools=[], images=[], on_event=lambda _: None, call_tool=lambda *_: {}, should_stop=lambda: True)
                self.assertEqual(result.result(2), "")
        dispatch.assert_not_called()
