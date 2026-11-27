# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

from shared.remote_llm.base import BackendEvent
from shared.remote_llm.opencode_backend import OpenCodeBackend, _opencode_tools


class PrintedToolCallTests(unittest.TestCase):
    tools = [{"type": "function", "function": {"name": "wangp_toolbox", "parameters": {}}}]
    printed_call = (
        "<tool_call>\n<function=wangp_toolbox>\n<parameter=action>inspect_media</parameter>"
        "\n<parameter=arguments>{\"media_ids\":[\"visual:123\"]}</parameter>\n</function>\n</tool_call>"
    )

    def setUp(self):
        self.backend = OpenCodeBackend({}, toolbox=object())
        self.addCleanup(self.backend.close)
        self.events = []
        self.requests = []
        self.calls = []

    def run_script(self, *steps, should_stop=lambda: False):
        scripted = iter(steps)

        def turn(text, *, on_event, call_tool, **_kwargs):
            self.requests.append(text)
            index = str(len(self.requests))
            answer, execute = next(scripted)
            if execute:
                call_tool("wangp_toolbox", {"action": "inspect_media"})
            on_event(BackendEvent("commentary_delta", answer, {"item_id": index}))
            on_event(BackendEvent("commentary_promote", answer, {"item_id": index}))
            return answer

        def tool(name, args):
            self.calls.append((name, args))
            return {"status": "done"}

        with patch.object(self.backend, "_run_turn", side_effect=turn):
            return self.backend.run_turn("Inspect this image.", system_prompt="", tools=self.tools, images=[],
                                         on_event=self.events.append, call_tool=tool, should_stop=should_stop)

    def test_printed_call_after_thought_reaches_real_tool_on_one_retry(self):
        answer = self.run_script(("Thinking about the tool.\n</think>\n\n" + self.printed_call, False), ("Image inspected.", True))
        self.assertEqual(answer, "Image inspected.")
        self.assertEqual(len(self.requests), 2)
        self.assertIn("registered tool", self.requests[1])
        self.assertNotIn("visual:123", self.requests[1])
        self.assertEqual(self.calls, [("wangp_toolbox", {"action": "inspect_media"})])
        self.assertTrue(any(event.kind == "commentary_remove" and event.data["item_id"] == "1" for event in self.events))
        self.assertFalse(any(event.kind == "commentary_promote" and self.printed_call in event.text for event in self.events))

    def test_repeated_printed_call_stops_with_clear_error(self):
        with self.assertRaisesRegex(RuntimeError, "after one retry"):
            self.run_script((self.printed_call, False), (self.printed_call, False))
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.calls, [])

    def test_no_retry_when_a_real_tool_already_ran(self):
        with self.assertRaisesRegex(RuntimeError, "already ran"):
            self.run_script((self.printed_call, True))
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(self.calls), 1)

    def test_code_samples_and_unknown_tools_pass_through(self):
        fence = chr(96) * 3
        for response in (f"Example:\n{fence}xml\n{self.printed_call}\n{fence}", self.printed_call.replace("wangp_toolbox", "unknown")):
            self.assertEqual(self.run_script((response, False)), response)
        self.assertEqual(len(self.requests), 2)
        self.assertFalse(self.calls)

    def test_cancelled_turn_never_retries(self):
        self.run_script((self.printed_call, False), should_stop=lambda: True)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.calls, [])


class OpenCodeBackendTests(unittest.TestCase):
    def test_opencode_2_grants_wangp_tools_only_when_it_registers_a_bridge(self):
        tool = {"type": "function", "function": {"name": "wangp_list_gallery", "description": "", "parameters": {}}}
        for toolbox, tools in ((None, []), (object(), []), (object(), [tool])):
            with self.subTest(has_toolbox=toolbox is not None, has_tools=bool(tools)):
                backend = OpenCodeBackend({}, toolbox=toolbox)
                self.addCleanup(backend.close)
                with patch.object(backend, "_request", return_value={"data": {"id": "session-1"}}) as request, patch.object(backend, "_start_bridge", return_value="http://localhost/mcp") as start_bridge:
                    backend._ensure_session_v2(tools)
                expected = [{"action": "*", "resource": "*", "effect": "deny"}]
                if tools:
                    expected.append({"action": "wangp_*", "resource": "*", "effect": "allow"})
                    start_bridge.assert_called_once_with(tools)
                else:
                    start_bridge.assert_not_called()
                self.assertEqual(request.call_args_list[0].kwargs["json"]["permissions"], expected)

    def test_opencode_2_restores_a_missing_bridge_on_an_existing_session(self):
        tool = {"type": "function", "function": {"name": "wangp_toolbox", "parameters": {}}}
        backend = OpenCodeBackend({}, toolbox=object())
        self.addCleanup(backend.close)
        backend._api, backend._session_id = 2, "existing"
        backend._bridge = Mock(url="http://127.0.0.1:1/mcp")
        requests = []
        server_states = iter([
            [{"name": "blender", "status": {"status": "connected"}}],
            [{"name": "wangp", "status": {"status": "connecting"}}],
            [{"name": "wangp", "status": {"status": "connected"}}],
        ])

        def request(method, path, **kwargs):
            requests.append((method, path, kwargs))
            return {"data": next(server_states)} if method == "GET" else {}

        with patch.object(backend, "_ensure_server"), patch.object(backend, "_request", side_effect=request):
            backend._ensure_session("instructions", [tool])
        self.assertEqual([(method, path) for method, path, _ in requests],
                         [("GET", "/api/mcp"), ("PUT", "/api/experimental/mcp/wangp"), ("GET", "/api/mcp"), ("GET", "/api/mcp")])
        self.assertEqual(requests[1][2]["json"]["config"]["url"], backend._bridge.url)
        self.assertEqual(backend._session_id, "existing")

    def test_connected_bridge_is_reused_and_toolless_sessions_skip_lookup(self):
        tool = {"type": "function", "function": {"name": "wangp_toolbox", "parameters": {}}}
        backend = OpenCodeBackend({}, toolbox=object())
        self.addCleanup(backend.close)
        backend._api, backend._session_id = 2, "existing"
        backend._bridge = Mock(url="http://127.0.0.1:1/mcp")
        state = {"data": [{"name": "wangp", "status": {"status": "connected"}}]}
        with patch.object(backend, "_ensure_server"), patch.object(backend, "_request", return_value=state) as request:
            backend._ensure_session("instructions", [])
            request.assert_not_called()
            backend._ensure_session("instructions", [tool])
            request.assert_called_once_with("GET", "/api/mcp", timeout=10)

    def test_tools_register_under_names_that_opencode_prefixes_back(self):
        tools = [{"type": "function", "function": {"name": name, "description": name, "parameters": {}}} for name in ("wangp_generate", "mcp_resource")]
        exposed, originals = _opencode_tools(tools)
        self.assertEqual([tool["function"]["name"] for tool in exposed], ["generate", "mcp_resource"])
        self.assertEqual(originals, {"generate": "wangp_generate", "mcp_resource": "mcp_resource"})
        tools.append({"type": "function", "function": {"name": "generate", "description": "A plugin's tool", "parameters": {}}})
        exposed, originals = _opencode_tools(tools)
        self.assertEqual(originals, {"generate": "wangp_generate", "mcp_resource": "mcp_resource", "plugin_generate": "generate"})

    def test_distant_provider_retry_ends_the_turn_with_its_message(self):
        backend = OpenCodeBackend({"model_catalog": [{"provider": "opencode", "model": "free"}]})
        backend._session_id = "session-1"
        backend._ensure_session = lambda *_args: None
        aborted = threading.Event()
        retries = []

        def request(_method, path, **_kwargs):
            if path.endswith("/message"):
                aborted.wait(timeout=5)
                return {}
            aborted.set()
            return True

        class Events:
            encoding = ""

            def raise_for_status(self):
                pass

            def close(self):
                pass

            def iter_lines(self, *, decode_unicode=False):
                yield "data: " + json.dumps({"type": "session.status", "properties": {"sessionID": "session-1", "status": {"type": "retry", "attempt": 1, "message": "Free usage exceeded", "next": (time.time() + 3600) * 1000}}})

        backend._request = request
        with patch("shared.remote_llm.opencode_backend.requests.get", return_value=Events()), self.assertRaisesRegex(RuntimeError, "Free usage exceeded"):
            backend.run_turn("continue", system_prompt="system", tools=[], images=[], on_event=lambda event: retries.append(event.text) if event.kind == "provider_retry" else None, call_tool=lambda *_args: {}, should_stop=lambda: False)
        self.assertTrue(aborted.is_set())
        self.assertEqual(retries, ["Free usage exceeded"])

    def test_a_turn_without_tools_cannot_reach_wangp_tools(self):
        # the server shares WanGP's tools between sessions: a nested inspection calling one would wait on the turn that started it
        requests_made = []

        def request(method, path, **kwargs):
            requests_made.append((method, path, kwargs.get("json")))
            return {"id": "ses_1", "data": {"id": "ses_2"}}

        class Events:
            encoding = ""

            def raise_for_status(self):
                pass

            def close(self):
                pass

            def iter_lines(self, *, decode_unicode=False):
                return iter(())

        for tools, allowed in (([], False), ([{"type": "function", "function": {"name": "wangp_generate", "description": "", "parameters": {}}}], True)):
            backend = OpenCodeBackend({"model_catalog": [{"provider": "opencode", "model": "free"}]})
            backend._session_id, backend._ensure_session, backend._request = "ses_1", lambda *_args: None, request
            requests_made.clear()
            with patch("shared.remote_llm.opencode_backend.requests.get", return_value=Events()):
                backend.run_turn("look", system_prompt="system", tools=tools, images=[], on_event=lambda _event: None, call_tool=lambda *_args: {}, should_stop=lambda: False)
            body = next(body for _method, path, body in requests_made if path.endswith("/message"))
            self.assertEqual(body["tools"], {"*": False, "wangp_*": allowed})
        for toolbox, tools, effects in ((None, [], ["deny"]), (object(), [{"type": "function", "function": {"name": "wangp_generate", "description": "", "parameters": {}}}], ["deny", "allow"])):
            backend = OpenCodeBackend({}, toolbox=toolbox)
            backend._api, backend._request, backend._start_bridge = 2, request, lambda _tools: "http://127.0.0.1:1/mcp"
            requests_made.clear()
            backend._ensure_session_v2(tools)
            self.assertEqual([rule["effect"] for rule in requests_made[0][2]["permissions"]], effects)

    def test_opencode_2_turn_follows_the_session_events(self):
        backend = OpenCodeBackend({"provider": "fake", "model": "scripted", "model_catalog": [{"provider": "fake", "model": "scripted", "context_window": 32000}]})
        backend._api, backend._session_id = 2, "ses_1"
        backend._ensure_session = lambda *_args: None
        calls = []

        def request(method, path, **kwargs):
            calls.append((method, path, kwargs.get("json")))
            return {}

        def event(kind, **data):
            return "data: " + json.dumps({"type": kind, "data": {"sessionID": "ses_1", **data}})

        stream = [event("server.connected"), event("session.step.started", assistantMessageID="msg_a", model={"id": "scripted", "providerID": "fake"}),
                  event("session.text.delta", assistantMessageID="msg_a", ordinal=0, delta="Calling a tool."), event("session.step.ended", assistantMessageID="msg_a", finish="tool-calls", tokens={"input": 90, "output": 5, "reasoning": 0, "cache": {"read": 0, "write": 0}}),
                  event("session.step.started", assistantMessageID="msg_b", model={"id": "scripted", "providerID": "fake"}), event("session.text.delta", assistantMessageID="msg_b", ordinal=0, delta="Done: "),
                  event("session.text.ended", assistantMessageID="msg_b", ordinal=0, text="Done: café."), event("session.text.delta", sessionID="ses_other", assistantMessageID="msg_x", ordinal=0, delta="another session"),
                  event("session.step.ended", assistantMessageID="msg_b", finish="stop", tokens={"input": 120, "output": 12, "reasoning": 0, "cache": {"read": 0, "write": 0}}), event("session.execution.succeeded")]

        class Events:
            encoding = ""

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self, *, chunk_size=512, decode_unicode=False):
                yield from stream

        backend._request = request
        events = []
        with patch("shared.remote_llm.opencode_backend.requests.get", return_value=Events()):
            answer = backend.run_turn("go", system_prompt="system", tools=[], images=[], on_event=events.append, call_tool=lambda *_args: {}, should_stop=lambda: False)
        self.assertEqual(answer, "Done: café.")
        self.assertEqual([(event.kind, event.text) for event in events if event.kind == "commentary_promote"], [("commentary_promote", "Done: café.")])
        self.assertEqual("".join(event.text for event in events if event.kind == "commentary_delta"), "Calling a tool.Done: café.")
        self.assertEqual([event.data["context_window"] for event in events if event.kind == "usage"], [32000, 32000])
        self.assertEqual([path for _method, path, _body in calls], ["/api/experimental/session/ses_1/instructions/entries/wangp", "/api/session/ses_1/prompt"])
        self.assertIn("system", calls[0][2]["value"])
        self.assertEqual(calls[1][2], {"text": "go"})

    def test_sse_is_decoded_as_utf8(self):
        class Response:
            encoding = "ISO-8859-1"

            def iter_lines(self, *, decode_unicode=False):
                payload = "data: I’ll generate café images.".encode("utf-8")
                yield payload.decode(self.encoding) if decode_unicode else payload

        response = Response()
        self.assertEqual(list(OpenCodeBackend._utf8_sse_lines(response)), ["data: I’ll generate café images."])
        self.assertEqual(response.encoding, "utf-8")

    def test_opencode_2_stop_returns_partial_text_without_a_terminal_event(self):
        backend = OpenCodeBackend({})
        self.addCleanup(backend.close)
        backend._api, backend._session_id = 2, "ses_1"
        calls, events = [], []
        release, closed = threading.Event(), threading.Event()

        def request(_method, path, **_kwargs):
            calls.append(path)
            return {}

        class Events:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def raise_for_status(self):
                pass

            def iter_lines(self, **_kwargs):
                yield 'data: {"type":"server.connected"}'
                yield 'data: {"type":"session.step.started","data":{"sessionID":"ses_1","assistantMessageID":"msg_1"}}'
                yield 'data: {"type":"session.text.delta","data":{"sessionID":"ses_1","assistantMessageID":"msg_1","delta":"Partial reply."}}'
                release.wait(2)
                closed.set()

        backend._request = request
        module = "shared.remote_llm.opencode_backend"
        try:
            with patch(f"{module}.requests.get", return_value=Events()), patch(f"{module}.OPENCODE_STOP_GRACE_S", 0.05, create=True):
                answer = backend._run_turn_v2("go", "", [], events.append, lambda: bool(events))
            self.assertFalse(closed.is_set())
        finally:
            release.set()
        self.assertEqual(answer, "Partial reply.")
        self.assertEqual(calls, ["/api/session/ses_1/prompt", "/api/session/ses_1/interrupt"])
        self.assertEqual([event.text for event in events if event.kind == "commentary_promote"], ["Partial reply."])

    def test_stop_aborts_without_reverting_session_history(self):
        backend = OpenCodeBackend({"model_catalog": [{"provider": "openai", "model": "gpt"}]})
        backend._session_id = "session-1"
        backend._ensure_session = lambda *_args: None
        aborted = threading.Event()
        calls = []

        def request(method, path, **kwargs):
            calls.append((method, path, kwargs.get("json")))
            if path.endswith("/message"):
                aborted.wait(timeout=2)
                return {}
            if path.endswith("/abort"):
                aborted.set()
                return True
            raise AssertionError(f"Unexpected OpenCode request: {method} {path}")

        backend._request = request
        with patch("shared.remote_llm.opencode_backend.requests.get", side_effect=RuntimeError("no event stream")):
            backend.run_turn("continue", system_prompt="system", tools=[], images=[], on_event=lambda _event: None, call_tool=lambda *_args: {}, should_stop=lambda: True)

        message_body = next(body for _method, path, body in calls if path.endswith("/message"))
        self.assertNotIn("messageID", message_body)
        self.assertTrue(any(path.endswith("/abort") for _method, path, _body in calls))
        self.assertFalse(any(path.endswith("/revert") for _method, path, _body in calls))
        self.assertEqual(backend._session_id, "session-1")


if __name__ == "__main__":
    unittest.main()
