# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import ast
from contextlib import ExitStack, contextmanager
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class _WorkerStayedPaused(BaseException):
    pass


class GenerationQueueTests(unittest.TestCase):
    def test_headless_api_holds_the_vram_handoff_for_the_job(self):
        from shared.api_cli import _run_tasks_worker

        for ready, expected in ((True, ["handoff", "job-1", "job-2", "release"]), (False, ["handoff", "release"])):
            with self.subTest(ready=ready):
                events = []
                tasks = [{"id": "job-1"}, {"id": "job-2"}]
                session = SimpleNamespace(_state={"gen": {"queue": tasks.copy()}}, _job_lock=threading.Lock())

                @contextmanager
                def handoff(gen, _status):
                    events.append("handoff")
                    if not ready:
                        gen["abort"] = True
                    try:
                        yield ready
                    finally:
                        events.append("release")

                def generate(task, send_cmd, plugin_data, *, model_type, state):
                    events.append(task["id"])
                    return True

                wgp = SimpleNamespace(generate_media=generate, validate_task=lambda *_: ({"model_type": "video"}, None),
                                      _is_edit_task_params=lambda *_: False, _generation_vram_handoff=handoff)
                stream = SimpleNamespace(output_queue=Mock())
                job = SimpleNamespace(cancel_requested=False)
                summary = {"errors": [], "failed_tasks": 0, "successful_tasks": 0}
                with ExitStack() as stack:
                    _run_tasks_worker(session, wgp, tasks, stream, job, summary, stack)
                self.assertEqual(events, expected)
                self.assertEqual(summary["successful_tasks"], 2 if ready else 0)

    def test_paused_queue_exits_without_starting_the_next_job(self):
        # Importing wgp starts the application. Exercise the production worker with inert dependencies.
        path = Path(__file__).resolve().parents[3] / "wgp.py"
        parsed = ast.parse(path.read_bytes(), filename=str(path))
        process = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "_process_tasks")
        source = compile(ast.Module(body=[process], type_ignores=[]), str(path), "exec")
        for signal in ("stop", "shutdown", "clear"):
            with self.subTest(signal=signal):
                job = {"id": 1, "params": {"model_type": "video"}}
                gen = {"queue": [job], "queue_paused_for_edit": True}
                running = Mock()
                run = SimpleNamespace(aborted=False, interrupted=False)
                run.interrupt = Mock(side_effect=lambda *_: setattr(run, "interrupted", True))
                render = Mock()
                namespace = {
                    "get_gen_info": lambda _: gen,
                    "set_main_generation_running": running,
                    "notifications": Mock(start_queue=Mock(return_value=run)),
                    "set_generation_state": Mock(),
                    "get_task_status_text": lambda _: "Pending",
                    "quitting_app": False,
                    "server_config": {"notification_sound_enabled": 0},
                    "service_for": lambda _: None,
                    "format_time": lambda _: "0 seconds",
                    "record_queue_error": Mock(),
                    "lock": threading.Lock(),
                    "gr": Mock(),
                    "generate_media": render,
                }

                def signal_on_wait():
                    if signal == "stop":
                        gen["abort"] = True
                    elif signal == "shutdown":
                        namespace["quitting_app"] = True
                    else:
                        gen["queue"].clear()

                pause = Mock(side_effect=[None, _WorkerStayedPaused("queue ignored the stop condition")])
                def sleep(delay):
                    pause(delay)
                    signal_on_wait()

                namespace["time"] = SimpleNamespace(time=lambda: 0, sleep=sleep)
                exec(source, namespace)
                with patch("shared.utils.thread_utils.async_run_in", side_effect=lambda _name, worker: worker()):
                    list(namespace["_process_tasks"]({}))

                pause.assert_called_once_with(0.5)
                render.assert_not_called()
                namespace["record_queue_error"].assert_not_called()
                self.assertEqual(gen["queue"], [] if signal == "clear" else [job])
                self.assertFalse(gen.get("abort", False))
                self.assertFalse(running.call_args.args[1])
                self.assertEqual(run.interrupted, signal == "stop")
