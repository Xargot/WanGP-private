# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from mcp.server.fastmcp import FastMCP

from shared.mcp.v2 import register_v2


def unrelated_tool():
    """Unrelated session tool."""


class GenerationReceiptTests(unittest.TestCase):
    def setUp(self):
        server = FastMCP("generation receipt")
        self.session = Mock()
        self.session.get_default_settings.return_value = {}
        self.session.get_model_def.side_effect = lambda name: {"vae_block_size": 16} if name == "video" else None
        self.session._ensure_runtime().module.convert_retired_model_type.return_value = None
        self.submit = Mock(return_value={"job_id": "job-1", "done": False})
        jobs = Mock()
        jobs.once.side_effect = lambda _request_id, _payload, submit: submit()
        policy = SimpleNamespace(read_enabled=False, write_enabled=False, virtualize_path=lambda path: path)
        operations = {
            "wangp_generate": self.submit,
            **dict.fromkeys(("wangp_get_media_settings", "wangp_get_job", "wangp_cancel_job", "wangp_notify"), unrelated_tool),
        }
        register_v2(server, self.session, operations, jobs, policy, Mock(), extended=True, defer_wait=True)
        self.addCleanup(server._wangp_pages.close)
        self.generate = server._tool_manager.get_tool("wangp_generate").fn

    def test_returns_receipt_for_model_free_postprocessing(self):
        settings = {"mode": "edit_audio", "audio_source": "audio.wav"}
        self.assertEqual(self.generate(settings=settings)["job_id"], "job-1")
        self.submit.assert_called_once_with(settings, wait=False, event_limit=0)
        self.session.get_model_def.assert_not_called()

    def test_manifest_keeps_canvas_aligned_to_task_order(self):
        settings = {"tasks": [{"params": {"mode": "edit_audio"}}, {"params": {"model_type": "video", "resolution": "129x128"}}]}
        receipt = self.generate(settings=settings)
        self.assertEqual(receipt["job_id"], "job-1")
        self.assertEqual(receipt["canvas"], [None, {"requested": "129x128", "generated": "128x128"}])
        self.submit.assert_called_once_with(settings, wait=False, event_limit=0)

    def test_optional_canvas_failure_cannot_replace_an_accepted_job_receipt(self):
        self.session.get_model_def.side_effect = ValueError("failed to calculate canvas")
        with self.assertLogs("shared.mcp.v2", level="ERROR"):
            receipt = self.generate(settings={"model_type": "video", "resolution": "128x128"})
        self.assertEqual(receipt["job_id"], "job-1")
        self.assertNotIn("canvas", receipt)
