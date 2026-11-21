# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from jsonschema import Draft202012Validator
from mcp.server.fastmcp import FastMCP

from shared.mcp.v2 import register_v2


class ValidatedGenerationTests(unittest.TestCase):
    def make_tools(self, *, deepy_help=True):
        server = FastMCP("test")
        session = Mock()
        session.get_default_settings.return_value = {}
        session.get_model_def.return_value = {"audio_only": True}
        session.get_model_metadata.return_value = {}
        session._ensure_runtime().module.get_model_custom_settings.return_value = [{"id": "b"}]
        validate = Mock(return_value={"valid": True, "submitted": False})
        generate = Mock(return_value={"job_id": "job-1", "done": False})
        self.template = Mock()
        jobs = Mock()
        receipts = {}

        def once(request_id, payload, submit):
            if request_id in receipts:
                return {**receipts[request_id], "reused": True}
            result = submit()
            if request_id is not None:
                receipts[request_id] = result
            return result

        jobs.once.side_effect = once

        def unused():
            """Unrelated session tool."""

        policy = SimpleNamespace(read_enabled=False, write_enabled=False, virtualize_path=lambda path: path)
        operations = {
            "wangp_validate": validate,
            "wangp_generate": generate,
            "wangp_get_deepy_template_settings": self.template,
            **dict.fromkeys(("wangp_get_media_settings", "wangp_get_job", "wangp_cancel_job", "wangp_notify"), unused),
        }
        register_v2(server, session, operations, jobs, policy, Mock(),
                    deepy_help=deepy_help, extended=True, defer_wait=True)
        self.addCleanup(server._wangp_pages.close)
        return server._tool_manager.get_tool("wangp_validate"), server._tool_manager.get_tool("wangp_generate"), validate, generate, jobs

    def test_submit_uses_original_validated_payload_and_retries_same_job(self):
        validator, generator, validate, generate, jobs = self.make_tools()
        settings = {"template": "gen_video", "prompt": "Original shot", "custom_settings": {"a": 3}}
        template = {"settings": {"model_type": "original", "prompt": "Example", "custom_settings": {"b": 4}}, "general_properties_active": False}
        self.template.return_value = template
        validated = validator.fn(settings=settings)
        self.assertFalse(validated["submitted"])
        self.assertEqual(validated["next_call"], {"tool": "wangp_generate", "arguments": {"validation_id": validated["validation_id"]}})
        validate_called_with = validate.call_args.args[0]
        settings["custom_settings"]["a"] = 99
        template["settings"]["model_type"] = "changed"
        template["settings"]["custom_settings"]["b"] = 99
        first = generator.fn(**validated["next_call"]["arguments"])
        retry = generator.fn(**validated["next_call"]["arguments"])
        expected = {"model_type": "original", "prompt": "Original shot", "custom_settings": {"a": 3, "b": 4}}
        self.assertEqual(validate_called_with, expected)
        generate.assert_called_once_with(expected, wait=False, event_limit=0)
        self.assertEqual(first["job_id"], retry["job_id"])
        self.assertTrue(retry["reused"])
        self.assertEqual(jobs.once.call_args_list[0].args[:2], jobs.once.call_args_list[1].args[:2])
        self.template.assert_called_once_with("gen_video", "default")

    def test_only_successful_generation_validation_issues_an_id(self):
        validator, generator, validate, generate, _jobs = self.make_tools()
        validate.return_value = {"valid": False, "submitted": False}
        self.assertNotIn("validation_id", validator.fn(settings={"prompt": "Missing target"}))
        validate.return_value = {"valid": True, "submitted": False}
        self.assertNotIn("validation_id", validator.fn(media="visual:1", process="upscale", parameters={}))
        with self.assertRaisesRegex(ValueError, "Unknown validation_id"):
            generator.fn(validation_id="invented")
        generate.assert_not_called()

    def test_id_cannot_modify_settings_or_be_used_in_another_conversation(self):
        validator, generator, _validate, generate, _jobs = self.make_tools()
        settings = {"model_type": "chosen", "prompt": "Original shot"}
        validation_id = validator.fn(settings=settings)["validation_id"]
        for extra in ({"settings": settings}, {"request_id": "user-request"}, {"action": "generate"}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "by itself"):
                generator.fn(validation_id=validation_id, **extra)
        _validator, other_generator, _validate, other_generate, _jobs = self.make_tools()
        with self.assertRaisesRegex(ValueError, "Unknown validation_id"):
            other_generator.fn(validation_id=validation_id)
        generate.assert_not_called()
        other_generate.assert_not_called()

    def test_batch_snapshot_and_external_direct_generation_remain_supported(self):
        validator, generator, _validate, generate, _jobs = self.make_tools()
        settings = [{"model_type": "chosen", "prompt": "Shot 1"}, {"model_type": "chosen", "prompt": "Shot 2"}]
        validated = validator.fn(settings=settings)
        generator.fn(validation_id=validated["validation_id"])
        generate.assert_called_once_with(settings, wait=False, event_limit=0)
        external_validator, external_generator, _validate, external_generate, _jobs = self.make_tools(deepy_help=False)
        self.assertNotIn("validation_id", external_validator.fn(settings=settings))
        self.assertNotIn("validation_id", external_generator.parameters["properties"])
        external_generator.fn(settings=settings)
        external_generate.assert_called_once_with(settings, wait=False, event_limit=0)

    def test_deepy_tool_schemas_accept_legacy_queue_shapes_and_reject_a_missing_selector(self):
        validator, generator, _validate, _generate, _jobs = self.make_tools()
        original = {"model_type": "video", "prompt": "Shot 1"}
        for tool in (validator, generator):
            schema = Draft202012Validator(tool.parameters)
            for saved in ({"params": original}, {"settings": original}, {"tasks": [{"params": original}]}, [{"params": original}]):
                with self.subTest(tool=tool.name, saved=saved):
                    schema.validate({"settings": saved})
            self.assertFalse(schema.is_valid({"settings": {"model_typo": "video", "prompt": "Shot 1"}}))
