# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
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
        tool_ui_settings = {"use_template_properties": True}
        session._state = {"assistant_session": SimpleNamespace(tool_ui_settings=tool_ui_settings)}
        self.session = session
        self.server = server
        validate = Mock(return_value={"valid": True, "submitted": False})
        generate = Mock(return_value={"job_id": "job-1", "done": False})
        self.template = Mock()
        self.model_settings = Mock()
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
            "wangp_model_settings": self.model_settings,
            **dict.fromkeys(("wangp_get_media_settings", "wangp_get_job", "wangp_cancel_job", "wangp_notify"), unused),
        }
        register_v2(server, session, operations, jobs, policy, lambda: SimpleNamespace(session=session._state["assistant_session"]),
                    deepy_help=deepy_help, extended=True, defer_wait=True)
        self.addCleanup(server._wangp_pages.close)
        return server._tool_manager.get_tool("wangp_validate"), server._tool_manager.get_tool("wangp_generate"), validate, generate, jobs

    def test_prepare_selects_compatible_model_and_submits_validated_settings_once(self):
        _, generator, validate, generate, _ = self.make_tools()
        self.template.return_value = {"settings": {"model_type": "text", "prompt": "example"}, "general_properties_active": False}
        text = {"model_type": "text", "name": "Text", "main_output": ["video"], "accelerated": "native", "capabilities": {"text_to_video": True}}
        continuation = {"model_type": "extend", "name": "Extend", "main_output": ["video"], "accelerated": "none", "capabilities": {"video_continuation": True}}
        models = {item["model_type"]: item for item in (text, continuation)}
        self.session.get_model_metadata.side_effect = models.get
        self.session.list_model_metadata.return_value = list(models.values())
        self.session.get_model_def.side_effect = lambda model: {"image_prompt_types_allowed": "V"} if model == "extend" else {}
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        result = prepare.fn(workflow="continue", prompt="The mage lands", media="visual:e1", duration="10s")
        self.assertTrue(result["valid"])
        self.assertFalse(result["submitted"])
        self.assertEqual(result["selection"]["model_type"], "extend")
        settings = validate.call_args.args[0]
        self.assertEqual((settings["model_type"], settings["video_source"], settings["video_length"]), ("extend", "visual:e1", "10s"))
        generate.assert_not_called()
        generator.fn(**result["next_call"]["arguments"])
        generator.fn(**result["next_call"]["arguments"])
        generate.assert_called_once_with(settings, wait=False, event_limit=0)

    def test_prepare_keeps_an_explicit_incompatible_model_and_guides_recovery(self):
        _, _, validate, generate, _ = self.make_tools()
        self.session.get_model_metadata.return_value = {"model_type": "text", "main_output": ["video"], "capabilities": {"text_to_video": True}}
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        result = prepare.fn(workflow="continue", prompt="Continue it", model="text", media="visual:e1")
        self.assertFalse(result["valid"])
        self.assertFalse(result["submitted"])
        self.assertEqual(result["field"], "model")
        self.assertIn("continue", result["hint"])
        self.assertNotIn("next_call", result)
        validate.assert_not_called()
        generate.assert_not_called()

    def test_singularity_v2_pruned_is_searchable_and_keeps_the_requested_checkpoint(self):
        from shared.gradio.model_selector_toolbar import _search_results

        _, _, validate, generate, _ = self.make_tools()
        target = "minimax_h3_singularity_v2_pruned"
        defaults = Path(__file__).resolve().parents[3] / "defaults"
        variants = {}
        for model_type in ("minimax_h3_ref2va", "minimax_h3_ref2va_pruned", "minimax_h3_singularity_v2", target):
            variants[model_type] = json.loads((defaults / f"{model_type}.json").read_text(encoding="utf-8"))["model"]
        toolbar = SimpleNamespace(transformer_types=[], displayed_model_types=list(variants), transformer_type="minimax_h3_ref2va_pruned",
                                  families_infos={"minimax_h3": (0, "MiniMax H3")},
                                  get_model_family=lambda *_args, **_kwargs: "minimax_h3",
                                  get_parent_model_type=lambda model: variants[model]["architecture"],
                                  get_model_name=lambda model: variants[model]["name"])
        name = "MiniMax H3 Singularity V2 Pruned 20B"
        self.assertEqual([row["model_type"] for row in _search_results(toolbar, {}, name)], [target])
        records = {key: {"model_type": key, "name": info["name"], "main_output": ["video"],
                         "capabilities": {"text_to_video": True}} for key, info in variants.items()}
        self.session.get_model_metadata.side_effect = records.get
        self.session.list_model_metadata.return_value = list(records.values())
        self.session.get_model_def.side_effect = variants.get
        validate.return_value = {"valid": True, "tasks": [{"availability": {"available": False}}]}
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        for query in (name, "Singularity V2 Pruned", "MiniMax H3 Singularity V2 Ref2VA Pruned 20B", target):
            with self.subTest(query=query):
                result = prepare.fn(prompt="A shot", model=query, priority="balanced")
                self.assertTrue(result["valid"])
                self.assertEqual(result["selection"]["model_type"], target)
                self.assertEqual(validate.call_args.args[0]["model_type"], target)
        validate.reset_mock()
        result = prepare.fn(prompt="A shot", model="Minimax H3 Singularity V2")
        self.assertFalse(result["valid"])
        self.assertIn("ambiguous", result["error"])
        validate.assert_not_called()
        generate.assert_not_called()

    def test_named_singularity_speed_uses_declared_four_step_profile(self):
        _, generate_tool, validate, generate, _ = self.make_tools()
        root = Path(__file__).resolve().parents[3]
        model_type = "minimax_h3_singularity_v2_pruned"
        model = json.loads((root / "defaults" / f"{model_type}.json").read_text(encoding="utf-8"))["model"]
        profile_id = model["speed_accelerator_profile"]
        profile = json.loads((root / "profiles" / profile_id.split(":", 1)[1]).read_text(encoding="utf-8"))
        self.session.get_model_metadata.return_value = {"model_type": model_type, "name": model["name"],
            "main_output": ["video"], "capabilities": {"video_continuation": True, "reference_videos": True, "audio_output": True}}
        self.session.get_model_def.return_value = {**model, "image_prompt_types_allowed": "V",
            "source_reference_excerpt": {"video_prompt_type": "V1-U", "custom_settings": {"h3_video_excerpt_positions": "end"}}}
        self.session.get_default_settings.side_effect = lambda _: {"num_inference_steps": 20, "guidance_phases": 1}
        self.model_settings.return_value = {"type": "accelerator profile", "content": profile.copy()}
        self.session._state["assistant_session"].tool_ui_settings["model_speed"] = "fast"
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        request = {"prompt": "Continue the shot", "workflow": "continue", "media": "visual:source",
                   "reference_video": "source", "require_audio": True, "duration": "5s", "model": model_type}

        result = prepare.fn(**request)
        self.assertTrue(result["valid"])
        self.assertEqual(result["selection"]["profile"], profile_id)
        self.model_settings.assert_called_once_with(model_type, profile_id)
        settings = validate.call_args.args[0]
        self.assertEqual({key: settings[key] for key in profile}, profile)
        self.assertEqual((settings["model_type"], settings["video_length"], settings["video_source"], settings["video_prompt_type"]),
                         (model_type, "5s", "visual:source", "V1-U"))
        generate_tool.fn(**result["next_call"]["arguments"])
        generate.assert_called_once_with(settings, wait=False, event_limit=0)

        for priority in ("balanced", "quality"):
            result = prepare.fn(**request, priority=priority)
            self.assertTrue(result["valid"])
            self.assertNotIn("profile", result["selection"])
            self.assertEqual(validate.call_args.args[0]["num_inference_steps"], 20)

        validate.reset_mock(return_value=True)
        validate.return_value = {"valid": False, "diagnostics": [{"severity": "error", "message": "Profile is incompatible"}]}
        result = prepare.fn(**request, priority="speed")
        self.assertFalse(result["valid"])
        self.assertNotIn("next_call", result)
        validate.assert_called_once()
        self.assertEqual(validate.call_args.args[0]["num_inference_steps"], 4)

    def test_prepare_uses_default_reference_mode_and_rejects_wrong_media_kind(self):
        _, _, validate, generate, _ = self.make_tools()
        self.template.return_value = {"settings": {"model_type": "ref", "prompt": "example"}, "general_properties_active": False}
        self.session.get_model_metadata.return_value = {"model_type": "ref", "main_output": ["video"], "capabilities": {"reference_videos": True}}
        self.session.get_model_def.return_value = {"guide_custom_choices": {"choices": [("Control", "VU"), ("One reference", "V-U")]}}
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        args = {"workflow": "video_reference", "prompt": "A new scene", "media": "visual:e1", "template": "gen_video_with_refs"}
        validate.return_value = {"valid": True, "submitted": False, "tasks": [{"inputs": [{"role": "video_guide", "media_type": "audio"}]}]}
        wrong_kind = prepare.fn(**args)
        self.assertFalse(wrong_kind["valid"])
        self.assertEqual(wrong_kind["field"], "media")
        self.assertNotIn("next_call", wrong_kind)
        validate.return_value["tasks"][0]["inputs"][0]["media_type"] = "video"
        result = prepare.fn(**args)
        self.assertTrue(result["valid"])
        self.assertEqual(result["selection"]["template"], "gen_video_with_refs/default")
        self.assertEqual(result["selection"]["reason"], "Requested template")
        settings = validate.call_args.args[0]
        self.assertEqual((settings["video_guide"], settings["video_prompt_type"]), ("visual:e1", "V-U"))
        self.assertNotIn("video_source", settings)
        generate.assert_not_called()

    def test_prepare_asks_for_priority_once_before_automatic_selection(self):
        _, _, validate, generate, _ = self.make_tools()
        self.session._state["assistant_session"].tool_ui_settings["model_speed"] = "ask"
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        result = prepare.fn(prompt="A shot")
        self.assertEqual(result["choices"], ["speed", "balanced", "quality"])
        self.assertEqual(result["field"], "priority")
        self.assertNotIn("next_call", result)
        validate.assert_not_called()
        generate.assert_not_called()
        model = {"model_type": "fast", "name": "Fast", "main_output": ["video"], "accelerated": "native",
                 "capabilities": {"text_to_video": True}}
        self.session.get_model_def.return_value = {}
        self.session.list_model_metadata.return_value = [model]
        result = prepare.fn(prompt="A shot", priority="speed")
        self.assertTrue(result["valid"])
        self.assertEqual(result["selection"]["priority"], "speed")
        validate.assert_called_once()

    def test_continue_with_same_reference_and_audio_uses_only_compatible_local_models(self):
        _, generate_tool, validate, generate, _ = self.make_tools()
        full = {"video_continuation": True, "reference_videos": True, "audio_output": True}
        records = [
            {"model_type": name, "name": f"{index} {name}", "main_output": ["video"], "accelerated": "native",
             "capabilities": {**full, **overrides}}
            for index, (name, overrides) in enumerate([("silent", {"audio_output": False}), ("missing", {}), ("invalid", {}), ("ready", {})])
        ]
        self.session.list_model_metadata.return_value = records
        self.session.get_model_def.return_value = {"image_prompt_types_allowed": "V",
            "source_reference_excerpt": {"video_prompt_type": "V1-U", "custom_settings": {"reference_positions": "end"}}}

        def preflight(settings, *_):
            model = settings["model_type"]
            if model == "invalid":
                return {"valid": False, "diagnostics": [{"severity": "error", "message": "Unsupported canvas"}]}
            return {"valid": True, "tasks": [{"availability": {"available": model != "missing"}}]}

        validate.side_effect = preflight
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        result = prepare.fn(prompt="Continue the original scene", workflow="continue", media="visual:src", reference_video="source",
                            family="minimax_h3", priority="speed", require_audio=True, duration="5s", fps=24)
        self.assertTrue(result["valid"])
        self.assertEqual([call.args[0]["model_type"] for call in validate.call_args_list], ["missing", "invalid", "ready"])
        self.session.list_model_metadata.assert_called_once_with(main_output="video", include_selection=True, family="minimax_h3")
        settings = validate.call_args.args[0]
        self.assertEqual((settings["video_source"], settings["video_guide"], settings["image_prompt_type"], settings["video_prompt_type"]),
                         ("visual:src", "visual:src", "V", "V1-U"))
        self.assertEqual(settings["custom_settings"], {"reference_positions": "end"})
        self.assertEqual((settings["video_length"], settings["force_fps"]), ("5s", "24"))
        generate.assert_not_called()
        generate_tool.fn(**result["next_call"]["arguments"])
        generate.assert_called_once_with(settings, wait=False, event_limit=0)

    def test_quality_prefers_base_and_speed_falls_back_from_invalid_profile(self):
        _, _, validate, _, _ = self.make_tools()
        self.session.get_model_def.return_value = {}
        native = {"model_type": "native", "name": "Native", "main_output": ["video"], "accelerated": "native",
                  "capabilities": {"text_to_video": True}}
        base = {**native, "model_type": "base", "name": "Base", "accelerated": "profiles"}
        self.session.list_model_metadata.return_value = [native, base]
        prepare = self.server._tool_manager.get_tool("wangp_prepare_video")
        self.assertEqual(prepare.fn(prompt="A shot", priority="quality")["selection"]["model_type"], "base")
        self.assertEqual(prepare.fn(prompt="A shot", priority="speed")["selection"]["model_type"], "native")
        self.model_settings.assert_not_called()

        profile = {"num_inference_steps": 8, "sample_solver": "euler", "flow_shift": 12, "activated_loras": ["accel"], "loras_multipliers": "1"}
        self.model_settings.side_effect = lambda model, setting=None: (
            {"content": profile.copy()} if setting else
            {"settings": [{"id": "accel", "type": "accelerator profile", "recommended": True}]})
        balanced = prepare.fn(prompt="A shot", family="minimax_h3", priority="balanced")
        self.assertEqual((balanced["selection"]["model_type"], balanced["selection"]["profile"]), ("base", "accel"))

        self.session.list_model_metadata.return_value = [base]
        validate.side_effect = lambda settings, *_: {"valid": not settings.get("activated_loras")}
        validate.reset_mock()
        result = prepare.fn(prompt="A shot", priority="speed", fps=24)
        self.assertTrue(result["valid"])
        self.assertEqual(validate.call_count, 2)
        self.assertEqual({key: validate.call_args_list[0].args[0][key] for key in profile}, profile)
        self.assertNotIn("profile", result["selection"])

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
        self.assertIsNone(self.server._tool_manager.get_tool("wangp_prepare_video"))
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
