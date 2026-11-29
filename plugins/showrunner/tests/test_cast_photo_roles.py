# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from models.minimax_h3.minimax_h3_handler import family_handler as h3_handler
from plugins.showrunner import production, templates
from plugins.showrunner.service import Showrunner
from plugins.showrunner.store import ProductionStore
from plugins.showrunner.toolbox import ShowrunnerToolbox
from shared.mcp.preflight import effective_settings, validate_declared_settings
from shared.mcp.server import _validate_generation_media
from shared.prompt_enhancer.images import window_contexts
from shared.utils.frame_scheduler import build_default_window_plan, default_generation_windows, generation_window_sizes
from shared.utils.prompt_parser import split_prompt_units


class CastPhotoTests(unittest.TestCase):
    def setUp(self):
        self.doc = production.new_document("Music video", "music_video")
        self.doc["cast"] = [{
            "id": "c1", "name": "Bob", "master": "media/body.jpg",
            "images": ["media/body.jpg", "media/front.jpg", "media/left.jpg", "media/right.jpg", "media/back.jpg"],
            "photo_roles": {"media/body.jpg": "full_body", "media/front.jpg": "front_face",
                            "media/left.jpg": "left_profile", "media/right.jpg": "right_profile", "media/back.jpg": "back_head"},
        }, {"id": "c2", "name": "Ari", "images": ["media/ari.jpg"]}]
        self.shot = production.normalize_shot({
            "id": "s1", "cast": ["c1", "c2"], "camera": "Close-up on Bob's face", "duration_s": 5.5,
            "generation": {"template": "gen_video_with_refs",
                           "settings": {"prompt": "subject_definitions: Bob appears in <Picture 1>. Ari appears in <Picture 2>.\nsummary: Bob sings."}},
        })
        self.doc["shots"] = [self.shot]
        production.normalize(self.doc)
        self.entry = {"task": "gen_video_with_refs", "name": "Reference video", "default": True, "model_type": "test-ref",
                      "refs": True, "audio": False, "soundtrack": False, "reference_image_limit": 9,
                      "reference_picture_tag": "<Picture {index}>", "reference_video_mode": "I", "reference_prompt_mode": "PW",
                      "take_frames": [124, 17, 24], "longest_frames": 362, "reference_frame_offset": 5}
        self.ctx = SimpleNamespace(virtualize=lambda path: path)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        (folder / "media").mkdir()
        for member in self.doc["cast"]:
            for path in member["images"]:
                (folder / path).write_bytes(b"image")
        self.target = SimpleNamespace(snapshot=lambda: self.doc, resolve=lambda path: folder / path if path else None)
        self.tool = ShowrunnerToolbox(SimpleNamespace(shot_size=lambda *args, **kwargs: "832x480", catalog=lambda doc: [self.entry]))

    def settings(self):
        return self.tool._generation(self.ctx, self.target, self.shot)

    def names(self):
        return [Path(path).name for path in self.settings()["image_refs"]]

    def test_closeup_uses_face_and_appends_body_after_other_cast(self):
        settings = self.settings()
        self.assertEqual([Path(path).name for path in settings["image_refs"]], ["front.jpg", "ari.jpg", "body.jpg"])
        prompt = settings["prompt"]
        self.assertIn("<Picture 1> and <Picture 3> show the same person, Bob", prompt)
        self.assertLess(prompt.index("the same person"), prompt.index("\nsummary:"))
        self.assertEqual(prompt.count("the same person"), 1)
        self.assertNotIn("the same person", self.shot["generation"]["settings"]["prompt"])

    def test_numbered_reference_binding_preserves_native_prompt_windows(self):
        saved = self.shot["generation"]["settings"]
        self.assertEqual(len(split_prompt_units(self.settings()["prompt"], "PW")), 1)
        saved["prompt"] += "\n\n[Shot 2] Bob walks away."
        self.assertEqual(self.names(), ["front.jpg", "ari.jpg"])
        self.assertEqual(self.settings()["prompt"], saved["prompt"])

    def test_group_primaries_take_the_available_slots(self):
        self.entry["reference_image_limit"] = 2
        self.assertEqual(self.names(), ["front.jpg", "ari.jpg"])
        self.assertNotIn("the same person", self.settings()["prompt"])
        self.entry["reference_image_limit"] = 1
        self.shot["cast"] = ["c1"]
        self.assertEqual(self.names(), ["front.jpg"])

    def test_camera_roles_and_no_false_profile_from_pan(self):
        for camera, expected in [
            ("A wide full-body shot", ["body.jpg", "ari.jpg"]),
            ("Left profile close-up", ["left.jpg", "ari.jpg"]),
            ("Right profile", ["right.jpg", "ari.jpg"]),
            ("Back of his head", ["back.jpg", "ari.jpg"]),
            ("Wide shot from behind", ["back.jpg", "ari.jpg", "body.jpg"]),
            ("Pan left to follow Bob", ["body.jpg", "ari.jpg"]),
            ("Close-up of his hands", ["body.jpg", "ari.jpg"]),
        ]:
            with self.subTest(camera=camera):
                self.shot["camera"] = camera
                self.assertEqual(self.names(), expected)

    def test_camera_takes_precedence_and_prompt_can_supply_the_angle(self):
        self.shot["generation"]["settings"]["prompt"] = "subject_definitions: Front close-up reference.\ndetailed_description: A right profile of Bob."
        self.shot["camera"] = "Wide shot"
        self.assertEqual(self.names(), ["body.jpg", "ari.jpg"])
        self.shot["camera"] = "Slow dolly in"
        self.assertEqual(self.names(), ["right.jpg", "ari.jpg"])

    def test_explicit_image_refs_and_named_looks_take_precedence(self):
        generation = self.shot["generation"]["settings"]
        generation["image_refs"] = ["media/left.jpg", "media/ari.jpg"]
        self.assertEqual(self.names(), ["left.jpg", "ari.jpg"])
        self.assertEqual(self.settings()["prompt"], generation["prompt"])
        generation.pop("image_refs")
        self.doc["cast"][0]["looks"] = [{"master": "media/wardrobe.jpg", "name": "Second outfit", "shots": ["s1"]}]
        self.assertEqual(self.names(), ["wardrobe.jpg", "ari.jpg"])

    def test_pins_override_an_old_reference_list_and_bind_each_picture(self):
        self.shot["cast_photo_pins"] = {"c2": ["media/ari.jpg"], "c1": ["media/front.jpg", "media/body.jpg"]}
        self.shot["generation"]["settings"]["image_refs"] = ["media/left.jpg"]
        self.assertEqual(self.names(), ["body.jpg", "front.jpg", "ari.jpg"])
        prompt = self.settings()["prompt"]
        self.assertIn("<Picture 1> shows Bob. <Picture 2> shows Bob. <Picture 3> shows Ari.", prompt)
        self.assertNotIn("Ari appears in <Picture 2>", prompt)
        self.assertEqual(len(split_prompt_units(prompt, "PW")), 1)

    def test_anchors_mixed_references_and_duplicates_use_native_picture_order(self):
        self.entry.update(frames="SEV", overlap=18, window_max=736)
        self.shot["cast_photo_pins"] = {"c1": ["media/front.jpg", "media/front.jpg"]}
        saved = self.shot["generation"]["settings"]
        saved.update(image_start="media/opening.png", image_end="media/closing.png", video_prompt_type="",
                     image_refs=["media/ari.jpg", "media/ari.jpg", "media/body.jpg"],
                     prompt="Open on <Picture 1>. End on <Picture 2>. <Picture 3> is waiting.")
        expected = ["front.jpg", "ari.jpg"]
        first = self.settings()
        self.assertEqual([Path(path).name for path in first["image_refs"]], expected)
        self.assertEqual(first["image_prompt_type"], "SE")
        self.assertEqual(first["video_prompt_type"], "I")
        installed = Path(__file__).resolve().parents[3] / "defaults" / "minimax_h3_ref2va_pruned_ptd_refasymopd.json"
        defaults = json.loads(installed.read_text(encoding="utf-8"))
        model_def = h3_handler.query_model_def("minimax_h3_ref2va_pruned", defaults["model"])
        session = SimpleNamespace(get_model_def=lambda _: model_def, get_default_settings=lambda _: dict(defaults))
        _validate_generation_media(session, {**first, "model_type": "minimax_h3_ref2va_pruned_ptd_refasymopd"},
                                   "minimax_h3_ref2va_pruned_ptd_refasymopd", "settings")
        self.assertIn("Open on <Picture 1>. End on <Picture 2>. <Picture 4> is waiting.", first["prompt"])
        self.assertIn("<Picture 3> shows Bob. <Picture 4> shows Ari.", first["prompt"])
        windows = [{"overlap_frames": 0, "frame_num": 124, "discard_last_frames": 0, "trim_last_frames": 0}]
        context = window_contexts(windows, first["image_start"], first["image_end"], first["image_refs"],
                                  fps=24, window_size=362, picture_labels=True)[0]
        self.assertEqual([Path(path).name for path in context.images], ["opening.png", "closing.png", *expected])
        self.assertEqual([label.split(":")[0] for label in context.labels],
                         ["<Picture 1>", "<Picture 2>", "<Picture 3>", "<Picture 4>"])
        self.assertEqual(self.settings(), first)
        self.assertEqual(saved["image_refs"], ["media/ari.jpg", "media/ari.jpg", "media/body.jpg"])

    def test_pins_keep_automatic_unpinned_cast_and_report_invalid_duplicate_or_missing(self):
        self.shot["cast_photo_pins"] = {"c1": ["media/body.jpg"]}
        self.assertEqual(self.names(), ["body.jpg", "ari.jpg"])
        self.doc["cast"][1]["images"].append("media/body.jpg")
        self.shot["cast_photo_pins"]["c2"] = ["media/body.jpg"]
        with self.assertRaisesRegex(ValueError, "same photo is pinned to two"):
            self.settings()
        self.shot["cast_photo_pins"].pop("c2")
        self.target.resolve("media/body.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "reference photo is missing: media/body.jpg"):
            self.settings()

    def test_pins_fail_clearly_if_wrong_owner_or_above_model_limit(self):
        self.shot["cast_photo_pins"] = {"c1": ["media/ari.jpg"]}
        with self.assertRaisesRegex(ValueError, "no longer on their cast card"):
            self.settings()
        self.shot["cast_photo_pins"] = {"c1": ["media/front.jpg"], "c2": ["media/ari.jpg"]}
        self.entry["reference_image_limit"] = 1
        with self.assertRaisesRegex(ValueError, "cannot use all 2"):
            self.settings()

    def test_unknown_limits_and_long_windows_use_only_primaries(self):
        self.entry.pop("reference_image_limit")
        self.assertEqual(self.names(), ["front.jpg", "ari.jpg"])
        self.entry["reference_image_limit"] = 9
        self.shot["duration_s"] = 25
        self.assertEqual(self.names(), ["front.jpg", "ari.jpg"])

    def test_specialized_frame_injection_keeps_existing_references(self):
        self.shot["generation"]["settings"]["video_prompt_type"] = "FI"
        self.assertEqual(self.names(), ["body.jpg", "ari.jpg"])
        self.assertNotIn("the same person", self.settings()["prompt"])

    def test_labels_change_independently_and_removed_photos_lose_labels(self):
        production.apply_ops(self.doc, [
            {"op": "label_cast_photo", "cast": "c1", "path": "media/front.jpg", "role": None},
            {"op": "label_cast_photo", "cast": "c1", "path": "media/left.jpg", "role": "front_face"},
        ])
        member = self.doc["cast"][0]
        self.assertEqual(member["master"], "media/body.jpg")
        self.assertEqual(member["photo_roles"]["media/left.jpg"], "front_face")
        self.assertNotIn("media/front.jpg", member["photo_roles"])
        with self.assertRaises(production.OperationError):
            production.apply_ops(self.doc, [{"op": "label_cast_photo", "cast": "c1", "path": "media/other.jpg", "role": "front_face"}])
        production.apply_ops(self.doc, [{"op": "update_cast", "cast": "c1", "fields": {"images": ["media/body.jpg"]}}])
        self.assertEqual(self.doc["cast"][0]["photo_roles"], {"media/body.jpg": "full_body"})

    def test_shot_preview_and_prompt_guide_match_generation_order(self):
        fake_host = SimpleNamespace(frame_size=lambda entry, requested: requested)
        service = Showrunner.__new__(Showrunner)
        service.host = fake_host
        service.store = SimpleNamespace(get=lambda _: self.target)
        service.catalog = lambda doc: [self.entry]
        service.shot_size = lambda *_: "832x480"
        preview = service.frame_sizes("test")["cast_photo_plan"]["s1"]
        self.assertEqual([(item["name"], item["purpose"]) for item in preview],
                         [("Bob", "Front close-up"), ("Ari", "Master photo"), ("Bob", "Full body")])
        self.tool._guides = lambda *args: {templates.entry_name(self.entry): "Use numbered pictures"}
        self.assertEqual(self.tool._prompt_guides(self.target, ["s1"])["reference_pictures"]["s1"],
                         ["Bob (Front close-up)", "Ari", "Bob (Full body)"])

    def _setup_continuing_h3_ref2va(self, *, with_prev_take: bool = True):
        self.entry.update(model_type="minimax_h3_ref2va_pruned", label="H3 Ref2VA", frames="SEV", overlap=18, window_max=736)
        first = production.normalize_shot({
            "id": "s0", "duration_s": 5.0,
            "takes": [{"id": "t1", "kind": "video", "path": "media/prev.mp4", "duration_s": 5.0, "fps": 24.0}] if with_prev_take else [],
        })
        self.shot["continues"] = True
        self.doc["shots"] = [first, self.shot]
        self.target.folder = Path(".")
        self.target.apply = Mock()
        self.ctx.resolve = Path
        self.ctx.progress = Mock()
        self.tool.showrunner.with_cast_loras = lambda doc, shot, entry, settings: (settings, None)
        calls = []

        def fake_call(tool_name, args):
            calls.append((tool_name, args))
            if tool_name == "wangp_validate":
                return {"status": "ok", "diagnostics": [], "tasks": []}
            return {}

        self.ctx.call = Mock(side_effect=fake_call)
        return calls

    def test_pins_on_continuing_h3_ref2va_shot_preserve_continuation_and_picture_order(self):
        calls = self._setup_continuing_h3_ref2va()
        self.shot["cast_photo_pins"] = {"c2": ["media/ari.jpg"], "c1": ["media/front.jpg", "media/body.jpg"]}
        self.shot["generation"]["settings"]["image_refs"] = ["media/left.jpg"]

        prepared = self.settings()
        self.assertEqual(prepared["image_prompt_type"], "V")
        self.assertEqual([Path(path).name for path in prepared["image_refs"]], ["body.jpg", "front.jpg", "ari.jpg"])
        self.assertIn("<Picture 2> shows Bob. <Picture 3> shows Bob. <Picture 4> shows Ari.", prepared["prompt"])
        self.assertNotIn("<Picture 1> shows", prepared["prompt"])

        # Verify picture order matches MiniMax H3 Ref2VA's continuation presentation (<Picture 1> = continuation anchor).
        windows = build_default_window_plan(
            total_frames=templates.continuation_video_length(self.doc, self.shot, self.entry),
            window_size=362, default_overlap=18, discard_last_frames=0, minimum=124, step=17, frame_offset=5,
            first_window_overlap=18, first_window_available_overlap=18, initial_shared_frames=1,
        )
        self.assertEqual(len(windows), 1)
        contexts = window_contexts(
            windows, None, None, prepared["image_refs"],
            fps=24, window_size=362, source_frames=18, reuse_frames=18, picture_labels=True,
        )
        self.assertEqual([label.split(":")[0] for label in contexts[0].labels], ["<Picture 2>", "<Picture 3>", "<Picture 4>"])

        clip = Path("media/continued/clip.mp4")
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            self.tool.render_shot(self.ctx, self.target, "s1")

        self.assertEqual(problems, [])
        validated = next(args["settings"][0] for name, args in calls if name == "wangp_validate")
        rendered = next(args["settings"] for name, args in calls if name == "wangp_generate")
        for payload in (validated, rendered):
            self.assertEqual(payload["image_prompt_type"], "V")
            self.assertEqual(payload["video_source"], str(clip))
            self.assertEqual(payload["video_length"], 141)
            self.assertEqual(payload["sliding_window_overlap"], 18)
            self.assertEqual([Path(path).name for path in payload["image_refs"]], ["body.jpg", "front.jpg", "ari.jpg"])
            self.assertIn("<Picture 2> shows Bob. <Picture 3> shows Bob. <Picture 4> shows Ari.", payload["prompt"])

    def test_continuing_pin_window_fit_agrees_between_validation_and_render_prep(self):
        calls = self._setup_continuing_h3_ref2va()
        self.shot["cast_photo_pins"] = {"c1": ["media/front.jpg"], "c2": ["media/ari.jpg"]}
        clip = Path("media/continued/clip.mp4")

        # 14.3 s -> 345 frames -> 344 new + 18 overlap = 362 (1 window): both validation and render prep send identical continuation settings.
        self.shot["duration_s"] = 14.3
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip) as cut:
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            self.tool.render_shot(self.ctx, self.target, "s1")
        self.assertEqual(problems, [])
        self.assertEqual(cut.call_count, 2)
        validated = calls[0][1]["settings"][0]
        rendered = calls[1][1]["settings"]
        self.assertEqual(calls[0][0], "wangp_validate")
        self.assertEqual(calls[1][0], "wangp_generate")
        for key in ("video_source", "video_length", "sliding_window_overlap", "image_prompt_type", "image_refs", "prompt"):
            self.assertEqual(validated[key], rendered[key], key)
        self.assertEqual(validated["video_source"], str(clip))
        self.assertEqual(validated["video_length"], 345)
        self.assertEqual(validated["sliding_window_overlap"], 18)

        # 14.35 s -> ceil(14.35 * 24) + 1 = 346 -> grid 362 -> 2 windows with 18 overlap: both reject before calling WanGP.
        calls.clear()
        self.shot["duration_s"] = 14.35
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            with self.assertRaisesRegex(ValueError, "one render window"):
                self.tool.render_shot(self.ctx, self.target, "s1")
        self.assertTrue(any("one render window" in problem for problem in problems))
        self.assertEqual(calls, [])

        # Larger explicit window fits 362 frames in 1 window: both accept and send matching continuation settings.
        self.shot["generation"]["settings"]["sliding_window_size"] = 532
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            self.tool.render_shot(self.ctx, self.target, "s1")
        self.assertEqual(problems, [])
        validated = calls[0][1]["settings"][0]
        rendered = calls[1][1]["settings"]
        self.assertEqual(validated["video_source"], str(clip))
        self.assertEqual(validated["video_length"], 362)
        self.assertEqual(validated["sliding_window_overlap"], 18)
        for key in ("video_source", "video_length", "sliding_window_overlap", "image_prompt_type", "image_refs", "prompt"):
            self.assertEqual(validated[key], rendered[key], key)

    def test_continuing_shot_overrides_old_explicit_video_source_and_length_in_validation_and_render_prep(self):
        calls = self._setup_continuing_h3_ref2va()
        self.shot["cast_photo_pins"] = {"c1": ["media/front.jpg"], "c2": ["media/ari.jpg"]}
        clip = Path("media/continued/clip.mp4")

        # Old oversized explicit length + stale source on a fitting 14.3 s continuation must not cause false rejection or leak to wangp_validate.
        self.shot["duration_s"] = 14.3
        self.shot["generation"]["settings"].update(video_source="media/old_source.mp4", video_length=500)
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            self.tool.render_shot(self.ctx, self.target, "s1")
        self.assertEqual(problems, [])
        self.assertEqual([name for name, _ in calls], ["wangp_validate", "wangp_generate"])
        validated = calls[0][1]["settings"][0]
        rendered = calls[1][1]["settings"]
        for payload in (validated, rendered):
            self.assertEqual(payload["video_source"], str(clip))
            self.assertEqual(payload["video_length"], 345)
            self.assertEqual(payload["sliding_window_overlap"], 18)
            self.assertEqual(payload["image_prompt_type"], "V")
            self.assertEqual([Path(path).name for path in payload["image_refs"]], ["front.jpg", "ari.jpg"])
            self.assertIn("<Picture 2> shows Bob. <Picture 3> shows Ari.", payload["prompt"])

        # Old short explicit length + stale source on an oversized 14.35 s continuation must still be rejected by both validation and render prep.
        calls.clear()
        self.shot["duration_s"] = 14.35
        self.shot["generation"]["settings"].update(video_source="media/old_source.mp4", video_length=124)
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            with self.assertRaisesRegex(ValueError, "one render window"):
                self.tool.render_shot(self.ctx, self.target, "s1")
        self.assertTrue(any("one render window" in problem for problem in problems))
        self.assertEqual(calls, [])

        # Unpinned continuing shot with stale video_source/video_length also sends resolved continuation fields to wangp_validate and render prep.
        self.shot.pop("cast_photo_pins", None)
        with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
            problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
            self.tool.render_shot(self.ctx, self.target, "s1")
        self.assertEqual(problems, [])
        self.assertEqual([name for name, _ in calls], ["wangp_validate", "wangp_generate"])
        validated = calls[0][1]["settings"][0]
        rendered = calls[1][1]["settings"]
        for key in ("video_source", "video_length", "sliding_window_overlap", "image_prompt_type"):
            self.assertEqual(validated[key], rendered[key], key)
        self.assertEqual(validated["video_source"], str(clip))
        self.assertEqual(validated["video_length"], 362)
        self.assertEqual(validated["sliding_window_overlap"], 18)

        # Before the previous shot has a video take, validation still strips the stale video_source and sends resolved length and overlap.
        calls.clear()
        self.doc["shots"][0]["takes"] = []
        problems, _ = self.tool._validate(self.ctx, self.target, ["s1"])
        self.assertEqual(problems, [])
        self.assertEqual([name for name, _ in calls], ["wangp_validate"])
        validated = calls[0][1]["settings"][0]
        self.assertNotIn("video_source", validated)
        self.assertEqual(validated["video_length"], 362)
        self.assertEqual(validated["sliding_window_overlap"], 18)

    def test_continuing_shot_via_update_shot_passes_real_h3_validator_and_scheduler(self):
        defaults_path = Path(__file__).resolve().parents[3] / "defaults" / "minimax_h3_ref2va_pruned_ptd_refasymopd.json"
        h3_defaults = json.loads(defaults_path.read_text(encoding="utf-8"))
        model_def = h3_handler.query_model_def("minimax_h3_ref2va_pruned", h3_defaults["model"])
        entry = {
            "task": "gen_video_with_refs", "name": "H3 Ref2VA", "label": "H3 Ref2VA", "default": True,
            "model_type": "minimax_h3_ref2va_pruned_ptd_refasymopd", "refs": True, "audio": False, "soundtrack": False,
            "reference_image_limit": model_def["reference_image_limit"],
            "reference_picture_tag": model_def["reference_picture_tag"],
            "reference_video_mode": h3_defaults["video_prompt_type"], "reference_prompt_mode": "PW",
            "reference_frame_offset": model_def["frames_offset"],
            "take_frames": [model_def["frames_minimum"], model_def["frames_steps"], model_def["fps"]],
            "longest_frames": model_def["sliding_window_defaults"]["window_default"],
            "window_max": model_def["sliding_window_defaults"]["window_max"],
            "frames": "SEV", "overlap": model_def["sliding_window_defaults"]["overlap_default"],
            "shortest_s": 0.0, "sliding_window": True,
        }

        class _H3Session:
            def get_model_def(self, _model_type):
                return model_def

            def get_default_settings(self, _model_type):
                return {
                    **{key: value for key, value in h3_defaults.items() if key != "model"},
                    "resolution": "832x480",
                    "sliding_window_size": model_def["sliding_window_defaults"]["window_default"],
                    "sliding_window_overlap": model_def["sliding_window_defaults"]["overlap_default"],
                    "sliding_window_discard_last_frames": 0,
                    "multi_prompts_gen_type": "PW", "image_mode": 0, "image_prompt_type": "",
                }

            def _ensure_runtime(self):
                return SimpleNamespace(module=SimpleNamespace(
                    get_model_custom_settings=lambda md: md.get("custom_settings", []),
                    custom_setting_visible=lambda *args: True,
                ))

        session = _H3Session()

        def check_real_consumer(payload, *, expect_single_window: bool):
            expanded = {**session.get_default_settings(entry["model_type"]), **{k: v for k, v in payload.items() if k != "template"}, "model_type": entry["model_type"]}
            _validate_generation_media(session, expanded, entry["model_type"], "settings")
            validate_declared_settings(session, expanded)
            md, eff = effective_settings(session, expanded)
            ws, ov, disc = generation_window_sizes(md, eff["sliding_window_size"], eff["sliding_window_overlap"], eff["sliding_window_discard_last_frames"])
            windows = default_generation_windows(
                md, total_frames=int(eff["video_length"]), window_size=ws, overlap=ov, discard=disc,
                available_overlap=int(payload["sliding_window_overlap"]), has_source=True,
                output_frame_policy=md.get("frame_scheduler_output_policy"),
            )
            self.assertEqual(len(windows) == 1, expect_single_window)
            return windows

        with tempfile.TemporaryDirectory() as tmp:
            store = ProductionStore(Path(tmp))
            prod = store.create("Music video", "music_video")
            for name in ("body.jpg", "front.jpg", "ari.jpg"):
                (prod.folder / "media" / name).parent.mkdir(parents=True, exist_ok=True)
                (prod.folder / "media" / name).write_bytes(b"img")
            prod.apply([
                {"op": "add_cast", "fields": {"name": "Bob", "master": "media/body.jpg", "images": ["media/body.jpg", "media/front.jpg"]}},
                {"op": "add_cast", "fields": {"name": "Ari", "images": ["media/ari.jpg"]}},
            ], by="user")
            c1, c2 = prod.snapshot()["cast"][0]["id"], prod.snapshot()["cast"][1]["id"]
            prod.apply([
                {"op": "replace_plan", "shots": [
                    {"id": "s0", "duration_s": 5.0},
                    {"id": "s1", "cast": [c1, c2], "duration_s": 14.3, "continues": True, "cast_photo_pins": {c1: ["media/front.jpg"], c2: ["media/ari.jpg"]},
                     "generation": {"template": "gen_video_with_refs/H3 Ref2VA",
                                    "settings": {"prompt": "subject_definitions: Bob in <Picture 1>.\nsummary: Bob sings.",
                                                 "video_source": "media/missing_old.mp4", "video_length": 500, "duration_seconds": 20.0}}},
                ]},
                {"op": "add_take", "shot": "s0", "take": {"kind": "video", "path": "media/prev.mp4", "duration_s": 5.0, "fps": 24.0}},
            ], by="user")

            calls = []
            ctx = SimpleNamespace(
                outputs_dir=str(Path(tmp) / "other"),
                virtualize=lambda path: path, resolve=Path, progress=Mock(),
                call=Mock(side_effect=lambda name, args: (calls.append((name, args)), {"status": "ok", "diagnostics": [], "tasks": []} if name == "wangp_validate" else {})[1]),
            )
            showrunner = SimpleNamespace(
                store=store, catalog=lambda doc: [entry], shot_size=lambda *args, **kwargs: "832x480",
                with_cast_loras=lambda doc, shot, ent, settings: (settings, None),
                host=SimpleNamespace(settings=lambda: {"any_shot_length": True}),
            )
            toolbox = ShowrunnerToolbox(showrunner)
            clip = prod.folder / "media" / "continued" / "clip.mp4"

            # Normal entry point (update_shot) + render_shot on a continuing shot with stale video_source/video_length/duration_seconds.
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
                result = toolbox.update_shot(ctx, prod.id, "s1", {"continues": True})
                toolbox.render_shot(ctx, prod, "s1")
            self.assertNotIn("warnings", result)
            self.assertEqual([name for name, _ in calls], ["wangp_validate", "wangp_generate"])
            validated, rendered = calls[0][1]["settings"][0], calls[1][1]["settings"]
            self.assertNotIn("duration_seconds", validated)
            self.assertEqual(validated["video_source"], str(clip))
            self.assertEqual(validated["video_length"], 345)
            self.assertEqual(validated["sliding_window_overlap"], 18)
            for key in ("video_source", "video_length", "sliding_window_overlap", "image_prompt_type", "image_refs", "prompt"):
                self.assertEqual(validated[key], rendered[key], key)
            check_real_consumer(validated, expect_single_window=True)

            # Custom overlap=35 narrows one window to 328 frames (13.6 s fits, 13.7 s = 345 frames needs 2 windows).
            calls.clear()
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
                fits = toolbox.update_shot(ctx, prod.id, "s1", {"duration_s": 13.6, "generation": {"settings": {"sliding_window_overlap": 35}}})
            self.assertNotIn("warnings", fits)
            validated_35 = calls[0][1]["settings"][0]
            self.assertEqual((validated_35["video_length"], validated_35["sliding_window_overlap"]), (328, 35))
            check_real_consumer(validated_35, expect_single_window=True)

            calls.clear()
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
                too_long = toolbox.update_shot(ctx, prod.id, "s1", {"duration_s": 13.7, "generation": {"settings": {"sliding_window_overlap": 35}}})
            self.assertTrue(any("one render window" in warning for warning in too_long.get("warnings", [])))
            self.assertEqual(calls, [])

            # Stale negative sliding_window_overlap is rejected without calling media.video_window.
            calls.clear()
            prod.apply([{"op": "update_shot", "shot": "s1", "fields": {"cast_photo_pins": None}}], by="user")
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip) as cut:
                bad_ov = toolbox.update_shot(ctx, prod.id, "s1", {"generation": {"settings": {"sliding_window_overlap": -5}}})
                render_bad = toolbox.render_shot(ctx, prod, "s1")
            self.assertTrue(any("sliding_window_overlap" in warning for warning in bad_ov.get("warnings", [])))
            self.assertIn("sliding_window_overlap", render_bad.get("error", ""))
            cut.assert_not_called()
            self.assertEqual(calls, [])

    def test_continuing_shot_drops_keep_frames_truncation_and_uses_native_overlap_clamping(self):
        import shutil
        import subprocess
        from shared.utils import video_continuation

        defaults_path = Path(__file__).resolve().parents[3] / "defaults" / "minimax_h3_ref2va_pruned_ptd_refasymopd.json"
        h3_defaults = json.loads(defaults_path.read_text(encoding="utf-8"))
        model_def = h3_handler.query_model_def("minimax_h3_ref2va_pruned", h3_defaults["model"])
        entry = {
            "task": "gen_video_with_refs", "name": "H3 Ref2VA", "label": "H3 Ref2VA", "default": True,
            "model_type": "minimax_h3_ref2va_pruned_ptd_refasymopd", "refs": True, "audio": False, "soundtrack": False,
            "reference_image_limit": model_def["reference_image_limit"],
            "reference_picture_tag": model_def["reference_picture_tag"],
            "reference_video_mode": h3_defaults["video_prompt_type"], "reference_prompt_mode": "PW",
            "reference_frame_offset": model_def["frames_offset"],
            "take_frames": [model_def["frames_minimum"], model_def["frames_steps"], model_def["fps"]],
            "longest_frames": model_def["sliding_window_defaults"]["window_default"],
            "window_max": model_def["sliding_window_defaults"]["window_max"],
            "sliding_window": True,
            "sliding_window_defaults": dict(model_def["sliding_window_defaults"]),
            "latent_size": model_def.get("latent_size"),
            "image_end_frame_position": bool(model_def.get("image_end_frame_position", False)),
            "frame_scheduler_output_policy": model_def.get("frame_scheduler_output_policy"),
            "frames": "SEV", "overlap": model_def["sliding_window_defaults"]["overlap_default"],
            "shortest_s": 0.0,
        }

        class _H3Session:
            def get_model_def(self, _model_type):
                return model_def

            def get_default_settings(self, _model_type):
                return {
                    **{key: value for key, value in h3_defaults.items() if key != "model"},
                    "resolution": "832x480",
                    "sliding_window_size": model_def["sliding_window_defaults"]["window_default"],
                    "sliding_window_overlap": model_def["sliding_window_defaults"]["overlap_default"],
                    "sliding_window_discard_last_frames": 0,
                    "multi_prompts_gen_type": "PW", "image_mode": 0, "image_prompt_type": "",
                }

            def _ensure_runtime(self):
                return SimpleNamespace(module=SimpleNamespace(
                    get_model_custom_settings=lambda md: md.get("custom_settings", []),
                    custom_setting_visible=lambda *args: True,
                ))

        session = _H3Session()

        with tempfile.TemporaryDirectory() as tmp:
            store = ProductionStore(Path(tmp))
            prod = store.create("Native Scheduler Parity", "music_video")
            for name in ("body.jpg", "front.jpg", "ari.jpg"):
                (prod.folder / "media" / name).parent.mkdir(parents=True, exist_ok=True)
                (prod.folder / "media" / name).write_bytes(b"img")
            prod.apply([
                {"op": "add_cast", "fields": {"name": "Bob", "master": "media/body.jpg", "images": ["media/body.jpg", "media/front.jpg"]}},
                {"op": "add_cast", "fields": {"name": "Ari", "images": ["media/ari.jpg"]}},
            ], by="user")
            c1, c2 = prod.snapshot()["cast"][0]["id"], prod.snapshot()["cast"][1]["id"]
            prod.apply([
                {"op": "replace_plan", "shots": [
                    {"id": "s0", "duration_s": 6.0},
                    {"id": "s1", "cast": [c1, c2], "duration_s": 10.0, "continues": True,
                     "cast_photo_pins": {c1: ["media/front.jpg"], c2: ["media/ari.jpg"]},
                     "generation": {"template": "gen_video_with_refs/H3 Ref2VA",
                                    "settings": {"prompt": "subject_definitions: Bob in <Picture 1>.\nsummary: Bob sings.",
                                                 "keep_frames_video_source": "1",
                                                 "sliding_window_overlap": 137}}},
                ]},
                {"op": "add_take", "shot": "s0", "take": {"kind": "video", "path": "media/prev.mp4", "duration_s": 6.0, "fps": 24.0}},
            ], by="user")

            calls = []
            ctx = SimpleNamespace(
                outputs_dir=str(Path(tmp) / "other"),
                virtualize=lambda path: path, resolve=Path, progress=Mock(),
                call=Mock(side_effect=lambda name, args: (calls.append((name, args)), {"status": "ok", "diagnostics": [], "tasks": []} if name == "wangp_validate" else {})[1]),
            )
            showrunner = SimpleNamespace(
                store=store, catalog=lambda doc: [entry], shot_size=lambda *args, **kwargs: "832x480",
                with_cast_loras=lambda doc, shot, ent, settings: (settings, None),
                host=SimpleNamespace(settings=lambda: {"any_shot_length": True}),
            )
            toolbox = ShowrunnerToolbox(showrunner)
            clip = prod.folder / "media" / "continued" / "clip.mp4"

            # 1) Overlap 137 clamps to H3's native overlap_max=120 -> 243 frames fits in 1 window (362 - 120 = 242 new + 1 shared).
            # 2) Stale keep_frames_video_source="1" is dropped so WanGP retains the full overlap clip Showrunner cuts and trims.
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip) as cut:
                result = toolbox.update_shot(ctx, prod.id, "s1", {"continues": True})
                toolbox.render_shot(ctx, prod, "s1")
            self.assertNotIn("warnings", result)
            self.assertEqual([name for name, _ in calls], ["wangp_validate", "wangp_generate"])
            self.assertEqual([c.args[2] for c in cut.call_args_list], [120, 120])
            validated, rendered = calls[0][1]["settings"][0], calls[1][1]["settings"]
            for payload in (validated, rendered):
                self.assertEqual(payload.get("keep_frames_video_source"), "")
                self.assertEqual(payload["sliding_window_overlap"], 120)
                self.assertEqual(payload["video_length"], 243)
                self.assertEqual(payload["video_source"], str(clip))
                expanded = {**session.get_default_settings(entry["model_type"]), **{k: v for k, v in payload.items() if k != "template"}, "model_type": entry["model_type"]}
                _validate_generation_media(session, expanded, entry["model_type"], "settings")
                validate_declared_settings(session, expanded)
                md, eff = effective_settings(session, expanded)
                ws, ov, disc = generation_window_sizes(md, eff["sliding_window_size"], eff["sliding_window_overlap"], eff["sliding_window_discard_last_frames"])
                windows = default_generation_windows(
                    md, total_frames=int(eff["video_length"]), window_size=ws, overlap=ov, discard=disc,
                    available_overlap=int(payload["sliding_window_overlap"]), has_source=True,
                    output_frame_policy=md.get("frame_scheduler_output_policy"),
                )
                self.assertEqual(len(windows), 1)
                self.assertEqual(ov, 120)

            # Verify against the native source reader on a real synthetic 18-frame clip when ffmpeg is available,
            # including when the named Showrunner template itself sets keep_frames_video_source="1".
            if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                clip18 = prod.folder / "media" / "continued" / "clip18.mp4"
                clip18.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=32x32:rate=24",
                    "-frames:v", "18", "-c:v", "libx264", "-threads", "1", str(clip18),
                ], check=True, stdin=subprocess.DEVNULL, capture_output=True)
                calls.clear()
                with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip18):
                    toolbox.update_shot(ctx, prod.id, "s1", {"generation": {"settings": {"sliding_window_overlap": None, "keep_frames_video_source": "1"}}})
                    toolbox.render_shot(ctx, prod, "s1")
                template_base = {"model_type": entry["model_type"], "keep_frames_video_source": "1"}
                for payload in (calls[0][1]["settings"][0], calls[1][1]["settings"]):
                    merged = {**template_base, **{k: v for k, v in payload.items() if k != "template"}}
                    self.assertEqual(merged.get("keep_frames_video_source"), "")
                    retained = video_continuation.source_frames_count(str(clip18), merged.get("keep_frames_video_source", ""), 24)
                    self.assertEqual(retained, 18)

            # Off-grid overlap 30 rounds to native nearest grid step 35 (cut & sent as 35); 10.5 s at overlap 120 exceeds 1 window and is rejected.
            calls.clear()
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip) as cut:
                res30 = toolbox.update_shot(ctx, prod.id, "s1", {"duration_s": 10.0, "generation": {"settings": {"sliding_window_overlap": 30}}})
            self.assertNotIn("warnings", res30)
            self.assertEqual(cut.call_args.args[2], 35)
            self.assertEqual(calls[0][1]["settings"][0]["sliding_window_overlap"], 35)

            calls.clear()
            with patch("plugins.showrunner.toolbox.media.video_window", return_value=clip):
                over = toolbox.update_shot(ctx, prod.id, "s1", {"duration_s": 10.5, "generation": {"settings": {"sliding_window_overlap": 137}}})
            self.assertTrue(any("one render window" in warning for warning in over.get("warnings", [])))
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
