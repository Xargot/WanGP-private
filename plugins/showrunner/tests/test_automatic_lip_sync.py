# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from plugins.showrunner import production
from plugins.showrunner.take_inspection import _answer
from plugins.showrunner.toolbox import ShowrunnerToolbox


class AutomaticLipSyncTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "media").mkdir()
        (root / "cache").mkdir()
        self.song = root / "media/song.wav"
        self.stem = root / "media/song_post.wav"
        self.song.touch()
        self.stem.touch()
        self.doc = production.new_document("Music video", "music_video", song="media/song.wav")
        self.doc["edit"].update(audio_mode="song", song_start_s=1, fps=24)
        self.shot = production.normalize_shot({
            "id": "s2", "intent": "Bob counts cash on camera", "duration_s": 5,
            "trim": [0.5, 4.0], "audio_slice": [6.5, 11.5], "chosen_take": "t2",
            "takes": [
                {"id": "t1", "kind": "video", "path": "media/first.mp4", "duration_s": 5,
                 "settings": {"audio_guide": "media/guide.wav", "prompt": "Bob raps."}},
                {"id": "t2", "kind": "video", "path": "media/redo.mp4", "duration_s": 5,
                 "settings": {"audio_guide": "media/guide.wav", "prompt": "Bob fans out cash."}},
            ],
        })
        self.doc["shots"] = [production.normalize_shot({"id": "s1", "duration_s": 6}), self.shot]
        self.take = self.shot["takes"][1]
        self.target = SimpleNamespace(folder=root, snapshot=lambda: self.doc, resolve=lambda path: root / path if path else None)
        self.ctx = Mock()
        self.ctx.cancelled.return_value = False
        self.ctx.virtualize.side_effect = str
        self.ctx.call.side_effect = self.call_tool
        self.toolbox = ShowrunnerToolbox(Mock())
        self.toolbox._pictured_cast = Mock(return_value=[])
        self.toolbox._apply = Mock(side_effect=lambda target, ops, by: production._op_inspect_take(
            target.snapshot(), ops[0], by, 0, 0))
        self.lip_result = {"status": "done", "verdict": "follows", "best_lag_s": 0.0}
        self.visual_error = False
        self.visual_answer = None

    def call_tool(self, tool, request):
        self.assertEqual(tool, "wangp_toolbox")
        if request["action"] == "inspect_video":
            if self.visual_error:
                return {"status": "error", "error": "Vision unavailable."}
            if self.visual_answer is not None:
                return {"status": "done", "sample_count": 4, "answer": self.visual_answer}
            return {"status": "done", "sample_count": 4, "answer": json.dumps({
                **{key: {"status": "pass", "evidence": "Matches the storyboard."}
                   for key in ("content", "motion", "camera", "character")},
                "audio_requirement": "none",
            })}
        if request["action"] == "inspect_audio":
            return {"status": "done", "coverage": {"duration_seconds": 5}}
        if request["action"] == "check_lip_sync":
            return self.lip_result
        self.fail(f"Unexpected tool {request}")

    def inspect(self):
        item = {"shot": "s2", "take": "t2"}
        with patch("shared.utils.download.download_def_missing_files", return_value=[]):
            self.toolbox._inspect_rendered_take(self.ctx, self.target, item)
        self.assertEqual(item["inspection"], self.take["inspection"])
        return item["inspection"]

    def lip_calls(self):
        return [call.args[1]["arguments"] for call in self.ctx.call.call_args_list
                if call.args[1]["action"] == "check_lip_sync"]

    def test_inspection_prefers_the_cast_photo_used_in_the_take(self):
        master, profile = "media/front.jpg", "media/profile.jpg"
        self.toolbox._pictured_cast.return_value = [({"name": "Bob", "images": [master, profile]}, master)]
        self.take["settings"]["image_refs"] = ["media/setting.jpg", str(self.target.resolve(profile))]
        with patch("plugins.showrunner.take_inspection.inspect", return_value={"outcome": "review", "checks": {}}) as inspect:
            self.inspect()
        self.assertEqual(inspect.call_args.args[4], [("Bob", str(self.target.resolve(profile)))])

    def test_redo_uses_original_performance_and_trimmed_song_cue(self):
        result = self.inspect()
        self.assertEqual(self.lip_calls(), [{
            "media_id": str(self.target.resolve(self.take["path"])), "start_s": 0.5,
            "duration_s": 3.5, "voice_id": str(self.stem), "voice_start_s": 7.0,
        }])
        self.assertEqual(result["checks"]["lip_sync"]["status"], "pass")
        self.assertEqual(result["checks"]["song_timing"]["status"], "pass")

    def test_prefaced_json_preserves_visual_checks_and_recognizes_wrapped_audio_kind(self):
        notes = {"content": {"status": "pass", "evidence": "Outdoor nighttime street."},
                 "camera": {"status": "fail", "evidence": "Camera stays still.", "correction": "Add the push-in."},
                 "audio_requirement": {"status": "sound"}}
        fence = chr(96) * 3
        self.visual_answer = f"I reviewed the sampled frames.\n\n{fence}json\n{json.dumps(notes)}\n{fence}"
        result = self.inspect()
        self.assertEqual(result["outcome"], "fail")
        self.assertEqual(result["checks"]["content"], notes["content"])
        self.assertEqual(result["checks"]["camera"], notes["camera"])
        self.assertEqual(result["checks"]["motion"]["status"], "review")
        self.assertEqual(result["checks"]["lip_sync"]["status"], "pass")
        self.assertIn("An audio track was measured", result["checks"]["audio"]["evidence"])

    def test_multiple_or_invalid_json_blocks_do_not_approve_a_take(self):
        fence = chr(96) * 3
        good = f'{fence}json\n{{"content": {{"status": "pass"}}}}\n{fence}'
        for answer in (f"Two candidates:\n{good}\n{good}", f"{fence}json\n{{invalid}}\n{fence}"):
            with self.subTest(answer=answer):
                self.assertEqual(_answer({"answer": answer}), {})
                self.visual_answer = answer
                result = self.inspect()
                self.assertEqual(result["outcome"], "review")
                self.assertEqual(result["sample_count"], 4)
                self.assertIn("no usable JSON", result["note"])

    def test_inconclusive_video_gets_only_one_follow_up(self):
        self.visual_answer = "No usable verdict."
        result = self.inspect()
        self.assertEqual(result["outcome"], "review")
        self.assertTrue(result["follow_up_attempted"])
        actions = [call.args[1]["action"] for call in self.ctx.call.call_args_list]
        self.assertCountEqual(actions, ["check_lip_sync", "inspect_video", "inspect_video"])

    def test_follow_up_targets_the_unclear_check(self):
        checks = {key: {"status": "pass", "evidence": "Matches the storyboard."}
                  for key in ("content", "camera", "character")}
        initial = {**checks, "motion": {"status": "review", "evidence": "Unclear from the first samples."},
                   "audio_requirement": "none"}
        follow_up = {"motion": {"status": "pass", "evidence": "Bob walks toward the camera."}}
        answers = iter([initial, follow_up])

        def call_tool(tool, request):
            if request["action"] == "inspect_video":
                return {"status": "done", "sample_count": 4, "answer": json.dumps(next(answers))}
            return self.call_tool(tool, request)

        self.ctx.call.side_effect = call_tool
        result = self.inspect()
        self.assertEqual(result["outcome"], "pass")
        self.assertEqual(result["checks"]["content"], checks["content"])
        self.assertEqual(result["checks"]["motion"], follow_up["motion"])
        self.assertEqual(result["checks"]["audio"]["status"], "pass")
        self.assertEqual(result["checks"]["lip_sync"]["status"], "pass")
        video_calls = [call.args[1]["arguments"] for call in self.ctx.call.call_args_list
                       if call.args[1]["action"] == "inspect_video"]
        self.assertEqual(len(video_calls), 2)
        self.assertIn("Check only motion", video_calls[1]["question"])

    def test_lip_sync_runs_in_mix_and_skips_clips(self):
        self.doc["edit"]["audio_mode"] = "mix"
        result = self.inspect()
        self.assertEqual(result["checks"]["lip_sync"]["status"], "pass")
        self.assertEqual(self.lip_calls()[0]["voice_start_s"], 7.0)
        self.ctx.call.reset_mock()
        self.doc["edit"]["audio_mode"] = "clips"
        self.assertNotIn("lip_sync", self.inspect()["checks"])
        self.assertFalse(self.lip_calls())

    def test_visible_mismatch_is_review_not_rejected(self):
        self.lip_result.update(verdict="may_not_follow", best_correlation=0.5, best_lag_s=0.4)
        result = self.inspect()
        self.assertEqual(result["outcome"], "review")
        self.assertIn("0.40 s after", result["note"])
        self.assertFalse(self.take.get("verdict"))

    def test_cut_drift_has_own_check(self):
        self.doc["edit"]["song_start_s"] = 2
        result = self.inspect()
        self.assertEqual(result["checks"]["lip_sync"]["status"], "pass")
        self.assertEqual(result["checks"]["song_timing"]["status"], "review")
        self.assertIn("1.00 s", result["note"])

    def test_cutaway_and_explicit_silent_redo_skip_lip_sync(self):
        for original, redo in [("Cars roll past.", "Bob fans out cash."),
                               ("Bob raps.", "Bob fans out cash without rapping.")]:
            with self.subTest(redo=redo):
                self.shot["takes"][0]["settings"]["prompt"] = original
                self.take["settings"]["prompt"] = redo
                self.assertNotIn("lip_sync", self.inspect()["checks"])
        self.assertFalse(self.lip_calls())

    def test_missing_face_stays_inconclusive_when_vision_is_unavailable(self):
        self.visual_error = True
        self.lip_result["verdict"] = "not_measurable"
        result = self.inspect()
        self.assertEqual(result["outcome"], "review")
        self.assertIn("clear face", result["note"])
        self.assertIn("Vision unavailable.", result["note"])
        self.assertEqual(sum(call.args[1]["action"] == "inspect_video" for call in self.ctx.call.call_args_list), 1)

    def test_render_saves_review_before_ending_the_batch(self):
        self.target.id = "production"
        self.target.doc = self.doc
        self.doc["stage"] = "shooting"
        self.visual_answer = "Inconclusive."
        self.toolbox._production = Mock(return_value=self.target)
        self.toolbox._own = Mock(return_value=self.target)
        self.toolbox._only_the_fix = Mock()
        self.toolbox.render_shot = Mock(return_value={"shot": "s2", "take": "t2"})
        director = self.toolbox.showrunner.director
        director.pausing.return_value = False
        director.note_waiting.return_value = False

        def hold(production_id, shot, take, note):
            self.assertEqual((production_id, shot, take), ("production", "s2", "t2"))
            self.assertEqual(self.take["inspection"]["note"], note)
            self.assertEqual(self.take["inspection"]["outcome"], "review")
            return True

        director.hold_for_take_review.side_effect = hold
        with patch("shared.utils.download.download_def_missing_files", return_value=[]):
            result = self.toolbox.render(self.ctx, "production", ["s2", "s1"])

        self.toolbox.render_shot.assert_called_once()
        director.hold_for_take_review.assert_called_once()
        self.assertEqual([item["shot"] for item in result["renders"]], ["s2"])

    def test_missing_vocal_stem_reports_review_without_crashing(self):
        self.stem.unlink()
        self.toolbox._song_stem = Mock(side_effect=ValueError("Separation unavailable."))
        result = self.inspect()
        self.assertEqual(result["checks"]["lip_sync"]["status"], "review")
        self.assertIn("Separation unavailable.", result["note"])
        self.assertFalse(self.lip_calls())

    def test_automatically_isolates_and_reuses_the_current_song(self):
        self.stem.unlink()
        extracted = self.song.with_name("extracted.wav")
        extracted.write_bytes(b"isolated vocals")
        self.toolbox._song_stem = Mock(return_value=extracted)
        self.inspect()
        self.inspect()
        self.toolbox._song_stem.assert_called_once_with(self.ctx, self.song)
        used = [Path(call["voice_id"]) for call in self.lip_calls()]
        self.assertEqual(len(used), 2)
        self.assertEqual(used[0], used[1])
        self.assertEqual(used[0].read_bytes(), b"isolated vocals")
        self.assertEqual(used[0].parent, self.target.folder / "cache")
        self.song.write_bytes(b"updated song")
        self.inspect()
        self.assertEqual(self.toolbox._song_stem.call_count, 2)
        self.assertNotEqual(Path(self.lip_calls()[-1]["voice_id"]), used[0])

    def test_edit_speed_and_excess_duration_need_review(self):
        self.shot["speed"] = 1.2
        self.shot["audio_slice"][1] = 10
        result = self.inspect()
        self.assertEqual(self.lip_calls()[0]["duration_s"], 3)
        self.assertIn("extends beyond", result["checks"]["lip_sync"]["evidence"])
        self.assertIn("speed", result["checks"]["song_timing"]["evidence"])

    def test_lip_check_failure_is_reported_without_retrying(self):
        self.lip_result = {"status": "error", "error": "Analysis unavailable."}
        result = self.inspect()
        self.assertIn("Analysis unavailable.", result["note"])
        self.assertEqual(len(self.lip_calls()), 1)

    def test_missing_pose_weights_do_not_start_a_download(self):
        item = {"shot": "s2", "take": "t2"}
        with patch("shared.utils.download.download_def_missing_files", return_value=["pose/model.onnx"]):
            self.toolbox._inspect_rendered_take(self.ctx, self.target, item)
        self.assertEqual(item["inspection"]["checks"]["lip_sync"]["status"], "review")
        self.assertFalse(self.lip_calls())
