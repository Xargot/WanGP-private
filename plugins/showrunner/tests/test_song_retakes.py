import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from plugins.showrunner import production
from plugins.showrunner.service import Showrunner
from plugins.showrunner.toolbox import ShowrunnerToolbox


class SongRetakeTests(unittest.TestCase):
    def setUp(self):
        self.doc = production.new_document("Music video", "music_video", song="media/song.wav")
        self.shot = production.normalize_shot({
            "id": "s2", "intent": "The lead holds out a hand", "audio_slice": [5, 10],
            "generation": {"template": "gen_video_with_refs",
                           "settings": {"prompt": "The lead holds out a hand outdoors."}},
            "takes": [{"id": "t1", "path": "media/original.mp4", "duration_s": 5.0,
                       "settings": {"prompt": "The lead holds out a hand while rapping.",
                                    "audio_guide": "media/slices/original.wav"}}],
        })
        self.doc["shots"] = [production.normalize_shot({"id": "s1", "duration_s": 5}), self.shot]
        self.doc["edit"]["audio_mode"] = "song"
        entry = {"task": "gen_video_with_refs", "name": "Reference video", "default": True,
                 "refs": True, "audio": False, "soundtrack": "AS"}
        host = SimpleNamespace(shot_size=lambda *args, **kwargs: "832x480", catalog=lambda doc: [entry])
        self.target = SimpleNamespace(snapshot=lambda: self.doc, resolve=lambda path: Path(path))
        self.ctx = SimpleNamespace(virtualize=lambda path: path)
        self.toolbox = ShowrunnerToolbox(host)

    def prepared(self):
        return self.toolbox._generation(self.ctx, self.target, self.shot)

    def test_visual_redo_preserves_vocal_performance(self):
        before = copy.deepcopy(self.shot)
        prepared = self.prepared()
        self.assertIn("holds out a hand outdoors", prepared["prompt"])
        self.assertIn("mouth movements", prepared["prompt"])
        self.assertIn("supplied song", prepared["prompt"])
        self.assertEqual(prepared["audio_prompt_type"], "AS")
        self.assertEqual(prepared["audio_guide"], str(Path("media/song.wav")))
        self.assertEqual(self.shot, before)

    def test_detects_drift_before_any_takes_exist(self):
        self.shot["takes"] = []
        self.shot["audio_slice"] = [7, 12]
        self.assertIn("2.00 s", " ".join(production.song_drift(self.doc)))

    def test_retake_rejects_implicit_length_far_beyond_song_cue(self):
        self.doc["edit"]["audio_mode"] = "mix"
        self.shot["duration_s"] = 128.75
        self.shot["trim"] = [0, 129]
        with self.assertRaisesRegex(ValueError, "5 s song cue"):
            self.prepared()

    def test_retake_allows_frame_alignment_near_song_cue(self):
        self.shot["duration_s"] = 5.167
        self.assertEqual(self.prepared()["video_length"], "5.167s")

    def test_retake_checks_explicit_seconds_and_reused_frame_lengths(self):
        settings = self.shot["generation"]["settings"]
        for length in ("129s", 3096):
            with self.subTest(length=length):
                settings.update(video_length=length, force_fps=24)
                with self.assertRaisesRegex(ValueError, "5 s song cue"):
                    self.prepared()
        settings.update(video_length="5s", duration_seconds=129)
        with self.assertRaisesRegex(ValueError, "5 s song cue"):
            self.prepared()

    def test_pinned_retake_rebuilds_references_and_can_reuse_seed_zero(self):
        self.shot["audio_slice"] = None
        self.shot["cast_photo_pins"] = {}
        self.shot["chosen_take"] = "t1"
        self.shot["takes"][0]["settings"]["seed"] = 0
        self.shot["takes"][0]["tier"] = "final"
        service = Mock()
        service.store.get.return_value = self.target
        result = Showrunner.rerun(service, "production", "s2", new_seed=False)
        service.render_directly.assert_called_once_with("production", ["s2"], final=True, new_seed=0)
        self.assertEqual(result, {"shot": "s2", "status": "rendering"})

    def test_inferred_song_slice_still_checks_render_length(self):
        self.shot["audio_slice"] = None
        song = str(Path("media/song.wav"))
        self.target.folder = Path(".")
        ctx = Mock(resolve=Path, virtualize=str)
        self.toolbox._generation_with_loras = Mock(return_value=({
            "audio_guide": song, "video_length": "129s", "prompt": "Lead raps.",
        }, None))
        with patch("plugins.showrunner.toolbox.media.audio_slice", return_value=Path("media/cue.wav")) as slice_audio:
            with self.assertRaisesRegex(ValueError, "129 s planned render exceeds its 5 s song cue"):
                self.toolbox.render_shot(ctx, self.target, "s2")
        slice_audio.assert_called_once_with(Path(song), 5.0, 10.0, Path("media/slices"))
        ctx.call.assert_not_called()

    def test_named_followup_cannot_change_other_shots_or_shot_timing(self):
        self.doc["director"].update(state="running", task="message", shots=["s2"])
        self.toolbox._own = Mock(return_value=self.target)
        self.toolbox._production = Mock(return_value=self.target)
        self.toolbox._apply = Mock()
        with self.assertRaisesRegex(ValueError, "s1 cannot change"):
            self.toolbox.update_shot(self.ctx, "test", "s1", {"camera": "Close-up"})
        for fields in ({"duration_s": 129}, {"trim": [0, 129]}, {"audio_slice": [0, 129]}, {"video_length": "129s"}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "keeps the shot's timing"):
                self.toolbox.update_shot(self.ctx, "test", "s2", fields)
        self.toolbox._apply.assert_not_called()

    def test_intentionally_silent_retake_keeps_user_prompt(self):
        prompt = "The lead watches the dancers without singing."
        self.shot["generation"]["settings"]["prompt"] = prompt
        self.assertEqual(self.prepared()["prompt"], prompt)

    def test_first_take_and_non_vocal_cutaway_use_saved_prompt(self):
        prompt = self.shot["generation"]["settings"]["prompt"]
        old_takes = self.shot["takes"]
        self.shot["takes"] = []
        self.assertEqual(self.prepared()["prompt"], prompt)
        self.shot["takes"] = old_takes
        self.shot["takes"][0]["settings"]["prompt"] = "The lead watches the cars."
        self.assertEqual(self.prepared()["prompt"], prompt)

    def test_explicit_non_song_audio_does_not_get_a_song_cue(self):
        settings = self.shot["generation"]["settings"]
        settings["audio_guide"] = "media/alternate.wav"
        self.assertEqual(self.prepared()["prompt"], settings["prompt"])


if __name__ == "__main__":
    unittest.main()
