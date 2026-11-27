# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import unittest
from pathlib import Path
from types import SimpleNamespace

from plugins.showrunner import production, templates
from plugins.showrunner.service import Showrunner
from plugins.showrunner.toolbox import ShowrunnerToolbox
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
        self.target = SimpleNamespace(snapshot=lambda: self.doc, resolve=lambda path: Path(path))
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


if __name__ == "__main__":
    unittest.main()
