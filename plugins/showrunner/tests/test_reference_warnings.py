import copy
import unittest

from plugins.showrunner import production, templates


class ReferenceWarningsTests(unittest.TestCase):
    def setUp(self):
        self.catalog = [{"task": "gen_video_with_refs", "name": "Reference video", "default": True,
                         "refs": True, "audio": False, "soundtrack": False}]
        self.shot = {"id": "s3", "cast": ["c1", "c2"], "duration_s": 5,
                     "generation": {"template": "gen_video_with_refs", "settings": {"image_refs": ["media/bob.jpg"]}}}
        self.doc = {"brief": {"kind": "music_video", "song": "track.wav"}, "edit": {"audio_mode": "song"},
                    "cast": [{"id": "c1", "name": "Bob", "master": "media/bob.jpg", "images": ["media/bob-alt.jpg"]},
                             {"id": "c2", "name": "Street", "role": "place", "images": ["media/street.png"]}],
                    "shots": [self.shot]}

    def warnings(self):
        return templates.reference_warnings(self.doc, self.catalog)

    def test_lint_detects_missing_location_with_explicit_portrait(self):
        self.assertEqual(templates.lint(self.doc, self.catalog), self.warnings())
        self.assertEqual(len(self.warnings()), 1)
        self.assertIn("s3: saved image_refs omit the planned pictures for Street.", self.warnings()[0])

    def test_explicit_alternatives_and_automatic_references(self):
        settings = self.shot["generation"]["settings"]
        settings["image_refs"] = ["media/./bob-alt.jpg", "media/street.png"]
        self.assertEqual(self.warnings(), [])
        settings["image_refs"] = []
        self.assertEqual(self.warnings(), [])
        self.assertEqual([path for _, path in production.pictured_cast(self.doc, self.shot)],
                         ["media/bob.jpg", "media/street.png"])

    def test_shot_look_has_priority_over_other_pictures(self):
        self.doc["cast"][0]["looks"] = [{"master": "media/bob-costume.jpg", "shots": ["s3"]}]
        settings = self.shot["generation"]["settings"]
        settings["image_refs"] = ["media/bob.jpg", "media/street.png"]
        self.assertIn("pictures for Bob.", self.warnings()[0])
        self.assertEqual(production.pictured_cast(self.doc, self.shot)[0][1], "media/bob-costume.jpg")
        settings["image_refs"][0] = "media/bob-costume.jpg"
        self.assertEqual(self.warnings(), [])

    def test_grouped_and_scoped_warnings(self):
        self.doc["shots"].append({**copy.deepcopy(self.shot), "id": "s13"})
        self.assertTrue(self.warnings()[0].startswith("s3, s13:"))
        self.assertTrue(templates.reference_warnings(self.doc, self.catalog, ["s13"])[0].startswith("s13:"))
        self.shot["locked"] = True
        self.doc["shots"][1]["source_range"] = [1, 4]
        self.assertEqual(self.warnings(), [])


if __name__ == "__main__":
    unittest.main()
