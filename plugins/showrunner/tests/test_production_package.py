# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import copy
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from plugins.showrunner import media, production
from plugins.showrunner.api import create_app
from plugins.showrunner.service import Showrunner
from plugins.showrunner.store import ProductionStore
from plugins.showrunner.toolbox import ShowrunnerToolbox


def shot_edit(shot, **fields):
    return {"op": "update_shot", "shot": shot, "fields": fields}


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = ProductionStore(Path(tmp.name) / "productions")
        self.prod = prod = store.create("Phase four", "music_video")
        self.song = prod.folder / "media" / "score.wav"
        self.song.write_bytes(b"testing")
        self.entry = {"name": "Studio", "label": "Studio", "category": "Video", "default": True, "task": "gen_video", "model_type": "studio",
                      "frames": "SVE", "frame_modes": "TSEV", "audio": True, "soundtrack": "AS",
                      "refs": False, "take_frames": [1, 1, 10], "reference_frame_offset": 1,
                      "overlap": 2, "longest_frames": 41, "window_max": 41, "sliding_window": True,
                      "reference_video_mode": "", "latent_size": 1}
        basic = {**self.entry, "name": "Start only", "default": False, "frames": "S", "model_type": "start"}
        self.host = SimpleNamespace(
            template_catalog=lambda _: [self.entry, basic],
            settings=lambda: {"cast_loras": False, "any_shot_length": True},
            prompt_rules=lambda: {},
            director_info=lambda: {"available": True, "reason": ""},
            production_workspace=lambda title, folder: str(folder),
            gpu_turn=lambda cancelled: nullcontext(),
            expand_generation=lambda settings, workspace: {"model_type": "studio", **settings},
            validate_package_generation=Mock(),
            submit_generation=Mock(),
        )
        self.service = Showrunner(store, self.host)
        self.toolbox = ShowrunnerToolbox(self.service)
        self.client = TestClient(create_app(self.service))
        self.url = f"/api/productions/{prod.id}/director"
        prod.apply([{"op": "brief", "fields": {"song": "media/score.wav", "review_before_edit": True}}, {
            "op": "add_shots", "shots": [
                {"title": "A door opens", "duration_s": 2, "intent": "The door opens."},
                {"title": "Person waves", "duration_s": 4, "intent": "A person waves.", "audio_slice": [3, 7],
                 "continues": True},
                {"title": "Cutaway", "duration_s": 2, "intent": "A table is shown."},
            ],
        }, {"op": "shot_tracks", "shot": "s2",
             "actions": [{"start_s": 1, "end_s": 3, "action": "raise hand", "repetition": "once"}],
             "clip_plan": [{"start_s": 0, "end_s": 2}, {"start_s": 2, "end_s": 4}]}], by="user")
        upstream = prod.folder / "media" / "opening.mp4"
        upstream.write_bytes(b"upstream")
        self.facts = {"kind": "video", "width": 64, "height": 64, "fps": 10, "duration_s": 2,
                      "has_audio": True, "codec": "h264"}
        prod.apply([{"op": "add_take", "shot": "s1", "take": {**self.facts, "path": prod.rel(upstream)}}], by="user")
        prod.apply([{"op": "verdict", "shot": "s1", "ok": True}], by="user")

    def request(self, method, path, payload=None, expected=200):
        response = self.client.request(method, self.url + path, json=payload)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def preview(self, shots="s2,s3"):
        return self.request("GET", f"/package/preview?shots={shots}")

    def approve(self, preview):
        return self.request("POST", "/package/approve", {"token": preview["id"], "shots": preview["shots"]})

    def wait(self):
        until = time.monotonic() + 4
        while self.service.packages.busy(self.prod.id) and time.monotonic() < until:
            time.sleep(.01)
        self.assertFalse(self.service.packages.busy(self.prod.id))
        return self.request("GET", "/package")["package"]

    def mock_media(self):
        directory = self.prod.folder / "media"
        sequence = iter(range(40))
        def fake_window(path, first, frames, fps, out, **kwargs):
            file = directory / f"window-{next(sequence)}.mp4"
            file.write_bytes(b"window")
            return file
        def fake_audio(path, first, end, folder):
            file = directory / f"audio-{first}-{end}.wav"
            file.write_bytes(b"audio")
            return file
        def fake_probe(path):
            return {**self.facts, "duration_s": 3 if Path(path).stem.startswith("queued-") else 2}
        def take_facts(target, path):
            return {**self.facts, "path": target.rel(path), "duration_s": 4 if Path(path).stem == "joined" else 2}
        def join(paths, folder):
            file = directory / "joined.mp4"
            file.write_bytes(b"joined")
            return file
        window = patch.object(media, "video_window", side_effect=fake_window).start()
        audio = patch.object(media, "audio_slice", side_effect=fake_audio).start()
        patch.object(media, "probe", side_effect=fake_probe).start()
        patch.object(media, "join_package_clips", side_effect=join).start()
        patch.object(self.service, "take_facts", side_effect=take_facts).start()
        self.addCleanup(patch.stopall)
        self.host.submit_generation.side_effect = lambda settings, *args, **kwargs: self.fake_job()
        return window, audio

    def fake_job(self):
        path = self.prod.folder / "media" / f"queued-{self.host.submit_generation.call_count}.mp4"
        path.write_bytes(b"queued")
        return SimpleNamespace(result=lambda: SimpleNamespace(success=True, generated_files=[str(path)], errors=[]),
                               cancel=lambda: None)

    def add_reference_fixture(self):
        self.entry.update(refs=True, reference_image_limit=9, reference_picture_tag="<Picture {index}>",
                          reference_video_mode="I", reference_prompt_mode="PW")
        for path in ("media/master.png", "media/pin.png", "media/alternate.png", "media/second.png", "media/open.png"):
            (self.prod.folder / path).write_bytes(b"image")
        self.prod.apply([
            {"op": "add_cast", "fields": {"name": "Taylor", "master": "media/master.png",
                                            "images": ["media/master.png", "media/pin.png", "media/alternate.png"]}},
            {"op": "add_cast", "fields": {"name": "Casey", "master": "media/second.png",
                                            "images": ["media/second.png"]}},
        ])

    def test_director_single_shot_pin_preview_staleness_and_alternate_take_guard(self):
        self.add_reference_fixture()
        self.prod.apply([{"op": "brief", "fields": {"plan_first": False}}, shot_edit(
            "s3", cast=["c1"], generation={"settings": {"image_start": "media/open.png", "image_refs": ["media/master.png"]}})])
        before = self.request("GET", "/prompt/s3")
        self.prod.apply([shot_edit("s3", cast_photo_pins={"c1": ["media/pin.png"]})])
        preview = self.request("GET", "/prompt/s3")
        self.assertNotEqual(before["token"], preview["token"])
        self.request("POST", "/prompt/s3", {"token": before["token"]}, 409)
        self.assertEqual(preview["image_refs"], ["media/pin.png"])
        self.assertIn("<Picture 2> shows Taylor.", preview["reference_prompt"])
        refs = self.request("GET", "/references?shot=s3")["shots"][0]["reusable_assets"]
        self.assertEqual([item["path"] for item in refs if item.get("pinned")], ["media/pin.png"])
        plan = self.preview("s3")
        self.assertEqual(plan["steps"][0]["settings"]["image_refs"], ["media/pin.png"])
        self.assertIn("<Picture 2> shows Taylor.", plan["steps"][0]["settings"]["prompt"])
        self.request("POST", "/prompt/s3", {"token": preview["token"]})
        self.assertNotIn("<Picture 2>", production.shot_prompt(self.prod.snapshot()["shots"][2]))
        self.prod.apply([{"op": "shot_previs", "shot": "s3", "slot": "end_keyframe", "path": "media/open.png"}])
        result = self.client.post(f"/api/productions/{self.prod.id}/shots/s3/previs/promote", json={"slot": "end_keyframe"})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIn("<Picture 3> shows Taylor.", self.request("GET", "/prompt/s3")["reference_prompt"])
        ctx = SimpleNamespace(outputs_dir=self.prod.folder / "media", virtualize=lambda path: "@outputs/" + Path(path).name)
        refs = self.toolbox.director_references(ctx, self.prod.id, "s3")["shots"][0]["reusable_assets"]
        self.assertEqual([item["path"] for item in refs if item.get("pinned")], ["@outputs/pin.png"])
        with patch.object(self.service, "add_take") as add_take, self.assertRaisesRegex(ValueError, "has pinned reference photos"):
            self.toolbox.record_take(ctx, self.prod.id, "s3", media="an-unverified-take.mp4")
        add_take.assert_not_called()
        self.host.submit_generation.assert_not_called()

    def test_pins_persist_and_match_board_and_full_package_payloads(self):
        self.add_reference_fixture()
        self.mock_media()
        self.prod.apply([
            shot_edit("s2", cast=["c1"], cast_photo_pins={"c1": ["media/pin.png"]}),
            shot_edit("s3", cast=["c1", "c2"], cast_photo_pins={"c1": ["media/alternate.png"]},
                      generation={"settings": {"image_start": "media/open.png",
                                                "image_refs": ["media/master.png", "media/second.png"]}}),
        ])
        reopened = ProductionStore(self.service.store.root).get(self.prod.id)
        self.assertEqual(reopened.snapshot()["shots"][2]["cast_photo_pins"], {"c1": ["media/alternate.png"]})
        original_settings = reopened.snapshot()["shots"][2]["generation"]["settings"]
        url = f"/api/productions/{self.prod.id}/render"
        for i in range(2):
            response = self.client.post(url, json={"shots": ["s3"]})
            self.assertEqual(response.status_code, 200, response.text)
            deadline = time.monotonic() + 4
            while self.service._renders and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertFalse(self.service._renders)
            self.assertEqual(self.host.submit_generation.call_count, i + 1)
            payload = self.host.submit_generation.call_args.args[0]
            self.assertEqual([Path(path).name for path in payload["image_refs"]], ["alternate.png", "second.png"])
            self.assertIn("<Picture 2> shows Taylor. <Picture 3> shows Casey.", payload["prompt"])
            self.assertEqual(self.prod.snapshot()["shots"][2]["generation"]["settings"].get("image_refs"), original_settings["image_refs"])

        preview = self.request("GET", "/package/preview")
        self.assertEqual([step["id"] for step in preview["steps"]], ["s2:1", "s2:2", "s3:1"])
        self.assertEqual([step["settings"]["image_refs"] for step in preview["steps"]],
                         [["media/pin.png"], ["media/pin.png"], ["media/alternate.png", "media/second.png"]])
        self.approve(preview)
        token = preview["id"]
        for step in preview["steps"]:
            self.request("POST", "/package/run", {"token": token})
            saved = self.wait()
            clip = saved["clips"][step["id"]]
            self.assertEqual(clip["status"], "review", saved)
            sent = self.host.submit_generation.call_args.args[0]
            self.assertEqual(sent, self.host.validate_package_generation.call_args.args[0])
            self.assertEqual([Path(path).name for path in sent["image_refs"]],
                             [Path(path).name for path in step["settings"]["image_refs"]])
            self.assertEqual(sent["prompt"], step["settings"]["prompt"])
            self.request("POST", "/package/review", {"token": token, "step": step["id"], "accept": True})
        self.assertEqual(self.wait()["state"], "complete")

    def test_package_pin_limits_and_missing_media_fail_before_approval(self):
        self.add_reference_fixture()
        self.prod.apply([shot_edit("s3", cast=["c1"], cast_photo_pins={"c1": ["media/pin.png", "media/alternate.png"]})])
        self.entry["reference_image_limit"] = 1
        result = self.request("GET", "/package/preview?shots=s3", expected=400)
        self.assertIn("model limit: 1", result["detail"])
        self.entry["reference_image_limit"] = 9
        (self.prod.folder / "media" / "alternate.png").unlink()
        result = self.request("GET", "/package/preview?shots=s3", expected=400)
        self.assertIn("alternate.png", result["detail"])
        self.host.submit_generation.assert_not_called()

    def test_prompt_preview_does_not_edit_and_requires_current_token(self):
        self.prod.apply([shot_edit("s2", generation={"settings": {"prompt": "A manual prompt."}})])
        preview = self.request("GET", "/prompt/s2")
        self.assertIn("exactly once", preview["compiled"])
        self.assertEqual(preview["current"], "A manual prompt.")
        self.assertEqual(production.shot_prompt(self.prod.snapshot()["shots"][1]), preview["current"])
        self.prod.apply([shot_edit("s2", camera="Wide frame")])
        self.request("POST", "/prompt/s2", {"token": preview["token"]}, 409)
        fresh = self.request("GET", "/prompt/s2")
        self.request("POST", "/prompt/s2", {"token": fresh["token"]})
        self.assertIn("Wide frame", production.shot_prompt(self.prod.snapshot()["shots"][1]))
        self.prod.apply([shot_edit("s2", locked=True)])
        locked = self.request("GET", "/prompt/s2")
        self.request("POST", "/prompt/s2", {"token": locked["token"]}, 409)
        self.host.submit_generation.assert_not_called()

    def test_previews_are_user_authorized_and_reject_saved_model_override(self):
        for mode in ("supervised", "collaborative", "autonomous"):
            self.prod.apply([{"op": "director_autonomy", "autonomy": mode}])
            self.prod.apply([shot_edit("s3", intent=f"Table composition for {mode}.")])
            package = self.preview()
            self.request("POST", "/package/run", {"token": package["id"]}, 409)
            with self.assertRaisesRegex(ValueError, "only by the Director"):
                self.prod.apply([{"op": "director_package", "package": {}}], by="deepy")
            self.assertEqual(self.approve(package)["package"]["approved_by"], "user")
            self.host.submit_generation.assert_not_called()
        self.prod.apply([shot_edit("s2", generation={"settings": {"template": "gen_video/Start only"}})])
        self.assertEqual(self.request("GET", "/prompt/s2")["capabilities"]["model"], "start")
        self.request("GET", "/package/preview?shots=s2", expected=400)

    def test_two_clip_package_waits_for_review_and_preserves_song_offsets(self):
        windows, audio = self.mock_media()
        before = self.prod.snapshot()
        preview = self.preview()
        steps = preview["steps"]
        self.assertEqual([step["id"] for step in steps], ["s2:1", "s2:2", "s3:1"])
        self.assertEqual([step["clip"]["audio_slice"] for step in steps[:2]], [[3, 5], [5, 7]])
        self.assertIn("exactly once", steps[0]["settings"]["prompt"])
        self.assertNotIn("exactly once", steps[1]["settings"]["prompt"])
        self.assertIn("already underway", steps[1]["settings"]["prompt"])
        self.assertEqual(self.prod.snapshot(), before)
        self.approve(preview)
        token = preview["id"]
        self.request("POST", "/package/run", {"token": token})
        first = self.wait()
        self.assertEqual(first["clips"]["s2:1"]["status"], "review", first)
        self.request("POST", "/package/run", {"token": token}, 409)
        self.request("POST", "/package/review", {"token": token, "step": "s2:1", "accept": True})
        self.request("POST", "/package/run", {"token": token})
        second = self.wait()
        self.assertEqual(second["clips"]["s2:2"]["status"], "review", second)
        self.request("POST", "/package/review", {"token": token, "step": "s2:2", "accept": True})
        final = self.prod.snapshot()
        self.assertEqual([s["id"] for s in final["shots"]], ["s1", "s2", "s3"])
        self.assertEqual(production.chosen_take(final["shots"][1])["duration_s"], 4)
        self.assertEqual(final["shots"][2], before["shots"][2])
        sent = [call.args[0] for call in self.host.submit_generation.call_args_list]
        validated = [call.args[0] for call in self.host.validate_package_generation.call_args_list]
        self.assertEqual(sent, validated)
        self.assertEqual([call.args[1:3] for call in windows.call_args_list], [(18, 2), (2, 20), (18, 2), (2, 20)])
        self.assertEqual([tuple(round(x, 2) for x in call.args[1:3]) for call in audio.call_args_list],
                         [(3, 5), (2.8, 5), (5, 7), (4.8, 7)])
        self.prod.apply([shot_edit("s1", trim=[0, 1.9])])
        state = self.request("GET", "/package")
        self.assertEqual(state["stale"], ["s2:1", "s2:2"], state)
        self.request("POST", "/package/run", {"token": token}, 409)

    def test_duplicate_run_and_cancel_do_not_resubmit(self):
        self.mock_media()
        preview = self.preview()
        self.approve(preview)
        token = preview["id"]
        started = threading.Event()
        exit_job = threading.Event()
        def submit(*args, **kwargs):
            started.set()
            job = self.fake_job()
            result = job.result
            def wait_result():
                if not exit_job.wait(3):
                    raise RuntimeError("Fixture wait timed out")
                return result()
            return SimpleNamespace(result=wait_result, cancel=exit_job.set)
        self.host.submit_generation.side_effect = submit
        self.addCleanup(exit_job.set)
        self.request("POST", "/package/run", {"token": token})
        self.assertTrue(started.wait(2))
        self.request("POST", "/package/run", {"token": token}, 409)
        self.request("POST", "/package/pause", {"token": token})
        state = self.wait()
        self.assertEqual(state["state"], "paused")
        self.assertEqual(self.host.submit_generation.call_count, 1)
        self.request("POST", "/package/run", {"token": token}, 409)

    def test_deepy_with_review_off_advances_after_inspection_and_keeps_validated_settings(self):
        self.mock_media()
        self.prod.apply([{"op": "brief", "fields": {"review_before_edit": False}}])
        preview = self.preview("s3")
        self.approve(preview)
        token = preview["id"]
        with patch.object(self.service.director, "start") as start:
            boot = self.request("POST", "/package/run", {"token": token, "handoff": True})
            start.assert_called_once_with(self.prod.id, "package", new_version=False, _package_token=token)
        self.assertEqual(boot["package"]["state"], "running")
        self.request("POST", "/package/run", {"token": token, "handoff": True}, 409)
        self.host.submit_generation.assert_not_called()
        recorded = []
        def tool(name, settings):
            recorded.append((name, copy.deepcopy(settings)))
            if name == "wangp_validate":
                return {"valid": True, "next_call": {"arguments": {"validation_id": "native-id"}}}
            self.assertEqual(settings, {"validation_id": "native-id"})
            path = self.prod.folder / "media" / "queued-deepy.mp4"
            path.write_bytes(b"generated")
            return {"outputs": [{"path": str(path), "media_id": "file:queued-deepy.mp4"}]}
        ctx = SimpleNamespace(outputs_dir=self.prod.folder / "media", virtualize=str, resolve=Path,
                              call=tool, cancelled=lambda: False, progress=lambda **kwargs: None)
        with patch("plugins.showrunner.take_inspection.inspect", return_value={"outcome": "pass", "note": "Verified"}):
            result = self.toolbox.director_package_step(ctx, self.prod.id, token, "s3:1")
        self.assertEqual(result["state"], "complete", result)
        self.assertEqual([item[0] for item in recorded], ["wangp_validate", "wangp_generate"])
        self.assertEqual(production.chosen_take(self.prod.snapshot()["shots"][2])["inspection"]["outcome"], "pass")


    def test_missing_or_uncertain_inspection_requires_review_without_repeating(self):
        self.mock_media()
        self.prod.apply([{"op": "brief", "fields": {"review_before_edit": False}}])
        preview = self.preview("s3")
        self.approve(preview)
        token = preview["id"]
        with patch.object(self.service.director, "start"):
            self.request("POST", "/package/run", {"token": token, "handoff": True})
        calls = []
        def tools(name, arguments):
            calls.append(name)
            if name == "wangp_validate":
                return {"valid": True, "next_call": {"arguments": {"validation_id": "native-id"}}}
            path = self.prod.folder / "media" / "queued-deepy.mp4"
            path.write_bytes(b"generated")
            return {"outputs": [{"path": str(path), "media_id": "file:queued-deepy.mp4"}]}
        ctx = SimpleNamespace(outputs_dir=self.prod.folder / "media", virtualize=str, resolve=Path,
                              call=tools, cancelled=lambda: False, progress=lambda **kwargs: None)
        with patch("plugins.showrunner.take_inspection.inspect", side_effect=RuntimeError("Inspector unavailable")):
            result = self.toolbox.director_package_step(ctx, self.prod.id, token, "s3:1")
        self.assertEqual(result["state"], "paused")
        self.assertIsNone(result["next"])
        self.assertIn("Inspector unavailable", result["message"])
        self.request("POST", "/package/run", {"token": token, "handoff": True}, 409)
        with self.assertRaisesRegex(ValueError, "next step ID"):
            self.toolbox.director_package_step(ctx, self.prod.id, token, "s3:1")
        self.assertEqual(calls, ["wangp_validate", "wangp_generate"])
        self.assertIsNone(production.chosen_take(self.prod.snapshot()["shots"][2]))

    def test_interrupted_handoff_persists_and_requires_an_explicit_run(self):
        preview = self.preview("s3")
        self.approve(preview)
        token = preview["id"]
        with patch.object(self.service.director, "start"):
            self.request("POST", "/package/run", {"token": token, "handoff": True})
        self.request("POST", "/package/pause", {"token": "wrong"}, 409)
        self.service.packages.handoff_finished(self.prod.id, token)
        reloaded = ProductionStore(self.service.store.root).get(self.prod.id).snapshot()
        self.assertEqual(reloaded["schema"], 1)
        self.assertEqual(reloaded["director_package"]["state"], "paused")
        self.assertIn("stopped before finishing", reloaded["director_package"]["message"])
        self.assertIsNone(self.service.packages.progress(self.prod.id)["next"])
        self.host.submit_generation.assert_not_called()

    def test_manual_prompt_and_invalid_clip_or_dependency_are_checked_before_submit(self):
        manual = "A manual prompt about a cup on a table."
        self.prod.apply([shot_edit("s3", generation={"settings": {"prompt": manual}})])
        package = self.preview("s3")
        self.assertEqual(package["steps"][0]["settings"]["prompt"], manual)
        self.assertEqual(package["steps"][0]["prompt_source"], "saved")
        self.prod.apply([{"op": "shot_tracks", "shot": "s2",
                          "actions": [{"start_s": 0, "end_s": 1, "action": "raise hand", "repetition": "once"}]}])
        later = self.preview("s2")["steps"][1]["settings"]["prompt"]
        self.assertNotIn("waves", later)
        self.assertNotIn("raise hand", later)
        self.prod.apply([{"op": "shot_tracks", "shot": "s2",
                          "clip_plan": [{"start_s": 0, "end_s": 1}, {"start_s": 2, "end_s": 4}]}])
        self.assertIn("clip_plan", self.request("GET", "/package/preview?shots=s2", expected=400)["detail"].lower())
        self.prod.apply([shot_edit("s1", end_on={"shot": "s2", "at": "start"})])
        self.assertIn("cycle", self.request("GET", "/package/preview?shots=s1,s2", expected=400)["detail"].lower())
        self.host.submit_generation.assert_not_called()

    def test_continuation_prepare_drops_preset_duration_seconds_and_preserves_single_clip_trim(self):
        self.host.expand_generation = lambda settings, workspace: {"model_type": "studio", "duration_seconds": 5, **settings}
        self.prod.apply([shot_edit("s3", duration_s=5.0, trim=[0.5, 4.5])])
        preview = self.preview("s2,s3")
        # Single-clip shot s3 keeps its saved trim instead of wiping it to None.
        s3_step = next(step for step in preview["steps"] if step["id"] == "s3:1")
        self.assertEqual(s3_step["clip"]["trim"], [0.5, 4.5])
        # Continuing clip s2:1 must not resurrect preset duration_seconds when _continuation popped it.
        self.approve(preview)
        doc = self.prod.snapshot()
        saved = doc["director_package"]
        s2_step = saved["plan"]["steps"][0]
        from plugins.showrunner.service import _DirectContext
        ctx = _DirectContext(self.service, self.prod)
        self.mock_media()
        expanded, _ = self.service.packages._prepare(self.prod, doc, saved, s2_step, ctx)
        self.assertNotIn("duration_seconds", expanded)
        self.assertEqual(expanded["video_length"], 21)
        # Multi-clip shot with a non-empty trim is cleanly rejected before splitting.
        self.prod.apply([shot_edit("s2", trim=[0.5, 3.5])])
        self.assertIn("trim", self.request("GET", "/package/preview?shots=s2", expected=400)["detail"].lower())

    def test_package_mode_blocks_all_non_package_writes_and_resume_and_logs_cleanly(self):
        from plugins.showrunner import director as director_mod
        self.host.director_unavailable = lambda: ""
        self.host.prompt_guide = lambda model_type: ""
        self.host.encode_settings = lambda: ([], [], ".mp4")
        self.prod.apply([{"op": "director", "fields": {"state": "running", "task": "package",
                                                       "workspace": str(self.prod.folder / "media")}}],
                        by="system", record=False)
        ctx = SimpleNamespace(outputs_dir=self.prod.folder / "media", virtualize=str, resolve=Path,
                              cancelled=lambda: False, call=lambda *a, **k: {"status": "ok"},
                              progress=lambda **k: None)
        for call in (
            lambda: self.toolbox.add_shots(ctx, self.prod.id, [{"title": "Extra", "duration_s": 2, "intent": "No"}]),
            lambda: self.toolbox.cast(ctx, self.prod.id, name="Extra", role="extra"),
            lambda: self.toolbox.assemble(ctx, self.prod.id),
            lambda: self.toolbox.edit(ctx, self.prod.id, subtitles=[]),
        ):
            with self.assertRaisesRegex(ValueError, "approved package"):
                call()
        # Resuming a paused package task from the Deepy panel must be rejected cleanly.
        self.prod.apply([{"op": "director", "fields": {
            "state": "paused", "task": "package",
            "paused": {"task": "package", "shots": [], "message": "", "new_version": False},
        }}], by="system", record=False)
        with self.assertRaisesRegex(ValueError, "Director"):
            self.service.director.start(self.prod.id, "resume")
        self.assertIn("package", director_mod.Director._log_line("package", "", [], False).lower())

    def test_apply_prompt_invalidates_shot_approval(self):
        self.prod.apply([{"op": "shot_tracks", "shot": "s3", "approved": True}], by="user")
        self.assertTrue(self.prod.snapshot()["shots"][2]["approved"])
        preview = self.request("GET", "/prompt/s3")
        self.request("POST", "/prompt/s3", {"token": preview["token"]})
        self.assertFalse(self.prod.snapshot()["shots"][2]["approved"])

    def test_interrupted_rendering_clip_recovers_and_allows_replacement_approval(self):
        preview = self.preview("s3")
        self.approve(preview)
        token = preview["id"]
        saved = self.prod.snapshot()["director_package"]
        saved["state"] = "running"
        saved["clips"]["s3:1"] = {"key": saved["plan"]["steps"][0]["key"], "status": "rendering", "attempt": "crashed"}
        self.service.packages._save(self.prod, saved)
        # Simulate recovery after crash/restart (no live worker in _active) followed by editing s3 and approving replacement.
        self.request("POST", "/package/pause", {"token": token})
        after_pause = self.prod.snapshot()["director_package"]
        self.assertEqual(after_pause["state"], "paused")
        self.assertEqual(after_pause["clips"]["s3:1"]["status"], "failed")
        self.prod.apply([shot_edit("s3", intent="Updated table shot.")])
        fresh = self.preview("s3")
        approved = self.approve(fresh)
        self.assertEqual(approved["package"]["plan"]["id"], fresh["id"])

    def test_deepy_handoff_resolves_virtual_paths_for_inspection_and_published_take(self):
        self.mock_media()
        cast_dir = self.prod.folder / "media" / "cast"
        cast_dir.mkdir(parents=True, exist_ok=True)
        master = cast_dir / "hero.png"
        face = cast_dir / "hero_face.png"
        master.write_bytes(b"PNG")
        face.write_bytes(b"PNG")
        self.entry["refs"] = True
        self.prod.apply([
            {"op": "brief", "fields": {"review_before_edit": False}},
            {"op": "add_cast", "fields": {"name": "Maya", "master": "media/cast/hero.png", "images": ["media/cast/hero.png", "media/cast/hero_face.png"]}},
            shot_edit("s3", cast=["c1"], generation={"settings": {"image_refs": ["media/cast/hero_face.png"]}}),
        ], by="user")
        preview = self.preview("s3")
        self.approve(preview)
        token = preview["id"]
        with patch.object(self.service.director, "start"):
            self.request("POST", "/package/run", {"token": token, "handoff": True})
        media_root = (self.prod.folder / "media").resolve()

        def virtualize(path):
            rel = Path(path).resolve().relative_to(media_root).as_posix()
            return f"@outputs/{rel}"

        def resolve(ref):
            text = str(ref)
            if text.startswith("@outputs/"):
                return media_root / text[len("@outputs/"):]
            return Path(text)

        def tool(name, args):
            if name == "wangp_validate":
                return {"valid": True, "next_call": {"arguments": {"validation_id": "v-virt"}}}
            out = media_root / "queued-virt.mp4"
            out.write_bytes(b"MP4")
            return {"outputs": [{"path": virtualize(out), "media_id": "file:queued-virt.mp4"}]}

        ctx = SimpleNamespace(outputs_dir=media_root, virtualize=virtualize, resolve=resolve,
                              call=tool, cancelled=lambda: False, progress=lambda **kwargs: None)
        seen_refs = []

        def fake_inspect(c, source, take, req, references, song_checks=None):
            seen_refs.extend(references)
            return {"outcome": "pass", "note": "Verified"}

        with patch("plugins.showrunner.take_inspection.inspect", side_effect=fake_inspect):
            result = self.toolbox.director_package_step(ctx, self.prod.id, token, "s3:1")
        self.assertEqual(result["state"], "complete", result)
        self.assertEqual(seen_refs, [("Maya", "@outputs/cast/hero_face.png")])
        published = production.chosen_take(self.prod.snapshot()["shots"][2])
        self.assertEqual(published["settings"]["image_refs"], ["media/cast/hero_face.png"])

    def test_active_package_blocks_concurrent_director_start_and_plain_rerun(self):
        self.mock_media()
        self.host.director_unavailable = lambda: ""
        self.host.run_director = Mock()
        clip_path = self.prod.folder / "media" / "s3-old.mp4"
        clip_path.write_bytes(b"MP4")
        self.prod.apply([{"op": "add_take", "shot": "s3", "take": {**self.facts, "path": "media/s3-old.mp4",
                                                                   "settings": {"prompt": "Table."}}}], by="user")
        preview = self.preview("s3")
        self.approve(preview)
        token = preview["id"]
        with patch.object(self.service.director, "start"):
            self.request("POST", "/package/run", {"token": token, "handoff": True})
        with self.assertRaisesRegex(RuntimeError, "package"):
            self.service.director.start(self.prod.id, "message", "Edit s3")
        with self.assertRaisesRegex(RuntimeError, "package"):
            self.service.rerun(self.prod.id, "s3")
        self.host.run_director.assert_not_called()

    def test_plan_rebinds_deleted_song_slice_and_matches_frame_anchored_prepare_settings(self):
        start_img = self.prod.folder / "media" / "start.png"
        start_img.write_bytes(b"PNG")
        self.entry.update(refs=True, requires_image_refs=False, reference_video_mode="I")
        self.host.expand_generation = lambda settings, workspace: {
            "model_type": "studio", "video_prompt_type": "I", "duration_seconds": 5, **settings,
        }
        self.prod.apply([
            shot_edit("s3", audio_slice=[1.0, 3.0], generation={"settings": {
                "audio_guide": "media/slices/score-1.000-3.000.wav",
                "image_start": "media/start.png",
            }}),
        ], by="user")
        preview = self.preview("s3")
        step = preview["steps"][0]
        self.assertEqual(step["settings"]["audio_guide"], "media/score.wav")
        self.assertEqual(step["settings"]["image_prompt_type"], "S")
        self.assertEqual(step["settings"]["video_prompt_type"], "")
        self.assertNotIn("duration_seconds", step["settings"])
