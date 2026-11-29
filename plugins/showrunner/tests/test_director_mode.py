# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from plugins.showrunner import director, director_mode, production as model
from plugins.showrunner.store import ProductionStore
from plugins.showrunner.toolbox import ShowrunnerToolbox


def _sample_catalog():
    return [
        {
            "task": "gen_video", "name": "Text2Vid Fast", "default": True, "refs": False, "audio": False, "soundtrack": False,
            "frames": "S", "window_max": 120, "take_frames": [49, 120, 24], "overlap": 24,
            "shortest_s": 2.0, "longest_s": 5.0,
        },
        {
            "task": "gen_video_with_refs", "name": "H3 Ref2VA", "default": True, "refs": True, "audio": True, "soundtrack": False,
            "frames": "SVE", "window_max": 240, "take_frames": [49, 240, 24], "overlap": 24,
            "shortest_s": 2.0, "longest_s": 10.0,
        },
    ]


class DirectorModePhase12Tests(unittest.TestCase):
    def _make_env(self, tmp):
        store = ProductionStore(Path(tmp) / "productions")
        prod = store.create("Bob's Warehouse Rap", kind="music_video", text="Comedy rap in warehouse")
        prod.apply([
            {"op": "add_cast", "member": {"name": "Bob", "role": "rapper", "description": "Red shirt, confident"}},
            {"op": "add_shots", "shots": [
                {"title": "Warehouse Verse", "duration_s": 10.0, "intent": "Bob raps in warehouse",
                 "generation": {"template": "gen_video/Text2Vid Fast", "settings": {"prompt": "Original manual prompt."}}},
                {"title": "Chorus Close-up", "duration_s": 8.0, "intent": "Bob points at camera",
                 "generation": {"template": "gen_video_with_refs/H3 Ref2VA", "settings": {"prompt": "Second shot prompt."}}},
            ]},
        ], by="user")
        ctx = SimpleNamespace(
            outputs_dir=str(prod.folder / "media"),
            virtualize=lambda p: p, resolve=Path, progress=Mock(),
            call=Mock(side_effect=AssertionError("Phase 1-2 must never call generation/render tools")),
        )
        showrunner = SimpleNamespace(store=store, catalog=lambda doc: _sample_catalog())
        toolbox = ShowrunnerToolbox(showrunner)
        return store, prod, ctx, toolbox

    # Check 1: Natural-language planning & scoped context retrieval
    def test_planning_schema_and_scoped_context_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            # In autonomous mode, AI can build initial bible + scenes + timed beats directly
            prod.apply([{"op": "director_autonomy", "autonomy": "autonomous"}], by="user")
            env_res = toolbox.director_bible(ctx, prod.id, "environments", "upsert",
                                             {"name": "Warehouse", "lighting": "dramatic shafts", "time_of_day": "night"})
            self.assertFalse(env_res["staged"])
            env_id = env_res["results"][0]["id"]

            prop_res = toolbox.director_bible(ctx, prod.id, "props", "upsert",
                                              {"name": "Microphone", "owner_cast_id": "c1", "placement": "right_hand"})
            self.assertFalse(prop_res["staged"])

            rule_res = toolbox.director_bible(ctx, prod.id, "continuity_rules", "upsert",
                                              {"domain": "character", "subject_id": "c1", "field": "wardrobe",
                                               "expected_value": "red_shirt", "rule": "Bob wears his red shirt"})
            self.assertFalse(rule_res["staged"])

            sc_res = toolbox.director_scene(ctx, prod.id, "upsert",
                                            {"title": "Warehouse Opening", "environment_id": env_id, "shot_ids": ["s1", "s2"]})
            sc_id = sc_res["results"][0]["id"]

            beat_res = toolbox.director_beats(
                ctx, prod.id, "s1",
                actions=[
                    {"start_s": 0, "end_s": 2, "subject": "c1", "action": "raise_left_hand", "target_pose": "shoulder_height", "repetition": "once"},
                    {"start_s": 2, "end_s": 4, "subject": "c1", "action": "point_at_camera", "repetition": "once"},
                    {"start_s": 4, "end_s": 8, "subject": "c1", "action": "maintain_pointing_pose", "repetition": "hold"},
                    {"start_s": 8, "end_s": 10, "subject": "c1", "action": "lower_left_hand", "repetition": "once"},
                ],
                camera_track=[
                    {"start_s": 0, "end_s": 4, "framing": "medium", "movement": "static"},
                    {"start_s": 4, "end_s": 10, "framing": "medium", "movement": "slow_dolly_in"},
                ],
                expression_track=[{"start_s": 0, "end_s": 6, "subject": "c1", "expression": "confident"}],
                audio_track=[{"start_s": 0, "end_s": 10, "kind": "vocals", "text": "Warehouse verse"}],
            )
            self.assertFalse(beat_res["staged"])

            # Scoped beat context retrieves target shot/beat, scene, and relevant bible facts without dumping unrelated data
            scoped = toolbox.director_context(ctx, prod.id, scope="beat", shot="s1", beat="a2")
            self.assertEqual(scoped["scope"]["beat_id"], "a2")
            self.assertEqual(scoped["selected_beat"]["beat"]["action"], "point_at_camera")
            self.assertEqual(scoped["scene"]["id"], sc_id)
            self.assertEqual(scoped["next_shot"]["id"], "s2")
            self.assertEqual(len(scoped["bible"]["environments"]), 1)

            # Scoped Director prompt instructs Deepy to read director_context for that beat and not render
            prompt = director.build_prompt(prod.snapshot(), "message", "Change arm at 2s", ["s1"],
                                           scope={"level": "beat", "scene_id": sc_id, "shot_id": "s1", "beat_id": "a2"})
            self.assertIn("director_context", prompt)
            self.assertIn('"beat": "a2"', prompt)
            self.assertIn("Do not launch renders", prompt)

    # Check 2: Time and scope validation (hard errors vs semantic warnings, repetition semantics, locks)
    def test_time_and_scope_validation_and_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            # Hard rejects: negative start, end <= start, out of shot duration, invalid repetition
            for bad in (
                [{"start_s": -1, "end_s": 2, "action": "a", "repetition": "once"}],
                [{"start_s": 3, "end_s": 3, "action": "a", "repetition": "once"}],
                [{"start_s": 8, "end_s": 12, "action": "a", "repetition": "once"}],
                [{"start_s": 0, "end_s": 2, "action": "a", "repetition": "invalid_mode"}],
            ):
                with self.assertRaises(model.OperationError):
                    prod.apply([{"op": "shot_tracks", "shot": "s1", "actions": bad}], by="user")

            # Valid distinct repetition semantics + overlapping actions flagged as structured warning
            res = prod.apply([{"op": "shot_tracks", "shot": "s1", "actions": [
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "point", "repetition": "once", "locked": True},
                {"id": "a2", "start_s": 3, "end_s": 7, "subject": "c1", "action": "hold_pose", "repetition": "hold"},
            ]}], by="user")
            self.assertTrue(any(w["kind"] == "track_overlap" for w in res[0]["warnings"]))

            # Locked beat hard-rejects AI modification regardless of autonomy mode
            prod.apply([{"op": "director_autonomy", "autonomy": "autonomous"}], by="user")
            with self.assertRaises(model.OperationError):
                toolbox.director_beats(ctx, prod.id, "s1", actions=[
                    {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "changed", "repetition": "once"},
                ])
            # AI cannot change autonomy or approve shots
            with self.assertRaises(model.OperationError):
                prod.apply([{"op": "director_autonomy", "autonomy": "autonomous"}], by="deepy")
            with self.assertRaises(model.OperationError):
                prod.apply([{"op": "shot_tracks", "shot": "s1", "approved": True}], by="deepy")

    # Check 3: Persistence & backward compatibility with older SCHEMA = 1 docs
    def test_persistence_reload_and_legacy_schema_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, prod, _, _ = self._make_env(tmp)
            prod.apply([
                {"op": "director_autonomy", "autonomy": "supervised"},
                {"op": "bible_upsert", "domain": "environments", "item": {"name": "Alley", "approved": True, "locked": True}},
                {"op": "scene_upsert", "scene": {"title": "Intro", "approved": True, "shot_ids": ["s1"]}},
                {"op": "shot_tracks", "shot": "s1", "approved": True,
                 "actions": [{"start_s": 0, "end_s": 2, "action": "enter", "repetition": "once", "approved": True, "locked": True}],
                 "start_state": {"lighting": "neon"}, "end_state": {"lighting": "neon"}},
            ], by="user")

            # Reload from disk into a fresh ProductionStore
            reloaded = ProductionStore(Path(tmp) / "productions").get(prod.id).snapshot()
            self.assertEqual(reloaded["director"]["autonomy"], "supervised")
            self.assertEqual(reloaded["bible"]["environments"][0]["name"], "Alley")
            self.assertTrue(reloaded["bible"]["environments"][0]["locked"])
            self.assertTrue(reloaded["scenes"][0]["approved"])
            self.assertTrue(reloaded["shots"][0]["approved"])
            self.assertTrue(reloaded["shots"][0]["actions"][0]["locked"])

            # Legacy SCHEMA = 1 document (no bible/scenes/proposals/tracks keys) loads cleanly via normalize()
            legacy_path = prod.folder / "production.json"
            raw = json.loads(legacy_path.read_text(encoding="utf-8"))
            for key in ("bible", "scenes", "proposals"):
                raw.pop(key, None)
            raw.get("director", {}).pop("autonomy", None)
            for s in raw["shots"]:
                for k in ("scene_id", "approved", "actions", "camera_track", "expression_track", "audio_track", "start_state", "end_state", "continuity_mode", "intentional_changes", "clip_plan"):
                    s.pop(k, None)
            legacy_path.write_text(json.dumps(raw), encoding="utf-8")
            migrated = ProductionStore(Path(tmp) / "productions").get(prod.id).snapshot()
            self.assertEqual(migrated["bible"]["environments"], [])
            self.assertEqual(migrated["scenes"], [])
            self.assertEqual(migrated["shots"][0]["actions"], [])
            self.assertEqual(migrated["director"]["autonomy"], "collaborative")

    # Check 4 & 6: Scoped revision, staged proposals with diffs, autonomy policy, and undo reversibility
    def test_scoped_revision_proposals_diffs_and_undo_reversibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            # User creates & approves action + camera on s1, and approves s2 separately
            prod.apply([
                {"op": "shot_tracks", "shot": "s1", "approved": True,
                 "actions": [
                     {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "point", "repetition": "once", "approved": True},
                     {"id": "a2", "start_s": 4, "end_s": 8, "subject": "c1", "action": "hold", "repetition": "hold", "approved": True},
                 ],
                 "camera_track": [{"id": "cm1", "start_s": 0, "end_s": 10, "framing": "medium", "movement": "slow_dolly_in", "approved": True}]},
                {"op": "shot_tracks", "shot": "s2", "approved": True},
            ], by="user")

            # In default collaborative mode, AI editing an already-approved shot stages a proposal (never silently overwrites!)
            staged = toolbox.director_beats(
                ctx, prod.id, "s1",
                actions=[
                    {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "point", "repetition": "once"},
                    {"id": "a2", "start_s": 4, "end_s": 8, "subject": "c1", "action": "hand_on_hip", "repetition": "hold"},
                ],
                summary="Put hand on hip at 4s",
            )
            self.assertTrue(staged["staged"])
            self.assertTrue(any(d["field"] == "actions" for d in staged["diffs"]))
            # Before acceptance, document still holds original action
            self.assertEqual(prod.snapshot()["shots"][0]["actions"][1]["action"], "hold")

            # Accept proposal -> updates only a2, preserves approved camera_track, preserves a1 approval, preserves s2 approval!
            prod.apply([{"op": "proposal_accept", "proposal": staged["proposal"]}], by="user")
            after = prod.snapshot()
            s1, s2 = after["shots"][0], after["shots"][1]
            self.assertEqual(s1["actions"][1]["action"], "hand_on_hip")
            self.assertEqual(s1["camera_track"][0]["movement"], "slow_dolly_in")
            self.assertTrue(s1["camera_track"][0]["approved"])
            self.assertTrue(s1["actions"][0]["approved"])
            self.assertFalse(s1["actions"][1]["approved"])
            self.assertFalse(s1["approved"])
            self.assertTrue(s2["approved"])  # unrelated shot keeps approval!

            # Re-accepting an already-accepted proposal raises OperationError
            with self.assertRaises(model.OperationError):
                prod.apply([{"op": "proposal_accept", "proposal": staged["proposal"]}], by="user")

            # Undo restores exact prior valid revision (including s1.approved=True and original 'hold')
            prod.undo()
            undone = prod.snapshot()
            self.assertEqual(undone["shots"][0]["actions"][1]["action"], "hold")
            self.assertTrue(undone["shots"][0]["approved"])

            # Final production authorization is ALWAYS user-only even in autonomous mode
            prod.apply([{"op": "director_autonomy", "autonomy": "autonomous"}], by="user")
            self.assertTrue(director_mode.requires_approval(prod.snapshot(), [], category="final_authorization", by="deepy"))

    # Check 5: Continuity mismatch detection vs intentional cuts/changes & bible rules
    def test_continuity_mismatches_and_intentional_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            prod.apply([
                {"op": "bible_upsert", "domain": "continuity_rules", "item": {
                    "domain": "character", "subject_id": "c1", "field": "wardrobe",
                    "expected_value": "red_shirt", "rule": "Bob wears red shirt",
                }},
                {"op": "scene_upsert", "scene": {"id": "sc1", "title": "Warehouse", "shot_ids": ["s1", "s2"]}},
                {"op": "shot_tracks", "shot": "s1", "end_state": {
                    "lighting": "moody", "characters": {"c1": {"props_held": "mic_right_hand", "wardrobe": "red_shirt"}},
                }},
                {"op": "shot_tracks", "shot": "s2", "start_state": {
                    "lighting": "moody", "characters": {"c1": {"props_held": "mic_left_hand", "wardrobe": "black_jacket"}},
                }},
            ], by="user")

            report = toolbox.director_validate(ctx, prod.id)
            warnings = [f for f in report["continuity"] if f["severity"] == "warning"]
            fields = {f["field"] for f in warnings}
            self.assertIn("props_held", fields)
            self.assertIn("wardrobe", fields)

            # Marking props_held intentional downgrades it to info; changing continuity_mode='cut' marks the cut intentional
            prod.apply([{"op": "shot_tracks", "shot": "s2",
                         "intentional_changes": [{"subject": "c1", "field": "props_held", "reason": "Off-camera hand switch"}]}], by="user")
            report2 = toolbox.director_validate(ctx, prod.id)
            props_finding = next(f for f in report2["continuity"] if f.get("field") == "props_held")
            self.assertEqual(props_finding["severity"], "info")

            prod.apply([{"op": "shot_tracks", "shot": "s2", "continuity_mode": "cut"}], by="user")
            report3 = toolbox.director_validate(ctx, prod.id)
            self.assertTrue(any(f["kind"] == "intentional_cut" and f["severity"] == "info" for f in report3["continuity"]))

    # Check 7: Backend boundary — unsupported controls flagged, zero renders launched, prompt untouched
    def test_backend_boundary_flags_unsupported_controls_without_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            # s1 uses Text2Vid Fast (max 5s window, frames='S', audio=False, no pose/camera control)
            prod.apply([
                {"op": "update_shot", "shot": "s1", "fields": {"end_on": {"shot": "s2", "at": "start"}}},
                {"op": "shot_tracks", "shot": "s1",
                 "actions": [{"start_s": 0, "end_s": 2, "action": "point", "target_pose": "arm_up", "repetition": "once"}],
                 "camera_track": [
                     {"start_s": 0, "end_s": 4, "framing": "wide", "movement": "static"},
                     {"start_s": 4, "end_s": 10, "framing": "closeup", "movement": "dolly_in"},
                 ],
                 "audio_track": [{"start_s": 0, "end_s": 5, "kind": "vocals", "text": "Rap line"}]},
            ], by="user")

            report = toolbox.director_validate(ctx, prod.id, shot="s1")
            cap_kinds = {w["kind"] for w in report["capabilities"]}
            self.assertIn("duration_exceeds_window", cap_kinds)
            self.assertIn("advisory_timing", cap_kinds)
            self.assertIn("unsupported_camera_control", cap_kinds)
            self.assertIn("unsupported_end_frame", cap_kinds)
            self.assertIn("unsupported_audio_conditioning", cap_kinds)
            # Zero renders launched & existing manual prompt completely untouched
            ctx.call.assert_not_called()
            self.assertEqual(prod.snapshot()["shots"][0]["generation"]["settings"]["prompt"], "Original manual prompt.")

    def test_deepy_instructions_skill_and_summary_expose_director_mode(self):
        from plugins.showrunner import toolbox as toolbox_mod
        skill_text = (Path(__file__).resolve().parents[1] / "skills" / "directing" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("director_context", director.INSTRUCTIONS)
        self.assertIn("staged: true", director.INSTRUCTIONS)
        self.assertIn("director_beats", toolbox_mod.GUIDE)
        self.assertIn("## 10. Director Mode", skill_text)
        self.assertIn("director_validate", skill_text)
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            toolbox.showrunner.host = SimpleNamespace(settings=lambda: {"any_shot_length": True}, prompt_rules=lambda: {})
            plan_prompt = director.build_prompt(prod.snapshot(), "plan")
            self.assertIn("director_bible", plan_prompt)
            self.assertIn("director_beats", plan_prompt)
            summary = toolbox.production(ctx, prod.id)
            self.assertIn("director_mode", summary)
            self.assertEqual(summary["director_mode"]["autonomy"], "collaborative")
            self.assertEqual(summary["director_mode"]["pending_proposals"], [])

    def test_batch_director_tools_compact_responses_and_validation_hints(self):
        from shared.mcp.v2 import function_def, invocation

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            # 1) Nested production inside `item` produces a clear location hint + Call structure example
            bible_def = function_def(toolbox.director_bible, exclude=("ctx",))
            bible_def["example"] = {"production": "<production_id>", "domain": "continuity_rules", "items": [{"rule": "Keeps red shirt"}]}
            with self.assertRaises(ValueError) as err:
                invocation({"director_bible": bible_def}, "director_bible",
                           {"domain": "continuity_rules", "item": {"production": prod.id, "field": "lighting_state"}})
            self.assertIn("inside item", str(err.exception))
            self.assertIn("Call structure:", str(err.exception))

            # 2) Empty upserts / missing remove IDs are rejected (never stage empty proposals)
            with self.assertRaises(ValueError):
                toolbox.director_scene(ctx, prod.id)
            with self.assertRaises(ValueError):
                toolbox.director_bible(ctx, prod.id, "environments")
            with self.assertRaises(ValueError):
                toolbox.director_bible(ctx, prod.id, "environments", action="remove")
            with self.assertRaises(ValueError):
                toolbox.director_scene(ctx, prod.id, action="remove")
            with self.assertRaises(ValueError):
                toolbox.director_beats(ctx, prod.id)
            self.assertEqual(prod.snapshot()["proposals"], [])

            # 3) Batch bible & scene calls in collaborative mode stage 1 grouped proposal each (compact tool response, full diffs persisted for UI)
            bible_res = toolbox.director_bible(ctx, prod.id, "continuity_rules", items=[
                {"subject_id": "c1", "field": "wardrobe", "expected_value": "red_shirt", "rule": "Red shirt"},
                {"subject_id": "c1", "field": "lighting_state", "expected_value": "club_strobe", "rule": "Club strobe"},
            ])
            self.assertTrue(bible_res["staged"])
            self.assertEqual(bible_res["diff_count"], 2)
            self.assertNotIn("after", bible_res["diffs"][0])  # compact in tool response
            persisted = prod.snapshot()["proposals"][0]
            self.assertIn("after", persisted["diffs"][0])  # full diff preserved for UI
            self.assertEqual(len(persisted["ops"]), 2)
            self.assertIn("2 continuity_rules", persisted["summary"])

            scene_res = toolbox.director_scene(ctx, prod.id, scenes=[
                {"title": "Club Verse", "shot_ids": ["s1"]},
                {"title": "Club Chorus", "shot_ids": ["s2"]},
            ])
            self.assertTrue(scene_res["staged"])
            self.assertEqual(scene_res["diff_count"], 6)  # 2 scenes created + 2 shots (scene_id + section)

            # Accepting both grouped proposals applies all entries cleanly
            prod.apply([{"op": "proposal_accept", "proposal": bible_res["proposal"]},
                        {"op": "proposal_accept", "proposal": scene_res["proposal"]}], by="user")
            snap = prod.snapshot()
            self.assertEqual(len(snap["bible"]["continuity_rules"]), 2)
            self.assertEqual(len(snap["scenes"]), 2)

            # 4) Batch director_beats updates multiple shots in 1 call with compact response (no full diffs/validation dump)
            beats_res = toolbox.director_beats(ctx, prod.id, shots=[
                {"shot": "s1",
                 "actions": [{"start_s": 0, "end_s": 4, "subject": "c1", "action": "rap", "repetition": "continuous"}],
                 "camera_track": [{"start_s": 0, "end_s": 10, "framing": "medium", "movement": "static"}]},
                {"shot": "s2",
                 "actions": [{"start_s": 0, "end_s": 4, "subject": "c1", "action": "point", "repetition": "once"}],
                 "camera_track": [{"start_s": 0, "end_s": 8, "framing": "closeup", "movement": "dolly_in"}]},
            ])
            self.assertFalse(beats_res["staged"])
            self.assertEqual(len(beats_res["results"]), 2)
            self.assertNotIn("diffs", beats_res)
            self.assertNotIn("validation", beats_res)

            # 5) Realistic edge case: batch with one valid shot and one locked shot fails atomically (s1 stays untouched)
            prod.apply([{"op": "shot_tracks", "shot": "s2", "actions": [
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "point", "repetition": "once", "locked": True},
            ]}], by="user")
            with self.assertRaises(model.OperationError):
                toolbox.director_beats(ctx, prod.id, shots=[
                    {"shot": "s1", "actions": [{"start_s": 0, "end_s": 3, "subject": "c1", "action": "should_rollback", "repetition": "once"}]},
                    {"shot": "s2", "actions": [{"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "overwrite_locked", "repetition": "once"}]},
                ])
            self.assertEqual(prod.snapshot()["shots"][0]["actions"][0]["action"], "rap")

    def test_stale_proposal_accept_rejects_newer_or_locked_beats_via_http(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            store, prod, ctx, toolbox = self._make_env(tmp)
            prod.apply([
                {"op": "director_autonomy", "autonomy": "supervised"},
                {"op": "shot_tracks", "shot": "s1", "actions": [
                    {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "orig", "repetition": "once"},
                ]},
            ], by="user")
            staged_locked = toolbox.director_beats(ctx, prod.id, "s1", actions=[
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "ai_v1", "repetition": "once"},
            ])
            # User edits and locks a1 after staging -> HTTP Accept must reject (409) and keep user edit + lock
            prod.apply([{"op": "shot_tracks", "shot": "s1", "actions": [
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "user_locked", "repetition": "once", "locked": True},
            ]}], by="user")
            showrunner = SimpleNamespace(
                store=store, catalog=lambda doc: _sample_catalog(),
                director_validation=lambda pid, shot_id=None: director_mode.validate_director_plan(store.get(pid).snapshot(), _sample_catalog(), shot_id=shot_id),
            )
            client = TestClient(api.create_app(showrunner))
            res = client.post(f"/api/productions/{prod.id}/proposals/{staged_locked['proposal']}/accept")
            self.assertEqual(res.status_code, 409)
            a1 = prod.snapshot()["shots"][0]["actions"][0]
            self.assertEqual(a1["action"], "user_locked")
            self.assertTrue(a1["locked"])
            self.assertEqual(prod.snapshot()["proposals"][0]["status"], "pending")

            # Unlock a1, stage a new proposal on s1, edit s1 without locking -> still rejected as stale (409)
            prod.apply([{"op": "shot_tracks", "shot": "s1", "actions": [
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "unlocked_v1", "repetition": "once", "locked": False},
            ]}], by="user")
            staged_stale = toolbox.director_beats(ctx, prod.id, "s1", actions=[
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "ai_v2", "repetition": "once"},
            ])
            prod.apply([{"op": "shot_tracks", "shot": "s1", "actions": [
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "user_newer", "repetition": "once"},
            ]}], by="user")
            res2 = client.post(f"/api/productions/{prod.id}/proposals/{staged_stale['proposal']}/accept")
            self.assertEqual(res2.status_code, 409)
            self.assertEqual(prod.snapshot()["shots"][0]["actions"][0]["action"], "user_newer")

            # Unrelated edit on s2 must NOT block accepting a fresh proposal on s1
            staged_ok = toolbox.director_beats(ctx, prod.id, "s1", actions=[
                {"id": "a1", "start_s": 0, "end_s": 4, "subject": "c1", "action": "ai_v3", "repetition": "once"},
            ])
            prod.apply([{"op": "shot_tracks", "shot": "s2", "actions": [
                {"start_s": 0, "end_s": 3, "subject": "c1", "action": "unrelated_s2", "repetition": "once"},
            ]}], by="user")
            res3 = client.post(f"/api/productions/{prod.id}/proposals/{staged_ok['proposal']}/accept")
            self.assertEqual(res3.status_code, 200)
            self.assertEqual(prod.snapshot()["shots"][0]["actions"][0]["action"], "ai_v3")

    def test_focused_edit_guard_enforced_across_director_write_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            prod.apply([
                {"op": "director_autonomy", "autonomy": "autonomous"},
                {"op": "director", "fields": {"state": "running", "task": "message", "shots": ["s1"]}},
            ], by="user")
            # Editing s2 directly or in a batch including s2 is refused before applying or staging
            with self.assertRaises(ValueError):
                toolbox.director_beats(ctx, prod.id, "s2", actions=[{"start_s": 0, "end_s": 2, "subject": "c1", "action": "nope", "repetition": "once"}])
            with self.assertRaises(ValueError):
                toolbox.director_beats(ctx, prod.id, shots=[
                    {"shot": "s1", "actions": [{"start_s": 0, "end_s": 2, "subject": "c1", "action": "ok", "repetition": "once"}]},
                    {"shot": "s2", "actions": [{"start_s": 0, "end_s": 2, "subject": "c1", "action": "nope", "repetition": "once"}]},
                ])
            with self.assertRaises(ValueError):
                toolbox.director_scene(ctx, prod.id, scene={"title": "Blocked", "shot_ids": ["s1"]})
            with self.assertRaises(ValueError):
                toolbox.director_bible(ctx, prod.id, "environments", item={"name": "Blocked"})
            self.assertEqual(prod.snapshot()["shots"][0]["actions"], [])
            self.assertEqual(prod.snapshot()["shots"][1]["actions"], [])
            # Editing the focused shot s1 itself is allowed
            ok = toolbox.director_beats(ctx, prod.id, "s1", actions=[{"start_s": 0, "end_s": 2, "subject": "c1", "action": "allowed", "repetition": "once"}])
            self.assertFalse(ok["staged"])
            self.assertEqual(prod.snapshot()["shots"][0]["actions"][0]["action"], "allowed")

    def test_director_approval_decision_and_write_share_the_production_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, prod, ctx, toolbox = self._make_env(tmp)
            approval_checked, mode_change_attempted = Event(), Event()
            events = []
            store.subscribe(lambda event: events.append((event["by"], event["ops"])))
            requires_approval = director_mode.requires_approval
            supervised = [{"op": "director_autonomy", "autonomy": "supervised"}]

            def switch_mode():
                if not approval_checked.wait(5):
                    raise AssertionError("The Director did not check its approval mode.")
                if prod.lock.acquire(blocking=False):
                    try:
                        prod.apply(supervised, by="user")
                    finally:
                        prod.lock.release()
                        mode_change_attempted.set()
                else:
                    # The write must wait until the ongoing Director decision is committed.
                    mode_change_attempted.set()
                    prod.apply(supervised, by="user")

            def interleave_mode_change(*args, **kwargs):
                verdict = requires_approval(*args, **kwargs)
                approval_checked.set()
                self.assertTrue(mode_change_attempted.wait(5))
                return verdict

            with ThreadPoolExecutor(max_workers=1) as worker:
                switch = worker.submit(switch_mode)
                with patch.object(director_mode, "requires_approval", side_effect=interleave_mode_change):
                    result = toolbox.director_beats(ctx, prod.id, "s1", actions=[
                        {"start_s": 0, "end_s": 2, "action": "walk"},
                    ])
                switch.result(timeout=5)

            self.assertFalse(result["staged"])
            self.assertEqual(events, [("deepy", ["shot_tracks"]), ("user", ["director_autonomy"])])
            self.assertEqual(prod.snapshot()["director"]["autonomy"], "supervised")
            response = toolbox.director_beats(ctx, prod.id, "s1", actions=[
                {"start_s": 0, "end_s": 2, "action": "turn"},
            ])
            self.assertTrue(response["staged"])

    def test_director_scene_scope_is_enforced_on_start_and_resume(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner.api import create_app

        with tempfile.TemporaryDirectory() as tmp:
            store, prod, ctx, toolbox = self._make_env(tmp)
            prod.apply([
                {"op": "director_autonomy", "autonomy": "autonomous"},
                {"op": "scene_upsert", "scene": {"id": "sc1", "title": "First", "shot_ids": ["s1"]}},
                {"op": "scene_upsert", "scene": {"id": "sc2", "title": "Second", "shot_ids": ["s2"]}},
                {"op": "scene_upsert", "scene": {"id": "sc3", "title": "Empty"}},
            ], by="user")
            job = SimpleNamespace(done=Mock(return_value=False))
            host = SimpleNamespace(
                director_unavailable=lambda: None,
                director_info=lambda: {"available": True, "reason": ""},
                production_workspace=lambda title, folder: str(folder),
                run_director=Mock(return_value=job),
            )
            controller = director.Director(store, host)
            toolbox.showrunner.director = controller
            client = TestClient(create_app(toolbox.showrunner))
            route = f"/api/productions/{prod.id}/director"
            scene_scope = {"level": "scene", "scene_id": "sc1"}
            actions = [{"start_s": 0, "end_s": 2, "action": "turn"}]

            with patch.object(controller, "_follow"):
                response = client.post(route, json={"task": "message", "message": "Revise this scene.", "shots": [],
                                                    "scope": scene_scope})
                self.assertEqual(response.status_code, 200, response.text)
                with self.assertRaisesRegex(ValueError, "cannot change"):
                    toolbox.director_beats(ctx, prod.id, "s2", actions=actions)
                with self.assertRaisesRegex(ValueError, "cannot change"):
                    toolbox.director_beats(ctx, prod.id, "s1", scene_id="sc2")
                with self.assertRaisesRegex(ValueError, "cannot change"):
                    toolbox.director_scene(ctx, prod.id, scene_id="sc1", scene={"shot_ids": ["s2"]})
                self.assertFalse(toolbox.director_beats(ctx, prod.id, "s1", actions=actions)["staged"])
                self.assertFalse(toolbox.director_scene(ctx, prod.id, scene_id="sc1", scene={"title": "Revised"})["staged"])

                prod.apply([{"op": "director", "fields": controller._paused_fields(prod.snapshot())}], by="system")
                job.done.return_value = True
                host.run_director.return_value = SimpleNamespace(done=lambda: False)
                resume = client.post(route, json={"task": "resume"})
                self.assertEqual(resume.status_code, 200, resume.text)
                with self.assertRaisesRegex(ValueError, "cannot change"):
                    toolbox.director_beats(ctx, prod.id, "s2", actions=actions)
                self.assertEqual(prod.snapshot()["director"]["scope"], scene_scope)

            # An empty chosen scene restricts all existing shots, rather than making the scope project-wide.
            prod.apply([{"op": "director", "fields": {"scope": {"level": "scene", "scene_id": "sc3"}}}], by="system")
            with self.assertRaisesRegex(ValueError, "cannot change"):
                toolbox.director_beats(ctx, prod.id, "s1", actions=actions)
            self.assertEqual(prod.snapshot()["shots"][1]["actions"], [])

    def test_scene_remove_and_reassign_respect_locked_shots_and_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            prod.apply([
                {"op": "director_autonomy", "autonomy": "autonomous"},
                {"op": "scene_upsert", "scene": {"id": "sc1", "title": "Stage", "shot_ids": ["s1"]}},
                {"op": "update_shot", "shot": "s1", "fields": {"locked": True}},
            ], by="user")
            # AI cannot remove an unlocked scene that contains a locked shot
            with self.assertRaises(model.OperationError):
                toolbox.director_scene(ctx, prod.id, action="remove", scene_id="sc1")
            snap = prod.snapshot()
            self.assertEqual(len(snap["scenes"]), 1)
            self.assertEqual(snap["shots"][0]["scene_id"], "sc1")

            # AI cannot pull an unlocked shot out of a locked scene via scene_upsert (must fail atomically)
            prod.apply([
                {"op": "scene_upsert", "scene": {"id": "sc2", "title": "Locked Stage", "shot_ids": ["s2"], "locked": True}},
            ], by="user")
            with self.assertRaises(model.OperationError):
                toolbox.director_scene(ctx, prod.id, scene={"id": "sc3", "title": "Steal", "shot_ids": ["s2"]})
            snap2 = prod.snapshot()
            self.assertEqual([s["id"] for s in snap2["scenes"]], ["sc1", "sc2"])
            self.assertEqual(snap2["shots"][1]["scene_id"], "sc2")

    def test_split_shot_rebases_tracks_and_validator_flags_out_of_range_beats(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, ctx, toolbox = self._make_env(tmp)
            prod.apply([
                {"op": "scene_upsert", "scene": {"id": "sc1", "title": "Club", "shot_ids": ["s1"]}},
                {"op": "shot_tracks", "shot": "s1",
                 "actions": [
                     {"id": "a2", "start_s": 4, "end_s": 7, "subject": "c1", "action": "straddle", "repetition": "continuous"},
                     {"id": "a1", "start_s": 7, "end_s": 9, "subject": "c1", "action": "after", "repetition": "once"},
                     {"id": "a3", "start_s": 1, "end_s": 3, "subject": "c1", "action": "before", "repetition": "once"},
                 ],
                 "camera_track": [{"id": "cm1", "start_s": 0, "end_s": 10, "framing": "wide", "movement": "pan"}],
                 "start_state": {"lighting": "spot"},
                 "end_state": {"lighting": "strobe"}},
            ], by="user")
            prod.apply([{"op": "split_shot", "shot": "s1", "at_s": 5.0}], by="user")
            first, second = prod.snapshot()["shots"][0], prod.snapshot()["shots"][1]
            self.assertEqual(first["duration_s"], 5.0)
            self.assertEqual(second["duration_s"], 5.0)
            self.assertEqual(second["scene_id"], "sc1")
            self.assertEqual([(a["action"], a["start_s"], a["end_s"]) for a in first["actions"]], [("straddle", 4.0, 5.0), ("before", 1.0, 3.0)])
            self.assertEqual([(a["action"], a["start_s"], a["end_s"]) for a in second["actions"]], [("straddle", 0.0, 2.0), ("after", 2.0, 4.0)])
            # Ensure no duplicate IDs on second shot even when original list was out of order
            self.assertEqual(len({a["id"] for a in second["actions"]}), 2)
            self.assertEqual((first["camera_track"][0]["start_s"], first["camera_track"][0]["end_s"]), (0.0, 5.0))
            self.assertEqual((second["camera_track"][0]["start_s"], second["camera_track"][0]["end_s"]), (0.0, 5.0))
            self.assertEqual(first["start_state"], {"lighting": "spot"})
            self.assertEqual(first["end_state"], {})
            self.assertEqual(second["end_state"], {"lighting": "strobe"})
            self.assertEqual([w for w in director_mode.validate_shot_tracks(first) if w["kind"] == "track_out_of_range"], [])
            self.assertEqual([w for w in director_mode.validate_shot_tracks(second) if w["kind"] == "track_out_of_range"], [])

            # Existing shot shortened via update_shot triggers track_out_of_range warning in validator
            prod.apply([{"op": "update_shot", "shot": "s1", "fields": {"duration_s": 2.0}}], by="user")
            report = toolbox.director_validate(ctx, prod.id, shot="s1")
            self.assertTrue(any(w["kind"] == "track_out_of_range" and w["shot"] == "s1" for w in report["timing"]))

            # AI cannot split a shot across a locked beat extending past split point
            prod.apply([{"op": "shot_tracks", "shot": second["id"], "actions": [
                {"id": "a1", "start_s": 2.0, "end_s": 4.0, "subject": "c1", "action": "locked_tail", "repetition": "once", "locked": True},
            ]}], by="user")
            with self.assertRaises(model.OperationError):
                prod.apply([{"op": "split_shot", "shot": second["id"], "at_s": 2.5}], by="deepy")


def _sample_phase3_catalog():
    return [
        *_sample_catalog(),
        {"task": "gen_image", "name": "Flux Draft", "category": "Images", "default": True, "refs": False, "audio": False, "soundtrack": False, "frames": ""},
        {"task": "edit_image", "name": "H3-Image", "category": "Image Edits", "default": True, "refs": True, "sized_by_ref": True, "reference_image_limit": 2, "audio": False, "soundtrack": False, "frames": ""},
    ]


def _make_tiny_png() -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), (220, 60, 120)).save(buf, format="PNG")
    return buf.getvalue()


_TINY_PNG = _make_tiny_png()


class DirectorModePhase3Tests(unittest.TestCase):
    def _make_service_env(self, tmp, submit_fn=None):
        from contextlib import nullcontext
        from plugins.showrunner.service import Showrunner

        store = ProductionStore(Path(tmp) / "productions")
        prod = store.create("Neon Alley Previs", kind="short_film", text="Maya meets Kai in a neon alley")
        prod.apply([
            {"op": "brief", "fields": {"aspect": "16:9", "resolution": "720p", "draft_resolution": "480p", "style": "neon noir"}},
            {"op": "add_cast", "member": {"name": "Maya", "role": "lead", "description": "Red trench coat"}},
            {"op": "add_shots", "shots": [
                {"title": "Alley Arrival", "duration_s": 5.0, "intent": "Maya walks into the rainy alley", "cast": ["c1"],
                 "generation": {"template": "gen_video/Text2Vid Fast", "settings": {"prompt": "Original s1 prompt."}}},
                {"title": "Key Exchange", "duration_s": 6.0, "intent": "Maya grabs the glowing key", "cast": ["c1"],
                 "generation": {"template": "gen_video_with_refs/H3 Ref2VA", "settings": {"prompt": "Original s2 prompt."}}},
                {"title": "Slow Pan Out", "duration_s": 4.0, "intent": "Camera pans over empty rooftops", "camera": "slow pan right",
                 "generation": {"template": "gen_video/Text2Vid Fast", "settings": {"prompt": "Original s3 prompt."}}},
            ]},
        ], by="user")
        submitted = []

        def _default_submit(settings, workspace, on_progress=None):
            submitted.append(settings)
            out = Path(tmp) / f"gen_{len(submitted)}.png"
            out.write_bytes(_TINY_PNG)
            return SimpleNamespace(
                cancel=lambda: None,
                result=lambda: SimpleNamespace(success=True, generated_files=[str(out)], errors=[]),
            )

        host = SimpleNamespace(
            template_catalog=lambda extra=(): _sample_phase3_catalog(),
            gpu_turn=lambda cancelled=None: nullcontext(),
            production_workspace=lambda title, folder: str(folder),
            submit_generation=submit_fn or _default_submit,
            director_unavailable=lambda: None,
            director_info=lambda: {"available": True, "reason": ""},
            settings=lambda: {"any_shot_length": False},
        )
        showrunner = Showrunner(store, host)
        toolbox = ShowrunnerToolbox(showrunner)
        return store, prod, showrunner, toolbox, submitted

    def test_legacy_schema_1_normalization_adds_previs(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ProductionStore(Path(tmp) / "productions")
            prod = store.create("Legacy Pre-Phase3", kind="free")
            prod.apply([{"op": "add_shots", "shots": [{"title": "Old Shot", "duration_s": 4.0}]}], by="user")
            doc_path = prod.folder / "production.json"
            raw = json.loads(doc_path.read_text(encoding="utf-8"))
            raw["shots"][0].pop("previs", None)
            doc_path.write_text(json.dumps(raw), encoding="utf-8")

            reloaded = ProductionStore(Path(tmp) / "productions").get(prod.id).snapshot()
            self.assertEqual(reloaded["schema"], 1)
            self.assertEqual(
                reloaded["shots"][0]["previs"],
                {"storyboard": None, "start_keyframe": None, "end_keyframe": None, "notes": ""},
            )

    def test_reference_strategy_advisor_covers_all_seven_situations(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, toolbox, _ = self._make_service_env(tmp)
            prod.apply([
                {"op": "bible_upsert", "domain": "environments", "item": {"id": "e1", "name": "Rainy Alley", "lighting": "neon"}},
                {"op": "bible_upsert", "domain": "props", "item": {"id": "p1", "name": "Glowing Key", "owner_cast_id": "c1"}},
                {"op": "scene_upsert", "scene": {"id": "sc1", "title": "Alley", "environment_id": "e1", "shot_ids": ["s1", "s2"]}},
                {"op": "shot_tracks", "shot": "s1",
                 "actions": [{"start_s": 0, "end_s": 5, "subject": "c1", "action": "walk", "target_pose": "standing_tall", "repetition": "once"}],
                 "start_state": {"environment_id": "e1", "characters": {"c1": {"posture": "crouched"}}},
                 "end_state": {"environment_id": "e1", "characters": {"c1": {"posture": "standing"}}}},
                {"op": "shot_tracks", "shot": "s2",
                 "continuity_mode": "continuous",
                 "actions": [
                     {"start_s": 0, "end_s": 3, "subject": "c1", "action": "grab_key", "repetition": "once"},
                     {"start_s": 3, "end_s": 6, "subject": "c1", "action": "spin_around", "repetition": "once"},
                 ],
                 "start_state": {"environment_id": "e1", "characters": {"c1": {"props_held": ["p1"]}}}},
                {"op": "shot_tracks", "shot": "s3",
                 "continuity_mode": "cut",
                 "camera_track": [{"start_s": 0, "end_s": 4, "framing": "wide", "movement": "pan_right"}]},
            ], by="user")

            client = TestClient(api.create_app(showrunner))
            resp = client.get(f"/api/productions/{prod.id}/director/references")
            self.assertEqual(resp.status_code, 200, resp.text)
            by_shot = {item["shot"]: item for item in resp.json()["shots"]}

            s1_sits = {s["situation"] for s in by_shot["s1"]["strategies"]}
            self.assertIn("new_character", s1_sits)
            self.assertIn("new_environment", s1_sits)
            self.assertIn("significant_pose_change", s1_sits)
            self.assertIn("backend_end_frame_limit", s1_sits)  # Text2Vid Fast lacks 'E'
            self.assertTrue(any(m["kind"] == "cast" and m["id"] == "c1" for m in by_shot["s1"]["missing_assets"]))
            self.assertTrue(any(m["kind"] == "environment" and m["id"] == "e1" for m in by_shot["s1"]["missing_assets"]))

            s2_sits = {s["situation"] for s in by_shot["s2"]["strategies"]}
            self.assertIn("continuous_motion", s2_sits)
            self.assertIn("precise_physical_interaction", s2_sits)
            self.assertIn("complex_choreography", s2_sits)
            self.assertTrue(any(m["kind"] == "prop" and m["id"] == "p1" for m in by_shot["s2"]["missing_assets"]))
            self.assertEqual(by_shot["s2"]["recommended_slots"], ["storyboard", "start_keyframe", "end_keyframe"])

            s3_sits = {s["situation"] for s in by_shot["s3"]["strategies"]}
            self.assertIn("simple_camera_movement", s3_sits)
            self.assertEqual(by_shot["s3"]["recommended_slots"], ["storyboard"])

            # Scoped context also carries references & previs cleanly
            ctx = SimpleNamespace(outputs_dir=str(prod.folder / "media"), virtualize=lambda p: p, resolve=Path)
            scoped = toolbox.director_context(ctx, prod.id, scope="shot", shot="s2")
            self.assertIn("previs", scoped["shot"])
            self.assertEqual(scoped["references"]["shot"], "s2")

    def test_previs_upload_promote_and_strict_render_separation_via_http(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, _, _ = self._make_service_env(tmp)
            client = TestClient(api.create_app(showrunner))

            # Reject non-image uploads (no .svg/.txt/.mp4)
            bad = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "storyboard"},
                files={"file": ("evil.svg", b"<svg/>", "image/svg+xml")},
            )
            self.assertEqual(bad.status_code, 400)
            self.assertFalse(list((prod.folder / "media" / "previs").glob("*")) if (prod.folder / "media" / "previs").exists() else False)

            # Valid PNG upload into storyboard stays strictly separate from takes & generation.settings
            up_sb = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "storyboard", "prompt": "Rough alley frame"},
                files={"file": ("board.png", _TINY_PNG, "image/png")},
            )
            self.assertEqual(up_sb.status_code, 200, up_sb.text)
            sb_path = up_sb.json()["path"]
            self.assertTrue(sb_path.startswith("media/previs/"))
            s1 = prod.snapshot()["shots"][0]
            self.assertEqual(s1["takes"], [])
            self.assertNotIn("image_start", s1["generation"]["settings"])
            self.assertNotIn("image_end", s1["generation"]["settings"])
            self.assertEqual(s1["previs"]["storyboard"]["path"], sb_path)

            # Uploaded previs file is servable via existing /file route
            served = client.get(f"/api/productions/{prod.id}/file", params={"path": sb_path})
            self.assertEqual(served.status_code, 200)
            self.assertEqual(served.content, _TINY_PNG)

            # Non-image bytes and corrupted PNG CRC disguised with a .png filename must return 400 and preserve the existing slot
            for name, payload in (
                ("not_really.png", b"plain text pretending to be png"),
                ("bad_crc.png", _TINY_PNG[:-14] + b"\x00\x00\x00\x00" + _TINY_PNG[-10:]),
            ):
                fake_png = client.post(
                    f"/api/productions/{prod.id}/shots/s1/previs/upload",
                    data={"slot": "storyboard"},
                    files={"file": (name, payload, "image/png")},
                )
                self.assertEqual(fake_png.status_code, 400, name)
            self.assertEqual(prod.snapshot()["shots"][0]["previs"]["storyboard"]["path"], sb_path)

            # Promoting rough storyboard is explicitly refused (409)
            bad_promo = client.post(f"/api/productions/{prod.id}/shots/s1/previs/promote", json={"slot": "storyboard"})
            self.assertEqual(bad_promo.status_code, 409)

            # Upload start & end keyframes on s1 (frames="S") and s2 (frames="SVE")
            up_start = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "start_keyframe"},
                files={"file": ("start.png", _TINY_PNG, "image/png")},
            )
            up_end_s1 = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "end_keyframe"},
                files={"file": ("end1.png", _TINY_PNG, "image/png")},
            )
            up_start_s2 = client.post(
                f"/api/productions/{prod.id}/shots/s2/previs/upload",
                data={"slot": "start_keyframe"},
                files={"file": ("start2.png", _TINY_PNG, "image/png")},
            )
            up_end_s2 = client.post(
                f"/api/productions/{prod.id}/shots/s2/previs/upload",
                data={"slot": "end_keyframe"},
                files={"file": ("end2.png", _TINY_PNG, "image/png")},
            )
            self.assertEqual(up_start.status_code, 200)
            self.assertEqual(up_end_s1.status_code, 200)
            self.assertEqual(up_start_s2.status_code, 200)
            self.assertEqual(up_end_s2.status_code, 200)

            # AI cannot invoke promote_previs_keyframe directly
            with self.assertRaises(model.OperationError):
                prod.apply([{"op": "promote_previs_keyframe", "shot": "s1", "slot": "start_keyframe"}], by="deepy")

            # Path traversal and dot-paths in shot_previs are rejected as OperationError (never IndexError)
            for bad_path in ("../escape.png", ".", "./", "/abs/path.png"):
                with self.assertRaises(model.OperationError):
                    prod.apply([{"op": "shot_previs", "shot": "s1", "slot": "storyboard", "path": bad_path}], by="user")

            # .gif is rejected cleanly with 400 (matching media.IMAGE_EXTENSIONS)
            bad_gif = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "storyboard"},
                files={"file": ("anim.gif", b"GIF89a", "image/gif")},
            )
            self.assertEqual(bad_gif.status_code, 400)

            # Locked previs slot cannot be overwritten via HTTP upload or generate
            prod.apply([{"op": "shot_previs", "shot": "s1", "slot": "storyboard", "locked": True}], by="user")
            locked_up = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "storyboard"},
                files={"file": ("override.png", _TINY_PNG, "image/png")},
            )
            self.assertEqual(locked_up.status_code, 409)
            locked_gen = client.post(f"/api/productions/{prod.id}/shots/s1/previs/generate", json={"slot": "storyboard"})
            self.assertEqual(locked_gen.status_code, 409)
            self.assertEqual(prod.snapshot()["shots"][0]["previs"]["storyboard"]["path"], sb_path)
            prod.apply([{"op": "shot_previs", "shot": "s1", "slot": "storyboard", "locked": False}], by="user")

            # s1 uses Text2Vid Fast (frames="S"): start_keyframe succeeds, end_keyframe is refused (409) with compatible alternative
            promo_s1_start = client.post(f"/api/productions/{prod.id}/shots/s1/previs/promote", json={"slot": "start_keyframe"})
            self.assertEqual(promo_s1_start.status_code, 200, promo_s1_start.text)
            promo_s1_end = client.post(f"/api/productions/{prod.id}/shots/s1/previs/promote", json={"slot": "end_keyframe"})
            self.assertEqual(promo_s1_end.status_code, 409)
            self.assertIn("H3 Ref2VA", promo_s1_end.json()["detail"])
            self.assertNotIn("image_end", prod.snapshot()["shots"][0]["generation"]["settings"])

            # Generic /ops route enforces the exact same promotion validation on start-only shots
            ops_s1_end = client.post(
                f"/api/productions/{prod.id}/ops",
                json={"ops": [{"op": "promote_previs_keyframe", "shot": "s1", "slot": "end_keyframe"}]},
            )
            self.assertEqual(ops_s1_end.status_code, 409)
            self.assertIn("H3 Ref2VA", ops_s1_end.json()["detail"])
            self.assertNotIn("image_end", prod.snapshot()["shots"][0]["generation"]["settings"])

            # Saved generation.settings.template override (frames="S") on a Ref2VA shot takes precedence over generation.template (matching render prep)
            prod.apply([{"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"template": "gen_video/Text2Vid Fast"}}}}], by="user")
            override_promote = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "end_keyframe"})
            self.assertEqual(override_promote.status_code, 409)
            self.assertIn("Text2Vid Fast", override_promote.json()["detail"])
            self.assertNotIn("image_end", prod.snapshot()["shots"][1]["generation"]["settings"])
            override_ops = client.post(
                f"/api/productions/{prod.id}/ops",
                json={"ops": [{"op": "promote_previs_keyframe", "shot": "s2", "slot": "end_keyframe"}]},
            )
            self.assertEqual(override_ops.status_code, 409)
            self.assertNotIn("image_end", prod.snapshot()["shots"][1]["generation"]["settings"])
            # Batch /ops with base_revision switching override back to H3 Ref2VA and then promoting succeeds atomically
            cur_rev = prod.snapshot()["revision"]
            batch_ok = client.post(
                f"/api/productions/{prod.id}/ops",
                json={
                    "base_revision": cur_rev,
                    "ops": [
                        {"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"template": "gen_video_with_refs/H3 Ref2VA"}}}},
                        {"op": "promote_previs_keyframe", "shot": "s2", "slot": "end_keyframe"},
                    ],
                },
            )
            self.assertEqual(batch_ok.status_code, 200, batch_ok.text)
            self.assertEqual(prod.snapshot()["shots"][1]["generation"]["settings"]["image_end"], up_end_s2.json()["path"])
            # Reset image_end for the conflicting-anchor test below
            prod.apply([{"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"image_end": None}}}}], by="user")

            # Conflicting anchor (continues=True on s2) is preserved until user explicitly passes replace=True
            prod.apply([{"op": "update_shot", "shot": "s2", "fields": {"continues": True}}], by="user")
            promo_s2_conflict = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "start_keyframe"})
            self.assertEqual(promo_s2_conflict.status_code, 409)
            self.assertTrue(prod.snapshot()["shots"][1]["continues"])
            self.assertNotIn("image_start", prod.snapshot()["shots"][1]["generation"]["settings"])

            # Explicit replace=True on s2 (H3 Ref2VA, frames="SVE") succeeds for both start_keyframe and end_keyframe
            promo_s2_start = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "start_keyframe", "replace": True})
            promo_s2_end = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "end_keyframe"})
            self.assertEqual(promo_s2_start.status_code, 200, promo_s2_start.text)
            self.assertEqual(promo_s2_end.status_code, 200, promo_s2_end.text)
            s2_after = prod.snapshot()["shots"][1]
            self.assertFalse(s2_after["continues"])
            self.assertEqual(s2_after["generation"]["settings"]["image_start"], up_start_s2.json()["path"])
            self.assertEqual(s2_after["generation"]["settings"]["image_end"], up_end_s2.json()["path"])
            self.assertEqual(s2_after["takes"], [])

    def test_generate_previs_http_route_does_not_overwrite_concurrent_upload(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            client_holder = {}
            uploaded_path = {}

            def racing_submit(settings, workspace, on_progress=None):
                # While Generate is running on GPU, a real HTTP Upload completes on the same shot/slot
                up = client_holder["client"].post(
                    f"/api/productions/{client_holder['pid']}/shots/s1/previs/upload",
                    data={"slot": "storyboard", "prompt": "User upload mid-render"},
                    files={"file": ("newer_user.png", _TINY_PNG, "image/png")},
                )
                self.assertEqual(up.status_code, 200, up.text)
                uploaded_path["path"] = up.json()["path"]
                out = Path(tmp) / "late_gpu.png"
                out.write_bytes(_TINY_PNG)
                return SimpleNamespace(
                    cancel=lambda: None,
                    result=lambda: SimpleNamespace(success=True, generated_files=[str(out)], errors=[]),
                )

            _, prod, showrunner, _, _ = self._make_service_env(tmp, submit_fn=racing_submit)
            client = TestClient(api.create_app(showrunner))
            client_holder["client"] = client
            client_holder["pid"] = prod.id

            gen_res = client.post(f"/api/productions/{prod.id}/shots/s1/previs/generate", json={"slot": "storyboard", "prompt": "Stale GPU frame"})
            self.assertEqual(gen_res.status_code, 409)
            self.assertIn("changed while generating", gen_res.json()["detail"])
            # Newer upload survived and no extra orphan file was left in media/previs
            s1_sb = prod.snapshot()["shots"][0]["previs"]["storyboard"]
            self.assertEqual(s1_sb["path"], uploaded_path["path"])
            self.assertEqual(s1_sb["prompt"], "User upload mid-render")
            previs_files = list((prod.folder / "media" / "previs").glob("*"))
            self.assertEqual(len(previs_files), 1)

    def test_ops_batch_promotion_validates_finalized_song_timing_and_later_template_changes(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, _, _ = self._make_service_env(tmp)
            # Catalog with a 4.0 s end-frame window (96 frames @ 24 fps) on H3 Ref2VA
            tight_catalog = [
                {
                    "task": "gen_video", "name": "Text2Vid Fast", "default": True, "refs": False, "audio": False, "soundtrack": False,
                    "frames": "S", "window_max": 120, "take_frames": [49, 120, 24], "overlap": 24, "shortest_s": 2.0, "longest_s": 5.0,
                },
                {
                    "task": "gen_video_with_refs", "name": "H3 Ref2VA", "default": True, "refs": True, "audio": True, "soundtrack": False,
                    "frames": "SVE", "window_max": 96, "take_frames": [49, 96, 24], "overlap": 24, "shortest_s": 2.0, "longest_s": 4.0,
                },
            ]
            showrunner.host.template_catalog = lambda extra=(): tight_catalog

            # Song-timed edit: s1 planned 3 s with a 5 s take & trim [0, 5]; s2 song cue starts at 5 s
            song_file = prod.folder / "media" / "uploads" / "song.wav"
            song_file.parent.mkdir(parents=True, exist_ok=True)
            song_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            prod.apply([
                {"op": "brief", "fields": {"kind": "music_video", "song": "media/uploads/song.wav"}},
                {"op": "edit", "fields": {"audio_mode": "song"}},
                {"op": "update_shot", "shot": "s1", "fields": {
                    "duration_s": 3.0,
                    "generation": {"template": "gen_video_with_refs/H3 Ref2VA"},
                }},
                {"op": "add_take", "shot": "s1", "take": {"path": "media/uploads/s1.mp4", "kind": "video", "duration_s": 5.0}},
                {"op": "update_shot", "shot": "s1", "fields": {"trim": [0.0, 5.0]}},
                {"op": "update_shot", "shot": "s2", "fields": {"duration_s": 4.0, "audio_slice": [5.0, 9.0]}},
            ], by="user")

            client = TestClient(api.create_app(showrunner))
            up_end = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "end_keyframe"},
                files={"file": ("end.png", _TINY_PNG, "image/png")},
            )
            self.assertEqual(up_end.status_code, 200, up_end.text)

            # Exact Codex reproduction: one batch changes s2 cue to 3 s, promotes s1 end_keyframe, and explicitly keeps s1 duration at 3 s.
            # Native single-pass apply_ops preserves s1's 5 s trim (> 4 s window), so finalized validation MUST reject with 409 and keep s1/s2 untouched.
            before = prod.snapshot()
            batch_bad = client.post(
                f"/api/productions/{prod.id}/ops",
                json={"ops": [
                    {"op": "update_shot", "shot": "s2", "fields": {"duration_s": 6.1, "audio_slice": [3.0, 9.1]}},
                    {"op": "promote_previs_keyframe", "shot": "s1", "slot": "end_keyframe"},
                    {"op": "update_shot", "shot": "s1", "fields": {"duration_s": 3.0}},
                ]},
            )
            self.assertEqual(batch_bad.status_code, 409, batch_bad.text)
            self.assertIn("4.0 s window", batch_bad.json()["detail"])
            after = prod.snapshot()
            self.assertEqual(after["revision"], before["revision"])
            self.assertNotIn("image_end", after["shots"][0]["generation"]["settings"])
            self.assertEqual(after["shots"][1]["audio_slice"], [5.0, 9.0])

            # Promoting first and downgrading to a start-only template later in the SAME batch must also be rejected (409)
            prod.apply([{"op": "update_shot", "shot": "s1", "fields": {"trim": [0.0, 3.0]}}], by="user")
            downgrade_batch = client.post(
                f"/api/productions/{prod.id}/ops",
                json={"ops": [
                    {"op": "promote_previs_keyframe", "shot": "s1", "slot": "end_keyframe"},
                    {"op": "update_shot", "shot": "s1", "fields": {"generation": {"template": "gen_video/Text2Vid Fast"}}},
                ]},
            )
            self.assertEqual(downgrade_batch.status_code, 409, downgrade_batch.text)
            self.assertNotIn("image_end", prod.snapshot()["shots"][0]["generation"]["settings"])

    def test_ops_batch_promotion_preserves_ordered_end_frames(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, toolbox, _ = self._make_service_env(tmp)
            showrunner.host.template_catalog = lambda extra=(): [
                {**entry, "label": entry["name"], "longest_frames": entry.get("window_max")}
                for entry in _sample_phase3_catalog()
            ]
            client = TestClient(api.create_app(showrunner), raise_server_exceptions=False)
            root = f"/api/productions/{prod.id}"
            upload = client.post(
                f"{root}/shots/s2/previs/upload",
                data={"slot": "end_keyframe"},
                files={"file": ("end.png", _TINY_PNG, "image/png")},
            )
            self.assertEqual(upload.status_code, 200, upload.text)
            promoted = upload.json()["path"]
            other = "media/second.png"
            (prod.folder / other).write_bytes(_TINY_PNG)
            promote = {"op": "promote_previs_keyframe", "shot": "s2", "slot": "end_keyframe"}

            def set_ends(shot, paths):
                return {"op": "update_shot", "shot": shot, "fields": {"generation": {"settings": {"image_end": paths}}}}

            frames = [other, promoted]
            before = prod.snapshot()
            result = client.post(f"{root}/ops", json={"ops": [promote, set_ends("s2", frames)]})
            self.assertEqual(result.status_code, 200, result.text)
            saved = prod.snapshot()
            shot = saved["shots"][1]
            self.assertEqual(saved["revision"], before["revision"] + 1)
            self.assertEqual(shot["generation"]["settings"]["image_end"], frames)
            ctx = SimpleNamespace(virtualize=str, resolve=Path)
            settings = toolbox._generation(ctx, prod, shot)
            self.assertEqual(settings["image_end"], [str(prod.folder / path) for path in frames])

            for edit in (set_ends("s2", [promoted, {"path": other}]), set_ends("s1", frames)):
                with self.subTest(edit=edit):
                    result = client.post(f"{root}/ops", json={"ops": [promote, edit]})
                    self.assertEqual(result.status_code, 409, result.text)
                    self.assertEqual(prod.snapshot(), saved)

            # A later edit that replaces the promotion's path is an ordinary frame edit.
            result = client.post(
                f"{root}/ops", json={"ops": [promote, set_ends("s2", [other])]},
            )
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(prod.snapshot()["shots"][1]["generation"]["settings"]["image_end"], [other])

    def test_generate_previs_service_endpoint_via_http(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, toolbox, submitted = self._make_service_env(tmp)
            # Give cast c1 a real master image so _previs_image_settings picks image_edits + image_refs
            master = prod.folder / "media" / "uploads" / "maya.png"
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(_TINY_PNG)
            prod.apply([{"op": "update_cast", "cast": "c1", "fields": {"master": "media/uploads/maya.png"}}], by="user")

            client = TestClient(api.create_app(showrunner))
            res = client.post(f"/api/productions/{prod.id}/shots/s1/previs/generate", json={"slot": "storyboard"})
            self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(len(submitted), 1)
            self.assertEqual(submitted[0]["template"], "edit_image/H3-Image")
            self.assertEqual(submitted[0]["resolution"], "832x480")  # rough storyboard uses draft_resolution
            self.assertEqual(submitted[0]["video_prompt_type"], "I")  # sized_by_ref edit_image preserves target resolution
            self.assertEqual(len(submitted[0]["image_refs"]), 1)
            self.assertIn("Maya", submitted[0]["prompt"])
            s1 = prod.snapshot()["shots"][0]
            self.assertEqual(s1["previs"]["storyboard"]["tier"], "rough")
            self.assertEqual(s1["takes"], [])
            self.assertNotIn("image_start", s1["generation"]["settings"])

            # Keyframe without cast falls back to gen_image at target resolution
            res3 = client.post(f"/api/productions/{prod.id}/shots/s3/previs/generate", json={"slot": "start_keyframe"})
            self.assertEqual(res3.status_code, 200, res3.text)
            self.assertEqual(submitted[1]["template"], "gen_image/Flux Draft")
            self.assertEqual(submitted[1]["resolution"], "1280x720")  # refined keyframe uses final resolution
            self.assertNotIn("image_refs", submitted[1])

    def test_previs_from_shot_and_keyframe_reference_chaining_via_http(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, toolbox, submitted = self._make_service_env(tmp)
            client = TestClient(api.create_app(showrunner))

            # 1) First shot has no previous shot -> 409
            no_prev = client.post(f"/api/productions/{prod.id}/shots/s1/previs/from-shot", json={"slot": "start_keyframe"})
            self.assertEqual(no_prev.status_code, 409)

            # 2) s2 before s1 has any take or end_keyframe -> 409
            no_src = client.post(f"/api/productions/{prod.id}/shots/s2/previs/from-shot", json={"slot": "start_keyframe"})
            self.assertEqual(no_src.status_code, 409)

            # 3) Fallback to s1's previs.end_keyframe when s1 has no rendered take yet
            up_s1_end = client.post(
                f"/api/productions/{prod.id}/shots/s1/previs/upload",
                data={"slot": "end_keyframe"},
                files={"file": ("s1_end.png", _TINY_PNG, "image/png")},
            )
            self.assertEqual(up_s1_end.status_code, 200)
            grab_kf = client.post(f"/api/productions/{prod.id}/shots/s2/previs/from-shot", json={"slot": "start_keyframe"})
            self.assertEqual(grab_kf.status_code, 200, grab_kf.text)
            self.assertEqual(grab_kf.json()["source_shot"], "s1")
            self.assertTrue(grab_kf.json()["path"].startswith("media/previs/"))
            s2_start_path = grab_kf.json()["path"]

            # 4) When s1 has an image take, from-shot prefers s1's take (exact pixel match, zero GPU)
            take_file = prod.folder / "media" / "uploads" / "s1_take.png"
            take_file.parent.mkdir(parents=True, exist_ok=True)
            take_file.write_bytes(_TINY_PNG)
            prod.apply([{"op": "add_take", "shot": "s1", "take": {"path": "media/uploads/s1_take.png", "kind": "image"}}], by="user")
            grab_take = client.post(f"/api/productions/{prod.id}/shots/s2/previs/from-shot", json={"slot": "start_keyframe"})
            self.assertEqual(grab_take.status_code, 200, grab_take.text)
            self.assertEqual(len(submitted), 0)  # purely CPU, zero GPU calls
            s2_start_path = grab_take.json()["path"]

            # 5) Locked start_keyframe refuses from-shot with 409
            prod.apply([{"op": "shot_previs", "shot": "s2", "slot": "start_keyframe", "locked": True}], by="user")
            locked_grab = client.post(f"/api/productions/{prod.id}/shots/s2/previs/from-shot", json={"slot": "start_keyframe"})
            self.assertEqual(locked_grab.status_code, 409)
            prod.apply([{"op": "shot_previs", "shot": "s2", "slot": "start_keyframe", "locked": False}], by="user")

            # 6) Generating End Keyframe on s2 edits directly from Start Keyframe at FULL final resolution
            #    (no plain-background cast cutouts fighting the real opening frame, numbered Image 1 binding + grounding cues)
            master = prod.folder / "media" / "uploads" / "maya_cutout.png"
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(_TINY_PNG)
            prod.apply([{"op": "update_cast", "cast": "c1", "fields": {"master": "media/uploads/maya_cutout.png"}}], by="user")

            gen_end = client.post(f"/api/productions/{prod.id}/shots/s2/previs/generate", json={"slot": "end_keyframe", "tier": "refined"})
            self.assertEqual(gen_end.status_code, 200, gen_end.text)
            self.assertEqual(submitted[0]["template"], "edit_image/H3-Image")
            self.assertEqual(submitted[0]["resolution"], "1280x720")  # full final resolution, not draft
            self.assertNotIn("video_prompt_type", submitted[0])  # keeps template's native KI in-place edit mode to lock Start Keyframe framing
            self.assertEqual(submitted[0]["image_refs"], [str(prod.resolve(s2_start_path))])  # no studio cutout fighting Start Keyframe
            self.assertIn("Image 1", submitted[0]["prompt"])
            self.assertIn("no pasted cutouts", submitted[0]["prompt"].lower())
            s2_end_path = gen_end.json()["path"]

            # 7) Generating Rough Storyboard on s2 when Start + End Keyframes exist edits in place from
            #    Start Keyframe ALONE (native KI mode, single scene ref — never passing both keyframes under "I"
            #    which causes multi-ref models to clone every person from both frames)
            gen_sb = client.post(f"/api/productions/{prod.id}/shots/s2/previs/generate", json={"slot": "storyboard"})
            self.assertEqual(gen_sb.status_code, 200, gen_sb.text)
            self.assertEqual(submitted[1]["template"], "edit_image/H3-Image")
            self.assertNotIn("video_prompt_type", submitted[1])  # keeps native KI in-place edit mode
            self.assertEqual(submitted[1]["image_refs"], [str(prod.resolve(s2_start_path))])
            self.assertIn("Image 1", submitted[1]["prompt"])
            self.assertNotIn("Image 2", submitted[1]["prompt"])
            self.assertIn("without duplicating people", submitted[1]["prompt"].lower())

            # 8) Generating Rough Storyboard on s1 with NO start_keyframe falls back to its end_keyframe in native KI mode
            gen_sb_end_only = client.post(f"/api/productions/{prod.id}/shots/s1/previs/generate", json={"slot": "storyboard"})
            self.assertEqual(gen_sb_end_only.status_code, 200, gen_sb_end_only.text)
            s1_end_path = prod.snapshot()["shots"][0]["previs"]["end_keyframe"]["path"]
            self.assertNotIn("video_prompt_type", submitted[2])
            self.assertEqual(submitted[2]["image_refs"], [str(prod.resolve(s1_end_path))])

            # 9) Generating Rough Storyboard when NO keyframes exist still uses cast cutout + "I" draft composition
            prod.apply([{"op": "shot_previs", "shot": "s1", "slot": "end_keyframe", "clear": True}], by="user")
            gen_sb_fresh = client.post(f"/api/productions/{prod.id}/shots/s1/previs/generate", json={"slot": "storyboard"})
            self.assertEqual(gen_sb_fresh.status_code, 200, gen_sb_fresh.text)
            self.assertEqual(submitted[3]["video_prompt_type"], "I")
            self.assertEqual(submitted[3]["resolution"], "832x480")
            self.assertEqual(submitted[3]["image_refs"], [str(prod.resolve("media/uploads/maya_cutout.png"))])

            # 10) Promoting Start + End Keyframes onto an H3 Ref2VA shot drops stale image_refs, skips studio
            #     cast cutouts in render preparation, and clears "I" from video_prompt_type so WanGP conditions
            #     purely on image_start + image_end without cutting to a studio cutout mid-shot.
            prod.apply([{"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"image_refs": ["media/uploads/maya_cutout.png"]}}}}], by="user")
            showrunner.host.template_catalog = lambda extra=(): [
                {**entry, "label": entry["name"], "longest_frames": entry.get("window_max"), "reference_video_mode": "I" if entry.get("refs") else ""}
                for entry in _sample_phase3_catalog()
            ]
            pr_start = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "start_keyframe"})
            self.assertEqual(pr_start.status_code, 200, pr_start.text)
            pr_end = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "end_keyframe"})
            self.assertEqual(pr_end.status_code, 200, pr_end.text)
            s2_after = prod.snapshot()["shots"][1]
            self.assertNotIn("image_refs", s2_after["generation"]["settings"])
            ctx = SimpleNamespace(virtualize=str, resolve=Path)
            prepared = toolbox._generation(ctx, prod, s2_after)
            self.assertEqual(prepared["image_prompt_type"], "SE")
            self.assertEqual(prepared["image_start"], str(prod.resolve(s2_start_path)))
            self.assertEqual(prepared["image_end"], str(prod.resolve(s2_end_path)))
            self.assertNotIn("image_refs", prepared)
            self.assertEqual(prepared["video_prompt_type"], "")

            # Models that strictly require image_refs still keep cast refs and shift <Picture N> past Start+End (+2)
            showrunner.host.template_catalog = lambda extra=(): [
                {**entry, "label": entry["name"], "longest_frames": entry.get("window_max"),
                 "reference_video_mode": "I" if entry.get("refs") else "",
                 "requires_image_refs": bool(entry.get("refs"))}
                for entry in _sample_phase3_catalog()
            ]
            prepared_req = toolbox._generation(ctx, prod, s2_after)
            self.assertEqual(prepared_req["image_refs"], [str(prod.resolve("media/uploads/maya_cutout.png"))])
            self.assertNotEqual(prepared_req.get("video_prompt_type"), "")

    def test_director_storyboard_pre_gpu_guards_staging_and_stale_accept(self):
        from fastapi.testclient import TestClient
        from plugins.showrunner import api

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, toolbox, _ = self._make_service_env(tmp)
            prod.apply([
                {"op": "director_autonomy", "autonomy": "autonomous"},
                {"op": "scene_upsert", "scene": {"id": "sc1", "title": "Alley", "shot_ids": ["s1"]}},
                {"op": "scene_upsert", "scene": {"id": "sc2", "title": "Rooftop", "shot_ids": ["s2"], "locked": True}},
            ], by="user")

            gen_calls = []

            def fake_call(tool, arguments):
                gen_calls.append((tool, arguments))
                out = Path(tmp) / f"ai_sb_{len(gen_calls)}.png"
                out.write_bytes(_TINY_PNG)
                # Real MCP wangp_generate returns result.gallery_items with @outputs aliases (no top-level outputs key)
                return {"status": "done", "result": {"success": True, "gallery_items": [{"id": f"visual:abc00{len(gen_calls)}", "path": f"@tmp/{out.name}"}]}}

            ctx = SimpleNamespace(
                outputs_dir=str(prod.folder / "media"),
                virtualize=lambda p: f"@prod/{Path(p).name}",
                resolve=lambda p: (Path(tmp) / p.removeprefix("@tmp/")) if str(p).startswith("@tmp/") else Path(p),
                progress=Mock(),
                call=Mock(side_effect=fake_call),
            )

            # 1) Locked parent scene blocks BEFORE GPU runs
            with self.assertRaises(model.OperationError):
                toolbox.director_storyboard(ctx, prod.id, "s2", slot="storyboard")
            ctx.call.assert_not_called()

            # 2) Scene-scoped active task on sc1 blocks s3 BEFORE GPU runs
            prod.apply([{"op": "director", "fields": {"state": "running", "task": "message", "shots": [], "scope": {"level": "scene", "scene_id": "sc1"}}}], by="user")
            with self.assertRaises(ValueError):
                toolbox.director_storyboard(ctx, prod.id, "s3", slot="storyboard")
            ctx.call.assert_not_called()

            # 3) Locked previs slot blocks BEFORE GPU runs
            prod.apply([
                {"op": "director", "fields": {"state": "idle", "scope": None}},
                {"op": "shot_previs", "shot": "s1", "slot": "storyboard", "path": "media/previs/s1_locked.png", "locked": True},
            ], by="user")
            with self.assertRaises(model.OperationError):
                toolbox.director_storyboard(ctx, prod.id, "s1", slot="storyboard")
            ctx.call.assert_not_called()

            # 4) Unlock and switch to supervised -> stages shot_previs with deterministic timestamp, accepts cleanly via HTTP even if clock ticks
            prod.apply([
                {"op": "shot_previs", "shot": "s1", "slot": "storyboard", "locked": False, "approved": True},
                {"op": "director_autonomy", "autonomy": "collaborative"},
            ], by="user")
            with patch.object(model, "now", return_value="2026-11-27T21:00:00Z"):
                staged = toolbox.director_storyboard(ctx, prod.id, "s1", slot="storyboard", prompt="New rough frame")
            self.assertTrue(staged["staged"])
            self.assertEqual(len(gen_calls), 1)
            self.assertEqual(gen_calls[0][0], "wangp_generate")
            self.assertEqual(gen_calls[0][1]["settings"]["prompt"], "New rough frame")

            client = TestClient(api.create_app(showrunner))
            # Advance clock before accepting -> must STILL accept (200) because created timestamp was frozen at stage time
            with patch.object(model, "now", return_value="2026-11-27T21:05:00Z"):
                ok_accept = client.post(f"/api/productions/{prod.id}/proposals/{staged['proposal']}/accept")
            self.assertEqual(ok_accept.status_code, 200, ok_accept.text)
            self.assertEqual(prod.snapshot()["shots"][0]["previs"]["storyboard"]["prompt"], "New rough frame")

            # 5) Stage another previs proposal, then user edits & locks the slot -> Accept returns 409 and keeps user's locked slot
            prod.apply([{"op": "director_autonomy", "autonomy": "supervised"}], by="user")
            staged2 = toolbox.director_storyboard(ctx, prod.id, "s1", slot="start_keyframe", prompt="AI keyframe")
            self.assertTrue(staged2["staged"])
            prod.apply([{"op": "shot_previs", "shot": "s1", "slot": "start_keyframe", "path": "media/previs/user_kf.png", "locked": True}], by="user")
            stale_res = client.post(f"/api/productions/{prod.id}/proposals/{staged2['proposal']}/accept")
            self.assertEqual(stale_res.status_code, 409)
            self.assertEqual(prod.snapshot()["shots"][0]["previs"]["start_keyframe"]["path"], "media/previs/user_kf.png")
            self.assertTrue(prod.snapshot()["shots"][0]["previs"]["start_keyframe"]["locked"])

            # 6) Virtualization check: director_context, director_references, and director_storyboard return @aliases (never raw relative paths)
            scoped_s1 = toolbox.director_context(ctx, prod.id, scope="shot", shot="s1")
            self.assertTrue(scoped_s1["shot"]["previs"]["storyboard"]["path"].startswith("@prod/"))
            refs_s1 = toolbox.director_references(ctx, prod.id, shot="s1")["shots"][0]
            self.assertTrue(all(a["path"].startswith("@prod/") for a in refs_s1["reusable_assets"]))

            # 7) Concurrent user edit during GPU wait is NOT silently overwritten, and orphan previs file is cleaned up
            prod.apply([{"op": "director_autonomy", "autonomy": "autonomous"}], by="user")
            previs_dir = prod.folder / "media" / "previs"
            before_files = set(previs_dir.glob("*")) if previs_dir.exists() else set()

            def race_call(tool, arguments):
                # User edits s1's end_keyframe while AI's GPU job is running
                prod.apply([{"op": "shot_previs", "shot": "s1", "slot": "end_keyframe", "path": "media/previs/user_race.png"}], by="user")
                out = Path(tmp) / "ai_race.png"
                out.write_bytes(_TINY_PNG)
                return {"status": "done", "result": {"success": True, "gallery_items": [{"id": "visual:race01", "path": "@tmp/ai_race.png"}]}}

            ctx.call = Mock(side_effect=race_call)
            with self.assertRaises(model.OperationError):
                toolbox.director_storyboard(ctx, prod.id, "s1", slot="end_keyframe", prompt="AI raced")
            self.assertEqual(prod.snapshot()["shots"][0]["previs"]["end_keyframe"]["path"], "media/previs/user_race.png")
            after_files = set(previs_dir.glob("*")) if previs_dir.exists() else set()
            self.assertEqual(after_files, before_files)  # orphan cleaned up

    def test_split_shot_previs_inheritance_and_locked_end_keyframe_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, _, _, _ = self._make_service_env(tmp)
            prod.apply([
                {"op": "shot_previs", "shot": "s1", "slot": "storyboard", "path": "media/previs/s1_sb.png"},
                {"op": "shot_previs", "shot": "s1", "slot": "start_keyframe", "path": "media/previs/s1_start.png"},
                {"op": "shot_previs", "shot": "s1", "slot": "end_keyframe", "path": "media/previs/s1_end.png", "locked": True},
            ], by="user")
            # AI cannot split while end_keyframe is locked
            with self.assertRaises(model.OperationError):
                prod.apply([{"op": "split_shot", "shot": "s1", "at_s": 2.5}], by="deepy")

            # User split keeps storyboard & start_keyframe on first, moves end_keyframe to second
            prod.apply([{"op": "split_shot", "shot": "s1", "at_s": 2.5}], by="user")
            first, second = prod.snapshot()["shots"][0], prod.snapshot()["shots"][1]
            self.assertEqual(first["previs"]["storyboard"]["path"], "media/previs/s1_sb.png")
            self.assertEqual(first["previs"]["start_keyframe"]["path"], "media/previs/s1_start.png")
            self.assertIsNone(first["previs"]["end_keyframe"])
            self.assertIsNone(second["previs"]["storyboard"])
            self.assertIsNone(second["previs"]["start_keyframe"])
            self.assertEqual(second["previs"]["end_keyframe"]["path"], "media/previs/s1_end.png")

    def test_rewrite_prompt_clears_prompt_scopes_ai_and_blocks_render(self):
        import threading
        from fastapi.testclient import TestClient
        from plugins.showrunner import api, director as sr_director

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, toolbox, _ = self._make_service_env(tmp)
            prod.apply([
                {"op": "update_shot", "shot": "s1", "fields": {"generation": {"settings": {"prompt": "Old stale <Picture 1> prompt"}}}},
                {"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"prompt": "Untouched s2 prompt"}}}},
            ], by="user")

            launched = []
            jobs = []

            class _FakeJob:
                def __init__(self):
                    self.gate = threading.Event()
                def done(self):
                    return self.gate.is_set()
                def events(self):
                    self.gate.wait(timeout=2.0)
                    return iter(())
                def result(self):
                    self.gate.wait(timeout=2.0)
                    return SimpleNamespace(success=True, cancelled=False, error=None)
                def close(self):
                    pass

            def fake_run_director(prompt, **kwargs):
                launched.append(prompt)
                job = _FakeJob()
                jobs.append(job)
                return job

            showrunner.host.director_unavailable = lambda: None
            showrunner.host.run_director = fake_run_director
            showrunner.director = sr_director.Director(showrunner.store, showrunner.host)
            client = TestClient(api.create_app(showrunner), raise_server_exceptions=False)

            # 1) Rejects missing description or missing shot without touching the existing prompt
            self.assertEqual(client.post(f"/api/productions/{prod.id}/director", json={"task": "rewrite_prompt", "shots": ["s1"], "message": "   "}).status_code, 400)
            self.assertEqual(client.post(f"/api/productions/{prod.id}/director", json={"task": "rewrite_prompt", "shots": [], "message": "New desc"}).status_code, 400)
            self.assertEqual(prod.snapshot()["shots"][0]["generation"]["settings"]["prompt"], "Old stale <Picture 1> prompt")

            # 2) Rejects locked shot without clearing its prompt
            prod.apply([{"op": "update_shot", "shot": "s1", "fields": {"locked": True}}], by="user")
            self.assertEqual(client.post(f"/api/productions/{prod.id}/director", json={"task": "rewrite_prompt", "shots": ["s1"], "message": "New desc"}).status_code, 400)
            self.assertEqual(prod.snapshot()["shots"][0]["generation"]["settings"]["prompt"], "Old stale <Picture 1> prompt")
            prod.apply([{"op": "update_shot", "shot": "s1", "fields": {"locked": False}}], by="user")

            # 3) If run_director fails to start, the old prompt is restored cleanly
            def failing_run(*args, **kwargs):
                raise RuntimeError("boom")
            showrunner.host.run_director = failing_run
            self.assertEqual(client.post(f"/api/productions/{prod.id}/director", json={"task": "rewrite_prompt", "shots": ["s1"], "message": "New desc"}).status_code, 409)
            self.assertEqual(prod.snapshot()["shots"][0]["generation"]["settings"]["prompt"], "Old stale <Picture 1> prompt")

            # 4) Anchored shot with lip_sync=True: clears old prompt, binds song audio_slice, instructs AI to skip <Picture N>, force lip sync, and not render
            song_path = prod.folder / "media" / "track.wav"
            song_path.parent.mkdir(parents=True, exist_ok=True)
            song_path.write_bytes(b"RIFF")
            start_img = prod.folder / "media" / "previs" / "s1_start.png"
            start_img.parent.mkdir(parents=True, exist_ok=True)
            start_img.write_bytes(_TINY_PNG)
            prod.apply([
                {"op": "brief", "fields": {"song": "media/track.wav"}},
                {"op": "edit", "fields": {"audio_mode": "song"}},
                {"op": "update_shot", "shot": "s1", "fields": {"generation": {"settings": {"image_start": "media/previs/s1_start.png"}}}},
            ], by="user")
            showrunner.host.run_director = fake_run_director
            res = client.post(f"/api/productions/{prod.id}/director", json={
                "task": "rewrite_prompt", "shots": ["s1"], "message": "Bob raps directly into the camera while confronting her.", "new_version": False, "lip_sync": True,
            })
            self.assertEqual(res.status_code, 200, res.text)
            s1_after = prod.snapshot()["shots"][0]
            self.assertEqual(s1_after["generation"]["settings"]["prompt"], "")
            self.assertEqual(s1_after["audio_slice"], [0.0, 5.0])
            self.assertEqual(len(launched), 1)
            self.assertIn("previous prompt has been cleared", launched[0].lower())
            self.assertIn("do not add studio-cutout <picture n>", launched[0].lower())
            self.assertIn("force lip sync to audio", launched[0].lower())
            self.assertIn("natural lip movements synchronized", launched[0].lower())
            self.assertIn("do not render", launched[0].lower())

            # 5) While rewrite_prompt is active, Deepy can update s1's prompt, cannot touch s2, cannot change duration, and cannot render
            ctx = SimpleNamespace(
                outputs_dir=str(prod.folder / "media"),
                virtualize=str, resolve=Path, progress=Mock(), cancelled=lambda: False,
                call=Mock(return_value={"status": "ok", "diagnostics": [], "tasks": []}),
            )
            upd = toolbox.update_shot(ctx, prod.id, "s1", {"generation": {"settings": {"prompt": "Fresh clean slap prompt."}}})
            self.assertEqual(prod.snapshot()["shots"][0]["generation"]["settings"]["prompt"], "Fresh clean slap prompt.")
            self.assertIn("next_call", upd)
            with self.assertRaises(ValueError):
                toolbox.update_shot(ctx, prod.id, "s2", {"generation": {"settings": {"prompt": "Sneaky edit"}}})
            with self.assertRaises(ValueError):
                toolbox.update_shot(ctx, prod.id, "s1", {"duration_s": 9.0})
            with self.assertRaisesRegex(ValueError, "only rewrites the shot's prompt"):
                toolbox.render(ctx, prod.id, ["s1"])
            with self.assertRaisesRegex(ValueError, "only rewrites the shot's prompt"):
                toolbox.director_storyboard(ctx, prod.id, "s1", slot="storyboard")
            with self.assertRaisesRegex(ValueError, "only rewrites the shot's prompt"):
                toolbox.record_take(ctx, prod.id, "s1", media="media/previs/s1_start.png")
            with self.assertRaisesRegex(ValueError, "only rewrites the shot's prompt"):
                toolbox.speak(ctx, prod.id, "s1")

            # 6) Pause & resume of rewrite_prompt preserves lip_sync + original description and NEVER tells AI to render
            paused_doc = prod.snapshot()
            paused_doc["director"]["paused"] = {
                "task": "rewrite_prompt", "message": "Bob raps directly into the camera.", "shots": ["s1"],
                "new_version": False, "scope": None, "lip_sync": True,
            }
            resume_prompt = sr_director.build_prompt(paused_doc, "resume", "Keep the neon glare.")
            self.assertIn("bob raps directly into the camera", resume_prompt.lower())
            self.assertIn("force lip sync to audio", resume_prompt.lower())
            self.assertIn("do not render", resume_prompt.lower())
            self.assertNotIn("render again what has no take", resume_prompt.lower())
            jobs[-1].gate.set()
            import time as _time
            for _ in range(50):
                if prod.snapshot()["director"]["state"] == "idle":
                    break
                _time.sleep(0.02)

            # 7) clips audio_mode does NOT hijack shot with song audio_slice when lip_sync=True
            prod.apply([
                {"op": "edit", "fields": {"audio_mode": "clips"}},
                {"op": "update_shot", "shot": "s2", "fields": {"audio_slice": None, "generation": {"settings": {"prompt": "Dialogue shot"}}}},
            ], by="user")
            res_clips = client.post(f"/api/productions/{prod.id}/director", json={
                "task": "rewrite_prompt", "shots": ["s2"], "message": "Maya delivers her line.", "lip_sync": True,
            })
            self.assertEqual(res_clips.status_code, 200, res_clips.text)
            self.assertIsNone(prod.snapshot()["shots"][1].get("audio_slice"))
            self.assertFalse(prod.snapshot()["director"]["new_version"])
            jobs[-1].gate.set()

    def test_previs_from_shot_handles_none_fps_and_duration_and_promote_clears_vpt(self):
        from plugins.showrunner import api, service as sr_service
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, _, _ = self._make_service_env(tmp)
            fake_vid = prod.folder / "media" / "uploads" / "clip.mp4"
            fake_vid.parent.mkdir(parents=True, exist_ok=True)
            fake_vid.write_bytes(b"mp4")
            # _add_take writes explicit None values for fps and duration_s when omitted
            prod.apply([{"op": "add_take", "shot": "s1", "take": {"path": "media/uploads/clip.mp4", "kind": "video"}}], by="user")
            out_png = prod.folder / "media" / "frames" / "extracted.png"
            out_png.parent.mkdir(parents=True, exist_ok=True)
            out_png.write_bytes(_TINY_PNG)
            client = TestClient(api.create_app(showrunner))
            with patch.object(sr_service.media, "probe", return_value={"fps": 24.0, "duration_s": 4.0}), \
                 patch.object(sr_service.ShowrunnerToolbox, "_take_frame", return_value=out_png) as take_frame_mock:
                res = client.post(f"/api/productions/{prod.id}/shots/s2/previs/from-shot", json={"slot": "start_keyframe"})
            self.assertEqual(res.status_code, 200, res.text)
            passed_take = take_frame_mock.call_args[0][2]
            self.assertEqual(passed_take["fps"], 24.0)
            self.assertEqual(passed_take["duration_s"], 4.0)

            # Promoting clears stale image_refs AND orphaned video_prompt_type="I" on non-requires_image_refs models,
            # while preserving explicit image_refs on requires_image_refs=True models (e.g. LongCat Avatar / LTX-2 MSR).
            showrunner.host.template_catalog = lambda extra=(): [
                {**entry, "label": entry["name"], "longest_frames": entry.get("window_max"), "requires_image_refs": False}
                for entry in _sample_phase3_catalog()
            ]
            prod.apply([{"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"image_refs": ["media/uploads/clip.mp4"], "video_prompt_type": "I"}}}}], by="user")
            pr = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "start_keyframe"})
            self.assertEqual(pr.status_code, 200, pr.text)
            s2_settings = prod.snapshot()["shots"][1]["generation"]["settings"]
            self.assertNotIn("image_refs", s2_settings)
            self.assertNotIn("video_prompt_type", s2_settings)

            showrunner.host.template_catalog = lambda extra=(): [
                {**entry, "label": entry["name"], "longest_frames": entry.get("window_max"), "requires_image_refs": True}
                for entry in _sample_phase3_catalog()
            ]
            prod.apply([{"op": "update_shot", "shot": "s2", "fields": {"generation": {"settings": {"image_refs": ["media/uploads/clip.mp4"], "video_prompt_type": "KI"}}}}], by="user")
            pr2 = client.post(f"/api/productions/{prod.id}/shots/s2/previs/promote", json={"slot": "start_keyframe"})
            self.assertEqual(pr2.status_code, 200, pr2.text)
            s2_settings2 = prod.snapshot()["shots"][1]["generation"]["settings"]
            self.assertEqual(s2_settings2["image_refs"], ["media/uploads/clip.mp4"])
            self.assertEqual(s2_settings2["video_prompt_type"], "KI")

    def test_director_scene_and_bible_normalize_llm_aliases_and_preserve_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prod, showrunner, _, _ = self._make_service_env(tmp)
            tb = ShowrunnerToolbox(showrunner)
            ctx = SimpleNamespace(outputs_dir=prod.folder / "media", virtualize=str, resolve=Path,
                                  cancelled=lambda: False, call=lambda *a, **k: {"status": "ok"})
            # Deepy calls director_bible with descriptive id (no name) and subject_id alias on props.
            prod.apply([{"op": "director_autonomy", "autonomy": "autonomous"}], by="user")
            res_env = tb.director_bible(ctx, prod.id, domain="environments", items=[
                {"id": "env_street_cars", "description": "Neon city street lined with luxury cars."},
            ])
            self.assertFalse(res_env["staged"])
            res_prop = tb.director_bible(ctx, prod.id, domain="props", items=[
                {"id": "prop_gold_grill", "description": "Gold teeth grill.", "subject_id": "c1"},
            ])
            self.assertFalse(res_prop["staged"])
            doc = prod.snapshot()
            env_entry = next(e for e in doc["bible"]["environments"] if e["id"] == "env_street_cars")
            self.assertEqual(env_entry["name"], "Street Cars")
            prop_entry = next(p for p in doc["bible"]["props"] if p["id"] == "prop_gold_grill")
            self.assertEqual(prop_entry["name"], "Gold Grill")
            self.assertEqual(prop_entry["owner_cast_id"], "c1")
            self.assertNotIn("subject_id", prop_entry)

            # Deepy calls director_scene with common LLM aliases: name, shots, intent, environment (by name).
            res_sc = tb.director_scene(ctx, prod.id, scenes=[
                {"name": "Verse 1 — Money & Cars", "intent": "Bob raps by luxury cars.", "environment": "Street Cars", "shots": ["s1", "s2"]},
            ])
            self.assertFalse(res_sc["staged"])
            doc2 = prod.snapshot()
            sc = next(s for s in doc2["scenes"] if s["title"] == "Verse 1 — Money & Cars")
            self.assertEqual(sc["summary"], "Bob raps by luxury cars.")
            self.assertEqual(sc["environment_id"], "env_street_cars")
            self.assertNotIn("name", sc)
            self.assertNotIn("shots", sc)
            self.assertEqual([s["scene_id"] for s in doc2["shots"]], [sc["id"], sc["id"], None])

            # Aliased `shots` still respects approved-shot proposal gating in collaborative mode,
            # and accepting the staged proposal applies the normalized title + shot assignment.
            prod.apply([
                {"op": "director_autonomy", "autonomy": "collaborative"},
                {"op": "shot_tracks", "shot": "s1", "approved": True},
            ], by="user")
            staged = tb.director_scene(ctx, prod.id, scenes=[{"name": "Other Scene", "shots": ["s1"]}])
            self.assertTrue(staged["staged"])
            prod.apply([{"op": "proposal_accept", "proposal": staged["proposal"]}], by="user")
            doc3 = prod.snapshot()
            other = next(s for s in doc3["scenes"] if s["title"] == "Other Scene")
            self.assertEqual(doc3["shots"][0]["scene_id"], other["id"])

            # Aliased `shots` still respects locked shots (atomic rejection, no empty shell scene created).
            scene_count_before = len(doc3["scenes"])
            prod.apply([
                {"op": "director_autonomy", "autonomy": "autonomous"},
                {"op": "update_shot", "shot": "s2", "fields": {"locked": True}},
            ], by="user")
            with self.assertRaises(model.OperationError):
                tb.director_scene(ctx, prod.id, scenes=[{"name": "Blocked Scene", "shots": ["s2"]}])
            self.assertEqual(len(prod.snapshot()["scenes"]), scene_count_before)


if __name__ == "__main__":
    unittest.main()
