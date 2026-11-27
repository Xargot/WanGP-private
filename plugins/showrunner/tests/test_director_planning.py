# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from plugins.showrunner.director import Director, build_prompt
from plugins.showrunner.store import ProductionStore
from plugins.showrunner.toolbox import ShowrunnerToolbox
from shared.deepy.plugin_jobs import DeepyJob


def finished_job(reply="", *, status="done", error=None, commit=None):
    job = Mock()
    job.done.return_value = False

    def events():
        yield SimpleNamespace(kind="started", data=None)
        if commit:
            commit()
        job.done.return_value = True

    job.events.side_effect = events
    job.result.return_value = SimpleNamespace(status=status, error=error, text=reply, reply=reply)
    return job


class DeepyJobOutcomeTests(unittest.TestCase):
    def test_provider_failure_becomes_a_job_error(self):
        message = "OpenCode: Compaction summary did not match the required template"
        service = Mock(_closing=False, _condition=Condition(), _request_states={}, _revision=0, _instance_id="test",
                       _session=SimpleNamespace(turn_lock=Lock(), media_registry=[]))
        service.events_after.return_value = []
        job = DeepyJob.__new__(DeepyJob)
        job._service, job._submission_id = service, "plugin-test"
        job._steers, job._cancel = 0, Event()
        job._scan = Mock()
        job.prompt, job.owner = "Plan the production", "Showrunner"

        def submit(_prompt, submission_id, **_kwargs):
            service._request_states[submission_id] = {"phase": "finished", "interrupted": False, "error": message}

        service.submit.side_effect = submit
        with self.assertRaisesRegex(RuntimeError, message):
            job._follow([])


class DirectorPlanningTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = ProductionStore(folder.name)
        self.production = self.store.create("Long plan", "short_film", text="Plan a scene.", plan_first=True)
        self.identifier = self.production.snapshot()["id"]
        self.host = Mock()
        self.host.settings.return_value = {"notify_turns": False}
        self.host.director_info.return_value = {"available": True, "reason": ""}
        self.host.director_unavailable.return_value = None
        self.host.production_workspace.return_value = "test-workspace"
        self.director = Director(self.store, self.host)
        self.events = []
        self.store.subscribe(self.events.append)

    def run_plan(self, *jobs):
        self.host.run_director.side_effect = jobs
        with patch("plugins.showrunner.director.threading.Thread",
                   side_effect=lambda target, args, **_: SimpleNamespace(start=lambda: target(*args))):
            self.director.start(self.identifier, "plan")
        return self.production.snapshot()

    def add_shot(self):
        self.production.apply([{"op": "add_shots", "shots": [{"title": "Arrival", "duration_s": 5,
            "generation": {"template": "gen_video", "settings": {"prompt": "A wide establishing shot."}}}]}], by="deepy")

    def test_full_prose_reply_is_saved_and_retry_commits_the_plan(self):
        reply = "Draft: " + "An establishing shot. " * 1050 + "End of shot twelve."
        doc = self.run_plan(finished_job(reply), finished_job("Saved the shots.", commit=self.add_shot))
        self.assertIn(reply, [entry["text"] for entry in doc["log"]])
        self.assertEqual((doc["stage"], len(doc["shots"]), doc["director"]["last"]["status"]), ("review", 1, "done"))
        first, retry = self.host.run_director.call_args_list
        self.assertEqual(first.kwargs["session_dir"], retry.kwargs["session_dir"])
        self.assertIn("did not save any shots", retry.args[0])
        terminal = [event["event"] for event in self.events if event.get("type") == "director" and event.get("event") in ("done", "error")]
        self.assertEqual(terminal, ["done"])

    def test_missing_plan_fails_after_one_retry_and_can_continue(self):
        doc = self.run_plan(finished_job("I will save it."), finished_job("I still have a draft."))
        self.assertEqual(self.host.run_director.call_count, 2)
        self.assertEqual((doc["stage"], doc["shots"]), ("planning", []))
        last = doc["director"]["last"]
        self.assertEqual((last["status"], last["task"]), ("error", "plan"))
        self.assertIn("without saving any shots", last["error"])
        self.assertIn("reuse the draft", build_prompt(doc, "continue"))
        self.assertTrue(any(event.get("event") == "error" for event in self.events))

    def test_queued_message_waits_for_successful_plan_recovery(self):
        first = finished_job("An unsaved draft.")
        result = first.result.return_value

        def queue_after_provider_finishes():
            self.director.queue(self.identifier, "Review the saved shots.")
            return result

        first.result.side_effect = queue_after_provider_finishes
        doc = self.run_plan(first, finished_job("Saved it.", commit=self.add_shot), finished_job("Reviewed."))

        self.assertEqual(self.host.run_director.call_count, 3)
        self.assertIn("did not save any shots", self.host.run_director.call_args_list[1].args[0])
        self.assertIn("Review the saved shots.", self.host.run_director.call_args_list[2].args[0])
        self.assertEqual(doc["director"]["queued"], [])
        self.assertEqual(doc["director"]["last"]["task"], "message")

    def test_failed_plan_leaves_queued_message_waiting(self):
        first = finished_job(commit=lambda: self.director.queue(self.identifier, "Review the saved shots."))
        doc = self.run_plan(first, finished_job())

        self.assertEqual(self.host.run_director.call_count, 2)
        self.assertEqual(doc["director"]["last"]["status"], "error")
        self.assertEqual(doc["director"]["queued"], ["Review the saved shots."])

    def test_stop_between_attempts_prevents_automatic_retry(self):
        first = finished_job("An unsaved draft.")
        first.close.side_effect = lambda: self.director.stop(self.identifier)
        doc = self.run_plan(first)
        self.host.run_director.assert_called_once()
        self.assertEqual(doc["director"]["last"]["status"], "cancelled")

    def test_provider_error_does_not_retry(self):
        doc = self.run_plan(finished_job(status="error", error="Lost connection"))
        self.host.run_director.assert_called_once()
        self.assertEqual(doc["director"]["last"]["error"], "Lost connection")

    def test_review_hold_ends_the_turn_without_starting_queued_work(self):
        self.add_shot()
        self.production.apply([{"op": "director", "fields": {"queued": ["Assemble next"]}}], by="system", record=False)
        evidence = {"outcome": "review", "note": "Motion could not be verified."}

        def inspect_saved_take():
            self.assertTrue(self.director.hold_for_take_review(self.identifier, "s1", "t1", evidence["note"]))

        job = finished_job(status="cancelled", commit=inspect_saved_take)
        self.host.run_director.return_value = job
        with patch("plugins.showrunner.director.threading.Thread",
                   side_effect=lambda target, args, **_: SimpleNamespace(start=lambda: target(*args))):
            self.director.start(self.identifier, "shoot", shots=["s1"])

        job.cancel.assert_called_once()
        self.host.run_director.assert_called_once()
        doc = self.production.snapshot()
        self.assertEqual(doc["director"]["state"], "idle")
        self.assertEqual(doc["director"]["queued"], ["Assemble next"])
        last = doc["director"]["last"]
        self.assertEqual((last["status"], last["error"]), ("done", None))
        self.assertIn("s1 t1 is saved and needs human review", last["text"])
        self.assertIn(evidence["note"], last["text"])

    def test_focused_tasks_keep_guidance_available_without_full_skill_reads(self):
        doc = self.production.snapshot()
        for task in ("reshoot", "shoot", "message"):
            with self.subTest(task=task):
                prompt = build_prompt(doc, task, "Change the camera.", ["s1"])
                self.assertIn("focused-shot guidance", prompt)
                self.assertIn("Preserve duration, trim, song cue", prompt)
                self.assertNotIn("wangp://skills/edited-film", prompt)

    def test_new_plan_is_given_the_directing_and_kind_guides(self):
        self.run_plan(finished_job("Saved.", commit=self.add_shot))
        prompt = self.host.run_director.call_args.args[0]
        self.assertIn("Read wangp://skills/showrunner/directing and wangp://skills/edited-film", prompt)

    def test_saved_plan_blocks_render_during_followup_until_shoot(self):
        self.add_shot()
        toolbox = ShowrunnerToolbox(Mock())
        toolbox._production = Mock(return_value=self.production)
        toolbox._only_the_fix = Mock()
        toolbox.render_shot = Mock()
        self.production.apply([{"op": "stage", "stage": "editing"},
                               {"op": "director", "fields": {"task": "message", "state": "running"}}],
                              by="system", record=False)
        with self.assertRaisesRegex(ValueError, "press Shoot"):
            toolbox.render(Mock(), self.identifier, ["s1"])
        toolbox.render_shot.assert_not_called()

        def check_shoot_authorization(prompt, **settings):
            toolbox._require_shoot(Mock(), self.production)
            return finished_job()

        self.host.run_director.side_effect = check_shoot_authorization
        with patch("plugins.showrunner.director.threading.Thread",
                   side_effect=lambda target, args, **_: SimpleNamespace(start=lambda: target(*args))):
            self.director.start(self.identifier, "shoot")
        self.host.run_director.assert_called_once()
        self.assertFalse(self.production.snapshot()["director"]["plan_review_pending"])

    def test_tool_validation_without_shots_does_not_enter_review(self):
        self.production.apply([{"op": "stage", "stage": "planning"}], by="system", record=False)
        toolbox = Mock()
        toolbox._production.return_value = self.production
        toolbox._warnings.return_value = []
        toolbox._script_warnings.return_value = []
        toolbox._prompt_guides.return_value = {}
        toolbox._validate.return_value = [], {}
        with patch("plugins.showrunner.toolbox.templates.places_missing", return_value=[]):
            ShowrunnerToolbox.plan(toolbox, None, self.identifier)
        self.assertEqual(self.production.snapshot()["stage"], "planning")
