# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from plugins.showrunner.director import Director, build_prompt
from plugins.showrunner.store import ProductionStore
from plugins.showrunner.toolbox import ShowrunnerToolbox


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
