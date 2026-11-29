# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mcp.server.fastmcp import FastMCP

from plugins.showrunner.store import ProductionStore
from plugins.showrunner.toolbox import ShowrunnerToolbox
from shared.mcp import plugin_toolbox
from shared.mcp.server import call_tool_inline
from shared.utils.plugins import WAN2GPPlugin


class _TestPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self._deepy_toolbox = None


class ShowrunnerPluginArgumentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ProductionStore(Path(self.tmp.name))
        self.prod = self.store.create("Test film", "short_film")
        self.prod.apply([{"op": "replace_plan", "shots": [
            {"id": "s1", "title": "Opening", "camera": "Medium shot", "duration_s": 5.0,
             "generation": {"template": "gen_video", "settings": {"prompt": "A cup on a table. Medium shot."}}},
        ]}], by="user")

        showrunner = SimpleNamespace(
            store=self.store,
            catalog=lambda doc: [],
            shot_size=lambda *args, **kwargs: "832x480",
            with_cast_loras=lambda doc, shot, entry, settings: (settings, None),
            host=SimpleNamespace(settings=lambda: {"any_shot_length": True}),
        )
        self.toolbox = ShowrunnerToolbox(showrunner)
        plugin = _TestPlugin()
        self.toolbox.register(plugin)
        self.toolboxes = {"showrunner": plugin._deepy_toolbox}

        self.server = FastMCP("showrunner-args")
        self.jobs = Mock()
        self.policy = SimpleNamespace(
            output_roots=[str(Path(self.tmp.name) / "outputs")],
            read_enabled=False,
            write_enabled=False,
            virtualize_path=lambda path: path,
            virtualize_result=lambda result: result,
        )
        self.session = SimpleNamespace(_state={})
        with patch("shared.mcp.plugin_toolbox.active_toolboxes", return_value=self.toolboxes):
            plugin_toolbox.register(self.server, self.session, self.jobs, self.policy, allow_async=True, virtualized=False)

    def _call(self, arguments):
        return call_tool_inline(self.server, "wangp_plugins", arguments)

    def test_update_shot_with_production_and_shot_inside_fields_explains_fix_and_does_not_execute(self):
        before = self.prod.snapshot()
        response = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {
                "fields": {
                    "production": self.prod.id,
                    "shot": "s1",
                    "camera": "Fixed overhead camera",
                },
            },
        })

        self.assertEqual(response["status"], "error")
        error = response["error"]
        self.assertIn("production", error)
        self.assertIn("shot", error)
        self.assertIn("Found production, shot inside fields", error)
        self.assertIn("top level of arguments beside fields", error)
        self.assertIn("Required arguments: production, shot, fields.", error)
        self.assertIn("Nothing was executed.", error)
        self.assertIn("Call structure:", error)
        self.assertEqual(self.prod.snapshot()["revision"], before["revision"])
        self.assertEqual(self.prod.snapshot()["shots"][0]["camera"], "Medium shot")

        # Even with wait=False, malformed requests must be rejected before starting a background job.
        async_response = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "wait": False,
            "arguments": {"fields": {"production": self.prod.id, "shot": "s1", "camera": "Overhead"}},
        })
        self.assertEqual(async_response["status"], "error")
        self.jobs.start_tool.assert_not_called()

        # Applying the guidance in the next attempt succeeds cleanly.
        fixed = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {
                "production": self.prod.id,
                "shot": "s1",
                "fields": {"camera": "Fixed overhead camera"},
            },
        })
        self.assertEqual(fixed["status"], "done")
        self.assertEqual(self.prod.snapshot()["shots"][0]["camera"], "Fixed overhead camera")

    def test_nested_required_and_optional_argument_variations_do_not_execute(self):
        before_rev = self.prod.snapshot()["revision"]

        # production, shot, and optional revision all nested inside fields
        nested_all = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {"fields": {"production": self.prod.id, "shot": "s1", "revision": before_rev, "camera": "Wide"}},
        })
        self.assertEqual(nested_all["status"], "error")
        self.assertIn("Found production, shot, revision inside fields", nested_all["error"])
        self.assertIn("Nothing was executed.", nested_all["error"])

        # Only shot misplaced inside fields while production is at top level
        nested_one = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {"production": self.prod.id, "fields": {"shot": "s1", "camera": "Wide"}},
        })
        self.assertEqual(nested_one["status"], "error")
        self.assertIn("missing required argument: shot", nested_one["error"])
        self.assertIn("Found shot inside fields", nested_one["error"])
        self.assertIn("Nothing was executed.", nested_one["error"])

        # Nested inside fields alongside an unknown top-level key
        mixed = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {"shot_id": "s1", "fields": {"production": self.prod.id, "shot": "s1", "camera": "Wide"}},
        })
        self.assertEqual(mixed["status"], "error")
        self.assertIn("missing production, shot; not allowed: shot_id", mixed["error"])
        self.assertIn("Found production, shot inside fields", mixed["error"])
        self.assertIn("Nothing was executed.", mixed["error"])

        # Non-dict fields with missing production/shot must report all missing required args cleanly
        bad_type = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {"fields": "not-an-object"},
        })
        self.assertEqual(bad_type["status"], "error")
        self.assertIn("missing required arguments: production, shot", bad_type["error"])
        self.assertIn("Nothing was executed.", bad_type["error"])

        # Duplicated production/shot both at top level and inside fields must still fail without mutating the shot
        duplicated = self._call({
            "plugin": "showrunner",
            "action": "update_shot",
            "arguments": {
                "production": self.prod.id,
                "shot": "s1",
                "fields": {"production": self.prod.id, "shot": "s1", "camera": "Wide"},
            },
        })
        self.assertEqual(duplicated["status"], "error")
        self.assertIn("Unknown shot fields: production, shot", duplicated["error"])

        # Action without an example (record_take) still reports nested misplaced args plus contract
        no_example = self._call({
            "plugin": "showrunner",
            "action": "record_take",
            "arguments": {"card": {"production": self.prod.id, "shot": "s1", "text": "Title"}},
        })
        self.assertEqual(no_example["status"], "error")
        self.assertIn("Found production, shot inside card", no_example["error"])
        self.assertIn("Nothing was executed.", no_example["error"])
        self.assertIn("The contract of record_take:", no_example["error"])

        self.assertEqual(self.prod.snapshot()["revision"], before_rev)
        self.assertEqual(self.prod.snapshot()["shots"][0]["camera"], "Medium shot")


if __name__ == "__main__":
    unittest.main()
