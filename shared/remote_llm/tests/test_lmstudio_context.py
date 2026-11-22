# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import unittest
from unittest.mock import Mock, patch

import requests

from shared.remote_llm.opencode_backend import OpenCodeBackend
from shared.remote_llm.usage import build_remote_usage_stats


def instance(identifier, context_length):
    return {"id": identifier, "config": {"context_length": context_length}}


class LMStudioContextTests(unittest.TestCase):
    def setUp(self):
        catalog = [{"provider": "lmstudio", "model": "selected", "context_window": 262144},
                   {"provider": "other", "model": "selected", "context_window": 32000}]
        self.backend = OpenCodeBackend({"provider": "lmstudio", "model": "selected", "model_catalog": catalog})
        self.addCleanup(self.backend._temp_dir.cleanup)
        self.addCleanup(self.backend.close)
        self.backend._api = 2
        self.lookup = self.enterContext(patch("shared.remote_llm.lmstudio_handoff.requests.get"))
        self.lookup.return_value = Mock(status_code=200, **{"json.return_value": {
            "data": {"id": "lmstudio", "settings": {"baseURL": "http://127.0.0.1:4321/v1"}}}})
        self.native = self.enterContext(patch("shared.remote_llm.lmstudio_handoff.requests.request"))

    def set_instances(self, *instances):
        self.native.return_value = Mock(status_code=200, **{"json.return_value": {"models": [
            {"key": "unrelated", "loaded_instances": [instance("unrelated", 32768)]},
            {"key": "selected", "max_context_length": 262144, "loaded_instances": list(instances)},
        ]}})

    def stats(self, **info):
        return build_remote_usage_stats(self.backend._usage({"info": {"tokens": {"input": 93700, "output": 60}, **info}}))

    def test_loaded_limit_is_displayed_and_rechecked_after_reload(self):
        self.set_instances(instance("selected", 120064))
        with patch("shared.remote_llm.opencode_backend.time.monotonic", side_effect=[100.0, 101.0, 110.0]):
            self.assertEqual(self.stats()["text"], "context 93,760 / 120,064 tk")
            self.assertEqual(self.stats()["context_window"], 120064)
            self.native.assert_called_once()
            self.assertEqual(self.native.call_args.args, ("GET", "http://127.0.0.1:4321/api/v1/models"))
            self.set_instances(instance("selected", 131072))
            self.assertEqual(self.stats()["context_window"], 131072)

    def test_unloaded_model_is_labeled_with_catalog_limit(self):
        self.set_instances()
        self.assertEqual(self.stats()["text"], "context 93,760 / 262,144 tk (model limit)")

    def test_explicit_instance_takes_precedence(self):
        self.set_instances(instance("other-instance", 32768), instance("selected", 120064))
        self.assertEqual(self.stats()["context_window"], 120064)

    def test_ambiguous_and_unavailable_limits_use_catalog(self):
        with patch("shared.remote_llm.opencode_backend.time.monotonic", side_effect=[100.0, 110.0]):
            self.set_instances(instance("instance-one", 120064), instance("instance-two", 32768))
            self.assertTrue(self.stats()["text"].endswith("(model limit)"))
            self.native.side_effect = requests.Timeout
            self.assertTrue(self.stats()["text"].endswith("(model limit)"))

    def test_other_provider_uses_catalog_without_local_lookup(self):
        self.assertEqual(self.stats(providerID="other", modelID="selected")["text"], "context 93,760 / 32,000 tk")
        self.lookup.assert_not_called()
