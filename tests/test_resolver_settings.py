"""Shipped defaults, settings and index kept from the plugin's earlier ID, and missing credentials."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import hermes_yaml as yaml

from harness import (
    PACKAGE, PLUGIN_ID, JsonObject, Profile, Skill, Wire, json_list, json_object, json_text, provider_boundary,
    recommended, section, settings, stop_plugins,
)

# The plugin's earlier ID. Existing installs keep their settings and index under it.
EARLIER_ID = "hermes-skill-recommendations"
EMAIL = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
SKILLS = (
    *(Skill(name, f"{name.title()} handles email.", f"{name} email notes.") for name in EMAIL),
    Skill("forecast", "Weather forecasts.", "Forecast weather body.", "triggers: [forecast-tool]\n"),
)
EMBEDDING_ONLY = settings(semantic={"top_k": 2}, rerank={"enabled": False}, jev={"enabled": False})


class Warnings(logging.Handler):
    """Every WARNING record any logger emits while attached to the root logger."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())

    def about(self, text: str) -> list[str]:
        return [message for message in self.messages if text in message]


class ResolverSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.wire = Wire()
        boundary = provider_boundary(self.wire)
        boundary.__enter__()
        self.addCleanup(boundary.__exit__, None, None, None)
        self.addCleanup(stop_plugins)
        self.warnings = Warnings()
        logging.getLogger().addHandler(self.warnings)
        self.addCleanup(logging.getLogger().removeHandler, self.warnings)

    def write_config(self, profile: Profile, enabled: str, entries: dict[str, JsonObject]) -> None:
        config = {"plugins": {"enabled": [enabled], "entries": {key: {"settings": value} for key, value in entries.items()}}}
        (profile.home / "config.yaml").write_text(yaml.safe_dump(config))

    def remove_credential(self, profile: Profile, name: str) -> None:
        """Unset *name* for both the worker (the profile's .env) and turns (the process environment)."""
        env = profile.home / ".env"
        env.write_text("".join(f"{line}\n" for line in env.read_text().splitlines() if not line.startswith(f"{name}=")))
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(name, None)

    def test_settings_under_the_earlier_id_apply_with_one_warning(self) -> None:
        profile = Profile(self.root, "earlier", SKILLS, EMBEDDING_ONLY)
        self.write_config(profile, PLUGIN_ID, {EARLIER_ID: EMBEDDING_ONLY})
        profile.start()
        self.wire.reset()

        self.assertEqual(recommended(profile.turn("check the email")), ["alpha", "bravo"])
        self.assertEqual(recommended(profile.turn("check the email again")), ["alpha", "bravo"])
        semantic = json_list(profile.skill_query("email")["semantic"])
        self.assertEqual([json_object(row)["name"] for row in semantic], ["alpha", "bravo"])
        self.assertEqual((self.wire.reranks, self.wire.jevs), ([], []))
        self.assertEqual(len(self.warnings.about(EARLIER_ID)), 1)

    def test_settings_under_the_new_id_win_over_the_earlier_id(self) -> None:
        profile = Profile(self.root, "both", SKILLS, EMBEDDING_ONLY)
        earlier = settings(semantic={"top_k": 1}, rerank={"enabled": False}, jev={"enabled": False})
        self.write_config(profile, PLUGIN_ID, {PLUGIN_ID: EMBEDDING_ONLY, EARLIER_ID: earlier})
        profile.start()

        self.assertEqual(recommended(profile.turn("check the email")), ["alpha", "bravo"])
        self.assertEqual(self.warnings.about(EARLIER_ID), [])

    def test_an_index_built_under_the_earlier_id_is_reused_without_embedding(self) -> None:
        # The earlier install: its own directory, manifest name and settings key.
        profile = Profile(self.root, "renamed", SKILLS, EMBEDDING_ONLY)
        plugins = profile.home / "plugins"
        (plugins / PLUGIN_ID).rename(plugins / EARLIER_ID)
        manifest = plugins / EARLIER_ID / "plugin.yaml"
        manifest.write_text(manifest.read_text().replace(f"name: {PLUGIN_ID}\n", f"name: {EARLIER_ID}\n"))
        self.write_config(profile, EARLIER_ID, {EARLIER_ID: EMBEDDING_ONLY})
        profile.start()
        self.assertNotEqual(self.wire.embeddings, [])  # that install paid for the index
        stop_plugins()
        self.wire.reset()

        # The renamed install, with the settings still under the earlier ID.
        (plugins / EARLIER_ID).rename(plugins / PLUGIN_ID)
        shutil.copyfile(PACKAGE / "plugin.yaml", plugins / PLUGIN_ID / "plugin.yaml")
        self.write_config(profile, PLUGIN_ID, {EARLIER_ID: EMBEDDING_ONLY})
        profile.start()

        self.assertEqual(self.wire.embeddings, [])
        self.assertEqual(recommended(profile.turn("check the email")), ["alpha", "bravo"])
        self.assertEqual(self.wire.embeddings, [["check the email"]])

    def test_without_a_voyage_key_jev_ranks_the_library_with_one_warning(self) -> None:
        profile = Profile(self.root, "no-voyage", SKILLS, settings())
        self.remove_credential(profile, "VOYAGE_AI_API_KEY")
        profile.start()  # a published snapshot is what lets the gateway admit messages
        self.wire.nouls.update(alpha=0.9, bravo=0.8, charlie=0.3)

        self.assertEqual(recommended(profile.turn("check the email")), ["alpha", "bravo"])
        answer = profile.skill_query("email")
        self.assertEqual((answer["success"], answer["semantic_status"]), (True, "snapshot"))
        self.assertEqual([json_object(row)["name"] for row in json_list(answer["semantic"])], ["alpha", "bravo"])
        self.assertEqual((self.wire.embeddings, self.wire.reranks), ([], []))
        self.assertEqual(len(self.warnings.about("VOYAGE_AI_API_KEY")), 1)
        receipt = profile.receipts()[-1]
        self.assertEqual((receipt["path"], section(receipt, "retrieval")["status"]), ("jev", "skipped"))

    def test_without_either_key_exact_triggers_are_served_with_one_warning_each(self) -> None:
        # The published snapshot, then the discovery that skill_query runs when refresh is off.
        for name, refresh in (("no-keys", True), ("no-keys-frozen", False)):
            with self.subTest(refresh=refresh):
                self.warnings.messages.clear()
                profile = Profile(self.root, name, SKILLS, settings(refresh={"enabled": refresh}))
                self.remove_credential(profile, "VOYAGE_AI_API_KEY")
                self.remove_credential(profile, "TYPESAFE_AI_JEV_KEY")
                profile.start()

                self.assertEqual(recommended(profile.turn("use forecast-tool for the email")), ["forecast"])
                self.assertEqual(recommended(profile.turn("check the email")), [])
                answer = profile.skill_query("forecast-tool for the email")
                self.assertEqual(
                    (answer["success"], answer["semantic"], answer["semantic_status"]), (True, [], "exact_only"),
                )
                self.assertEqual([json_object(row)["name"] for row in json_list(answer["exact"])], ["forecast"])
                self.assertEqual(self.wire.bodies(), "[[], [], [], []]")
                for key in ("VOYAGE_AI_API_KEY", "TYPESAFE_AI_JEV_KEY"):
                    self.assertEqual(len(self.warnings.about(key)), 1)
                self.assertEqual(self.warnings.about("skill recommendation failed"), [])
                self.assertEqual(profile.receipts()[-1]["path"], "exact")

    def test_exact_triggers_survive_a_host_that_can_open_no_connection(self) -> None:
        # A missing CA bundle fails when a client is built, before any request.
        def refused(*, timeout: float) -> None:
            raise FileNotFoundError("fixture CA bundle")

        for name, keyless in (("offline", False), ("offline-keyless", True)):
            with self.subTest(keyless=keyless):
                profile = Profile(self.root, name, SKILLS, settings())
                if keyless:
                    self.remove_credential(profile, "VOYAGE_AI_API_KEY")
                    self.remove_credential(profile, "TYPESAFE_AI_JEV_KEY")
                profile.start()
                self.warnings.messages.clear()
                with mock.patch("httpx.Client", refused):
                    self.assertEqual(recommended(profile.turn("use forecast-tool for the email")), ["forecast"])
                    answer = profile.skill_query("forecast-tool for the email")

                self.assertEqual([json_object(row)["name"] for row in json_list(answer["exact"])], ["forecast"])
                self.assertEqual(answer["success"], keyless)
                self.assertEqual(bool(self.warnings.about("FileNotFoundError")), not keyless)
                self.assertEqual(profile.receipts()[-1]["path"], "exact")

    def test_without_a_jev_key_the_rerank_result_is_served_with_one_warning(self) -> None:
        profile = Profile(self.root, "no-jev", SKILLS, settings())
        self.remove_credential(profile, "TYPESAFE_AI_JEV_KEY")
        profile.start()
        self.wire.reset()
        self.wire.relevance.update(alpha=0.9, bravo=0.8, charlie=0.3)

        self.assertEqual(recommended(profile.turn("check the email")), ["alpha", "bravo"])
        self.assertEqual(recommended(profile.turn("check the email again")), ["alpha", "bravo"])
        semantic = json_list(profile.skill_query("email")["semantic"])
        self.assertEqual([json_object(row)["name"] for row in semantic], ["alpha", "bravo"])
        self.assertEqual(len(self.wire.reranks), 3)
        self.assertEqual(self.wire.jevs, [])
        self.assertEqual(len(self.warnings.about("TYPESAFE_AI_JEV_KEY")), 1)
        self.assertEqual(self.warnings.about("skill jev check failed"), [])
        receipt = profile.receipts()[-1]
        self.assertEqual((receipt["path"], section(receipt, "jev")["status"]), ("rerank", "no_credential"))

    def test_shipped_defaults_rerank_and_check_five_skills_over_a_045_floor(self) -> None:
        profile = Profile(self.root, "defaults", SKILLS, {"refresh": {"enabled": True, "interval_seconds": 3600}})
        profile.start()
        self.wire.reset()
        self.wire.relevance.update(dict.fromkeys(EMAIL, 0.9))
        self.wire.nouls.update(dict.fromkeys(EMAIL, 0.9))

        self.assertEqual(recommended(profile.turn("check the email")), ["alpha", "bravo", "charlie", "delta", "echo"])
        self.assertEqual((len(self.wire.reranks), len(self.wire.jevs)), (1, 1))

        # A failed rerank serves the embedding ranking. Every email skill scores 0.71 against a
        # message that also names approvals: over the 0.45 default floor.
        self.wire.rerank_status = 503
        self.assertEqual(
            recommended(profile.turn("review the approval email")), ["alpha", "bravo", "charlie", "delta", "echo"],
        )
        self.assertEqual(json_text(self.wire.reranks[-1]["query"]), "review the approval email")


if __name__ == "__main__":
    unittest.main()
