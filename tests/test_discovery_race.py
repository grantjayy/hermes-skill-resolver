"""A skill write that moves files while discovery walks the library is a race, not a broken library."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from unittest import mock

from harness import Profile, Skill, Wire, provider_boundary, recommended, settings, stop_plugins

EMBEDDING_ONLY = settings(semantic={"min_score": 0.5}, rerank={"enabled": False}, jev={"enabled": False})
SKILLS = (
    Skill("support", "Support handles email.", "Support email body."),
    Skill("weather", "Weather notes.", "Weather body."),
)


class DiscoveryRaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.wire = Wire()
        self.boundary = provider_boundary(self.wire)
        self.boundary.__enter__()
        self.profile = Profile(Path(self.directory.name), "race", SKILLS, settings())
        self.references = self.profile.home / "skills" / "support" / "references"
        self.references.mkdir()
        (self.references / "notes.md").write_text("# Notes\n\nSupport email notes.\n")
        self.profile.start()
        self.module = self.profile.module()
        self.logger = self.module.logger

    def tearDown(self) -> None:
        try:
            stop_plugins()
        finally:
            self.boundary.__exit__(None, None, None)
            self.directory.cleanup()

    def edit_library(self) -> None:
        """An edit that only native discovery can judge, so the next tick has to scan."""
        skill = self.references.parent / "SKILL.md"
        skill.write_text(skill.read_text().replace("description: Support", "description: Revised support"))

    def native_with(
        self, during_first_scan: Callable[[], None], after_first_scan: Callable[[], None],
    ) -> AbstractContextManager[object]:
        """Run the real native discovery, with a writer acting around the first scan only."""
        real = self.module.skills_list
        calls = 0

        def native(**kwargs: object) -> str:
            nonlocal calls
            calls += 1
            if calls > 1:
                return real(**kwargs)
            during_first_scan()
            try:
                return real(**kwargs)
            finally:
                after_first_scan()

        return mock.patch.object(self.module, "skills_list", native)

    def tick(self) -> str:
        with self.profile.active():
            return self.profile.worker().tick()

    def test_entry_that_vanishes_mid_scan_is_retried_without_a_warning(self) -> None:
        # A batch rollback moves the skill aside and copies the snapshot back: the walk lists an
        # entry whose target is gone by the time it is stat'ed, then the writer finishes.
        vanishing = self.references / "rollback.md"
        self.edit_library()
        with self.native_with(
            lambda: os.symlink(self.references / "moved-aside.md", vanishing), vanishing.unlink,
        ), self.assertNoLogs(self.logger, logging.WARNING):
            status = self.tick()
        self.assertIn(status, {"ready", "refreshed"})

    def native_each(
        self, during_scan: Callable[[], None], after_scan: Callable[[], None],
    ) -> AbstractContextManager[object]:
        """Run the real native discovery, with a writer acting around every scan."""
        real = self.module.skills_list

        def native(**kwargs: object) -> str:
            during_scan()
            try:
                return real(**kwargs)
            finally:
                after_scan()

        return mock.patch.object(self.module, "skills_list", native)

    def test_bookkeeping_write_at_the_root_during_every_scan_still_publishes(self) -> None:
        # skill_view rewrites .usage.json at the library root on every call. Discovery never
        # reads it, so a scan it lands inside is still a scan of a library that held still.
        usage = self.profile.home / "skills" / ".usage.json"
        staged = usage.with_name(".usage_staged.tmp")

        def write_usage() -> None:
            staged.write_text('{"support": {"views": 1}}')
            os.replace(staged, usage)

        self.edit_library()
        with self.native_each(write_usage, write_usage):
            status = self.tick()
        self.assertEqual(status, "refreshed")

    def test_folder_that_appears_and_vanishes_inside_a_skill_still_discards_the_scan(self) -> None:
        # Below the root the check stays strict: the scan may have listed the short-lived entry,
        # and the final listing cannot show that it did.
        transient = self.references / "transient"
        self.edit_library()
        with self.native_each(transient.mkdir, transient.rmdir), \
                self.assertLogs(self.logger, logging.INFO) as logs:
            status = self.tick()
        self.assertEqual(status, "changing")
        discarded = [line for line in logs.output if "skill_discovery scan_discarded" in line]
        self.assertEqual(len(discarded), 2)
        self.assertIn(f"changed={self.references}", discarded[0])

    def rank_by_embedding(self) -> None:
        """What the index holds decides alone. The scan that a changed config asks for is done."""
        self.profile.configure(EMBEDDING_ONLY)
        self.assertIn(self.tick(), {"ready", "refreshed"})

    def test_new_skill_text_is_served_without_another_native_scan(self) -> None:
        # Reading the whole library again takes seconds of a gateway's time, and most edits touch
        # only the text of a skill.
        self.rank_by_embedding()
        skill = self.references.parent / "SKILL.md"
        nested = self.references / "deep" / "deploy.md"

        def add_nested() -> None:
            nested.parent.mkdir()
            nested.write_text("Deploy notes.\n")

        steps: tuple[tuple[str, Callable[[], object], dict[str, list[str]]], ...] = (
            ("edited reference", lambda: (self.references / "notes.md").write_text("Pooler notes.\n"), {"pooler": ["support"]}),
            ("added reference", add_nested, {"deploy": ["support"], "pooler": ["support"]}),
            ("removed reference", (self.references / "notes.md").unlink, {"pooler": [], "deploy": ["support"]}),
            ("removed folder", lambda: shutil.rmtree(self.references), {"deploy": []}),
            ("first reference", lambda: (self.references.mkdir(), (self.references / "new.md").write_text("Deploy.\n")), {"deploy": ["support"]}),
            ("edited body", lambda: skill.write_text(skill.read_text() + "Pooler body.\n"), {"pooler": ["support"], "email": ["support"]}),
        )
        with mock.patch.object(self.module, "skills_list", side_effect=AssertionError("scanned again")):
            for name, edit, expected in steps:
                with self.subTest(name):
                    edit()
                    self.assertIn(self.tick(), {"ready", "refreshed"})
                    for topic, shown in expected.items():
                        self.assertEqual(recommended(self.profile.turn(f"look at the {topic}")), shown, topic)

    def test_a_folder_below_references_stays_text_of_its_skill_whatever_it_holds(self) -> None:
        self.rank_by_embedding()
        inner = self.references / "inner"
        inner.mkdir()
        (inner / "SKILL.md").write_text("---\nname: inner\ndescription: Inner notes.\n---\nInner.\n")
        (inner / "notes.md").write_text("Inner notes.\n")
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(recommended(self.profile.turn("look at the deploy")), [])

        (inner / "notes.md").write_text("Deploy notes.\n")
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(recommended(self.profile.turn("look at the deploy")), ["support"])

    def test_a_text_that_vanishes_while_new_text_is_read_is_not_served(self) -> None:
        # Its folder looks the same again afterwards; only the folder's own metadata tells.
        self.rank_by_embedding()
        import tools.skills_tool as native

        read, transient = native._skill_reference_documents, self.references / "transient.md"
        calls = 0

        def during_first_read(*args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls > 1:
                return read(*args, **kwargs)
            transient.write_text("Deploy notes.\n")
            try:
                return read(*args, **kwargs)
            finally:
                transient.unlink()

        (self.references / "notes.md").write_text("Pooler notes.\n")
        with mock.patch.object(native, "_skill_reference_documents", during_first_read):
            self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(recommended(self.profile.turn("look at the deploy")), [])
        self.assertEqual(recommended(self.profile.turn("look at the pooler")), ["support"])

    def test_a_folder_that_comes_back_while_it_is_read_is_not_taken_for_removed(self) -> None:
        # Away during the walk, back but empty for the record, filled again once its skill was read.
        import tools.skills_tool as native

        self.rank_by_embedding()
        deep, away = self.references / "deep", Path(self.directory.name) / "away"
        skill = self.references.parent / "SKILL.md"
        edits: dict[str, Callable[[], object]] = {
            "text": lambda: (self.references / "notes.md").write_text("Pooler notes.\n"),
            "frontmatter": lambda: skill.write_text(skill.read_text().replace("description: S", "description: Edited s")),
        }
        for name, edit in edits.items():
            with self.subTest(name):
                deep.mkdir(exist_ok=True)
                (deep / "deploy.md").write_text("Deploy notes.\n")
                self.assertIn(self.tick(), {"ready", "refreshed"})
                record, read = self.module._record, native._skill_reference_documents

                def back_but_empty(manifest: object) -> object:
                    if away.exists():
                        deep.mkdir(exist_ok=True)
                    return record(manifest)

                def filled_after_read(*args: object, **kwargs: object) -> object:
                    found = read(*args, **kwargs)
                    if away.exists():
                        (away / "deploy.md").rename(deep / "deploy.md")
                        away.rmdir()
                    return found

                deep.rename(away)
                edit()
                with mock.patch.object(self.module, "_record", back_but_empty), \
                        mock.patch.object(native, "_skill_reference_documents", filled_after_read):
                    self.tick()
                self.tick()
                self.assertEqual(recommended(self.profile.turn("look at the deploy")), ["support"])

    def test_an_edit_can_cost_a_skill_its_name(self) -> None:
        # Native discovery accepts two copies of one skill and refuses two versions of it.
        copy = self.profile.home / "skills" / "archive" / "support"
        shutil.copytree(self.references.parent, copy)
        self.rank_by_embedding()
        self.assertEqual(recommended(self.profile.turn("look at the email")), ["support"])

        skill = self.references.parent / "SKILL.md"
        skill.write_text(skill.read_text() + "Another version.\n")
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(recommended(self.profile.turn("look at the email")), [])

    def test_a_link_and_the_folder_it_led_to_are_told_apart(self) -> None:
        # Native discovery reads a folder below references, and no folder that is a link.
        target, link = Path(self.directory.name) / "target", self.references / "sub"
        target.mkdir()
        (target / "deploy.md").write_text("Deploy notes.\n")
        link.symlink_to(target, target_is_directory=True)
        self.rank_by_embedding()
        self.assertEqual(recommended(self.profile.turn("look at the deploy")), [])
        skill = self.references.parent / "SKILL.md"

        def link_to_folder() -> None:
            link.unlink()
            target.rename(link)

        def folder_to_link() -> None:
            link.rename(target)
            link.symlink_to(target, target_is_directory=True)

        for swap, shown in ((link_to_folder, ["support"]), (folder_to_link, [])):
            with self.subTest(swap.__name__):
                swap()
                skill.write_text(skill.read_text() + "More.\n")
                self.assertIn(self.tick(), {"ready", "refreshed"})
                self.assertEqual(recommended(self.profile.turn("look at the deploy")), shown)

    def test_two_names_for_one_folder_both_follow_an_edit(self) -> None:
        # The folder is named support and its skill helpdesk. Another root has a skill named support,
        # and native discovery answers that name with the folder of the first root.
        skill, outside = self.references.parent / "SKILL.md", Path(self.directory.name) / "outside"
        skill.write_text(skill.read_text().replace("name: support", "name: helpdesk"))
        (outside / "support").mkdir(parents=True)
        (outside / "support" / "SKILL.md").write_text("---\nname: support\ndescription: Notes.\n---\nNotes.\n")
        (self.references / "deploy.md").write_text("Deploy notes.\n")
        self.profile.configure(EMBEDDING_ONLY, skills={"external_dirs": [str(outside)]})
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(set(recommended(self.profile.turn("look at the deploy"))), {"helpdesk", "support"})

        (self.references / "deploy.md").unlink()
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(recommended(self.profile.turn("look at the deploy")), [])

        skill.write_text(skill.read_text() + "Pooler notes.\n")
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(set(recommended(self.profile.turn("look at the pooler"))), {"helpdesk", "support"})

    def test_an_edit_can_win_a_skill_a_second_name(self) -> None:
        # support/ holds the skill helpdesk and answers to its folder's name too. A flat copy that
        # reads differently disputes that name, so nobody has it until both read the same.
        skill, outside = self.references.parent / "SKILL.md", Path(self.directory.name) / "outside"
        skill.write_text(skill.read_text().replace("name: support", "name: helpdesk"))
        flat = self.profile.home / "skills" / "support.md"
        flat.write_text(skill.read_text() + "Deploy notes.\n")
        (outside / "support").mkdir(parents=True)
        (outside / "support" / "SKILL.md").write_text("---\nname: support\ndescription: Notes.\n---\nNotes.\n")
        self.profile.configure(EMBEDDING_ONLY, skills={"external_dirs": [str(outside)]})
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(recommended(self.profile.turn("look at the email")), ["helpdesk"])

        skill.write_text(flat.read_text())
        self.assertIn(self.tick(), {"ready", "refreshed"})
        self.assertEqual(set(recommended(self.profile.turn("look at the deploy"))), {"helpdesk", "support"})

    def test_a_new_link_is_left_to_native_discovery(self) -> None:
        skill = self.references.parent
        notes = skill / "notes"
        notes.mkdir()
        (notes / "deploy.md").write_text("Deploy notes.\n")
        self.rank_by_embedding()

        def below() -> None:
            (self.references / "sub").symlink_to(notes, target_is_directory=True)

        def instead() -> None:
            shutil.rmtree(self.references)
            self.assertIn(self.tick(), {"ready", "refreshed"})
            self.references.symlink_to(notes, target_is_directory=True)

        for link in (below, instead):
            with self.subTest(link.__name__):
                link()
                with mock.patch.object(self.module, "skills_list", wraps=self.module.skills_list) as native:
                    self.assertIn(self.tick(), {"ready", "refreshed"})
                self.assertGreaterEqual(native.call_count, 1)

    def test_text_of_a_skill_that_is_disabled_while_it_is_read_goes_nowhere(self) -> None:
        import tools.skills_tool as native

        self.rank_by_embedding()
        read = native._skill_reference_documents

        def disabled_during_read(*args: object, **kwargs: object) -> object:
            self.profile.configure(EMBEDDING_ONLY, skills={"disabled": ["support"]})
            return read(*args, **kwargs)

        (self.references / "notes.md").write_text("Deploy notes, not yet indexed.\n")
        with mock.patch.object(native, "_skill_reference_documents", disabled_during_read):
            self.tick()
        self.tick()
        self.assertNotIn("not yet indexed", self.wire.bodies())
        self.assertEqual(recommended(self.profile.turn("look at the deploy")), [])

    def test_an_edit_that_changes_what_the_library_holds_is_scanned(self) -> None:
        self.rank_by_embedding()
        skills = self.profile.home / "skills"
        support, added = skills / "support" / "SKILL.md", skills / "extra" / "SKILL.md"

        def add_skill() -> None:
            added.parent.mkdir()
            added.write_text("---\nname: extra\ndescription: Deploy notes.\n---\nDeploy.\n")

        def replace_folder() -> None:  # what a skill_manage rollback does
            copy = added.parent.with_name("other.bak")
            shutil.copytree(skills / "other", copy)
            shutil.rmtree(skills / "other")
            copy.rename(skills / "other")

        steps: tuple[tuple[str, Callable[[], object], str, list[str]], ...] = (
            ("new skill", add_skill, "deploy", ["extra"]),
            ("new trigger", lambda: added.write_text(added.read_text().replace("---\nDeploy", "triggers: [ship it]\n---\nDeploy")), "ship it", ["extra"]),
            ("renamed folder", lambda: added.parent.rename(skills / "other"), "deploy", ["extra"]),
            ("replaced folder", replace_folder, "deploy", ["extra"]),
            ("new file beside the references", lambda: (skills / "other" / "example.md").write_text("Pooler.\n"), "pooler", []),
            ("edited file beside the references", lambda: (skills / "other" / "example.md").write_text("Pooler!\n"), "pooler", []),
            ("other rights", lambda: (skills / "other" / "SKILL.md").chmod(0o600), "deploy", ["extra"]),
            ("new name", lambda: support.write_text(support.read_text().replace("name: support", "name: helper")), "email", ["helper"]),
            ("removed skill", lambda: shutil.rmtree(skills / "other"), "deploy", []),
        )
        for name, edit, message, shown in steps:
            with self.subTest(name), mock.patch.object(self.module, "skills_list", wraps=self.module.skills_list) as native:
                edit()
                self.assertIn(self.tick(), {"ready", "refreshed"})
                self.assertGreaterEqual(native.call_count, 1)
                self.assertEqual(recommended(self.profile.turn(f"look at: {message}")), shown)

    def test_a_restart_catches_up_from_an_older_saved_discovery(self) -> None:
        # The saved file is large, so an update of a few texts does not rewrite it every time.
        self.rank_by_embedding()
        saved = self.profile.home / "cache" / "skills" / "discovery-v2.json"
        before = saved.read_bytes()
        (self.references / "notes.md").write_text("Pooler notes.\n")
        self.assertEqual(self.tick(), "refreshed")
        self.assertEqual(saved.read_bytes(), before)

        stop_plugins()
        with mock.patch("tools.skills_tool.skills_list", side_effect=AssertionError("scanned again")):
            self.profile.start()
        self.assertEqual(recommended(self.profile.turn("look at the pooler")), ["support"])

    def test_unreachable_entry_that_stays_broken_still_fails_loud(self) -> None:
        os.symlink(self.references / "missing.md", self.references / "dangling.md")
        self.edit_library()
        with self.assertLogs(self.logger, logging.WARNING) as logs:
            status = self.tick()
        self.assertEqual(status, "discovery_failed")
        self.assertIn("Skill reference file is unreachable", "\n".join(logs.output))
        self.assertIn("path=references/dangling.md", "\n".join(logs.output))


class SharedProcessTests(unittest.TestCase):
    def test_profiles_in_one_process_scan_one_at_a_time(self) -> None:
        # A gateway loads one copy of the plugin per profile. Parallel scans of the shared library
        # each took many times longer than one scan alone, so writes landed inside nearly all.
        with tempfile.TemporaryDirectory() as directory, provider_boundary(Wire()):
            try:
                profiles = [Profile(Path(directory), name, SKILLS, settings()) for name in ("first", "second")]
                for profile in profiles:
                    profile.start()
                modules = [profile.module() for profile in profiles]
                self.assertIsNot(modules[0], modules[1])

                guard = threading.Lock()
                active = peak = 0

                def counting(real: Callable[..., str]) -> Callable[..., str]:
                    def native(**kwargs: object) -> str:
                        nonlocal active, peak
                        with guard:
                            active += 1
                            peak = max(peak, active)
                        try:
                            time.sleep(0.3)
                            return real(**kwargs)
                        finally:
                            with guard:
                                active -= 1
                    return native

                statuses: dict[str, str] = {}
                start = threading.Barrier(len(profiles))

                def tick(profile: Profile) -> None:
                    with profile.active():
                        start.wait()
                        statuses[profile.home.name] = profile.worker().tick()

                for profile in profiles:
                    skill = profile.home / "skills" / "support" / "SKILL.md"
                    skill.write_text(skill.read_text().replace("description: Support", "description: Revised support"))
                with mock.patch.object(modules[0], "skills_list", counting(modules[0].skills_list)), \
                        mock.patch.object(modules[1], "skills_list", counting(modules[1].skills_list)):
                    threads = [threading.Thread(target=tick, args=(profile,)) for profile in profiles]
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join(30)

                self.assertEqual(peak, 1)
                self.assertEqual(set(statuses), {"first", "second"})
                self.assertTrue(set(statuses.values()) <= {"ready", "refreshed"}, statuses)
            finally:
                stop_plugins()


if __name__ == "__main__":
    unittest.main()
