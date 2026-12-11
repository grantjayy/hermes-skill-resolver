"""A skill write that moves files while discovery walks the library is a race, not a broken library."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from unittest import mock

from harness import Profile, Skill, Wire, provider_boundary, settings, stop_plugins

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
        """A real edit, so the next tick cannot reuse the published candidate set."""
        (self.references / "notes.md").write_text("# Notes\n\nSupport email notes, revised.\n")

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
                    skill.write_text(skill.read_text() + "Revised.\n")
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
