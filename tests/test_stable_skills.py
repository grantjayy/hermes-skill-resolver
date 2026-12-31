"""No session writes a stable skill with its own tools; other skills and files stay writable."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from harness import PLUGIN_ID, Profile, Skill, Wire, provider_boundary, settings, stop_plugins

SKILLS = (
    Skill("coding-loop", "Run the coding loop.", "Original coding loop body."),
    Skill("deploy-notes", "Deploy notes.", "Original deploy body."),
)


class StableSkillGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        boundary = provider_boundary(Wire())
        boundary.__enter__()
        self.addCleanup(boundary.__exit__, None, None, None)
        self.addCleanup(stop_plugins)
        self.settings = {**settings(), "stable_skills": ["coding-loop"]}
        self.profile = Profile(Path(self.directory.name), "stable", SKILLS, self.settings)
        self.profile.start()

    def call(self, operations: list[dict[str, object]], *, review: bool) -> dict[str, object]:
        """One real skill_manage dispatch through native hooks, as the review fork or a foreground turn."""
        from model_tools import handle_function_call
        from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

        with self.profile.active():
            token = set_current_write_origin(BACKGROUND_REVIEW if review else "foreground")
            try:
                return json.loads(handle_function_call("skill_manage", {"operations": operations}, task_id="t"))
            finally:
                reset_current_write_origin(token)

    def call_as_agent_loop(self, args: dict[str, object]) -> dict[str, object]:
        """A review write the way the agent loop runs it: pre_tool_call sees the model's arguments
        before coercion, then the tool runs on the coerced copy with the hook already fired."""
        from hermes_cli.plugins import _dispatch_pre_tool_call_hooks
        from model_tools import handle_function_call
        from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

        with self.profile.active():
            token = set_current_write_origin(BACKGROUND_REVIEW)
            try:
                block, _ = _dispatch_pre_tool_call_hooks("skill_manage", args, task_id="t")
                if block is not None:
                    return {"error": block}
                return json.loads(handle_function_call(
                    "skill_manage", args, task_id="t", skip_pre_tool_call_hook=True))
            finally:
                reset_current_write_origin(token)

    def test_review_write_in_an_uncoerced_shape_is_refused(self) -> None:
        # A review once sent operations in a shape the tool coerces into a list. The hook saw the raw
        # shape, read no skill name, and let a write to a stable skill through.
        for label, operations in (
            ("JSON string", json.dumps([self.edit("coding-loop")])),
            ("bare object", self.edit("coding-loop")),
            ("list of JSON strings", [json.dumps(self.edit("coding-loop"))]),
        ):
            with self.subTest(label):
                self.review_reads("coding-loop")
                result = self.call_as_agent_loop({"operations": operations})
                self.assertIn("stable skill(s) coding-loop", json.dumps(result))
                self.assertIn("Original coding loop body.", self.body("coding-loop"))

    def test_review_write_in_an_uncoerced_shape_still_reaches_a_non_stable_skill(self) -> None:
        self.review_reads("deploy-notes")
        result = self.call_as_agent_loop({"operations": json.dumps([self.edit("deploy-notes")])})
        self.assertNotIn("stable skill", json.dumps(result))
        self.assertIn("Changed deploy body.", self.body("deploy-notes"))

    def test_review_write_with_no_readable_skill_name_is_refused(self) -> None:
        result = self.call_as_agent_loop({"operations": "patch coding-loop"})
        self.assertIn("no skill name could be read", json.dumps(result))
        self.assertIn("Original coding loop body.", self.body("coding-loop"))

    def review_reads(self, *names: str) -> None:
        """Satisfy native read-before-write, as the review fork must, so only the hook can refuse."""
        from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin
        from tools.skills_tool import skill_view

        with self.profile.active():
            token = set_current_write_origin(BACKGROUND_REVIEW)
            try:
                for name in names:
                    skill_view(name)
            finally:
                reset_current_write_origin(token)

    def body(self, name: str) -> str:
        return (self.profile.home / "skills" / name / "SKILL.md").read_text()

    def edit(self, name: str) -> dict[str, object]:
        return {"action": "patch", "name": name, "old_string": "Original", "new_string": "Changed"}

    def test_review_write_to_stable_skill_is_refused_and_file_is_unchanged(self) -> None:
        self.review_reads("coding-loop")
        result = self.call([self.edit("coding-loop")], review=True)
        self.assertIn("stable skill(s) coding-loop", json.dumps(result))
        self.assertIn("Original coding loop body.", self.body("coding-loop"))
        # Sending the refused lesson to a neighbouring skill grows that skill instead.
        self.assertIn("Do not save the lesson in another skill", json.dumps(result))

    def test_batch_naming_a_stable_skill_is_refused_as_a_whole(self) -> None:
        self.review_reads("deploy-notes", "coding-loop")
        result = self.call([self.edit("deploy-notes"), self.edit("coding-loop")], review=True)
        self.assertIn("stable skill(s) coding-loop", json.dumps(result))
        self.assertIn("Original deploy body.", self.body("deploy-notes"))

    def test_review_may_write_a_non_stable_skill(self) -> None:
        self.review_reads("deploy-notes")
        result = self.call([self.edit("deploy-notes")], review=True)
        self.assertNotIn("stable skill", json.dumps(result))
        self.assertIn("Changed deploy body.", self.body("deploy-notes"))

    def call_from(self, source: str, tool: str, args: dict[str, object]) -> str:
        """One foreground tool call from a session whose stored row has *source*."""
        from model_tools import handle_function_call
        from persistence.core.context import ProfileScope
        from persistence_assembly import open_persistence

        with self.profile.active():
            with open_persistence(ProfileScope(profile_dir=self.profile.home, name="stable")) as store:
                if store.sessions.get(f"s-{source}") is None:
                    store.sessions.create_exclusive(f"s-{source}", source=source)
            return handle_function_call(tool, args, task_id="t", session_id=f"s-{source}")

    def test_no_session_writes_a_stable_skill(self) -> None:
        for source in ("discord", "local", "cli", "kanban", "oneshot", "subagent", "tool", "cron"):
            with self.subTest(source):
                result = self.call_from(source, "skill_manage", {"operations": [self.edit("coding-loop")]})
                self.assertIn("stable skill(s) coding-loop", result)
                self.assertIn("edit_policy", result)
                self.assertIn("Original coding loop body.", self.body("coding-loop"))

    def test_a_session_writes_other_skills_and_files(self) -> None:
        self.call_from("local", "skill_manage", {"operations": [self.edit("deploy-notes")]})
        self.assertIn("Changed deploy body.", self.body("deploy-notes"))
        notes = Path(self.directory.name) / "run" / "coding-loop" / "notes.md"
        support = self.profile.home / "skills" / "deploy-notes" / "references" / "coding-loop" / "example.md"
        for path in (notes, support):
            with self.subTest(path.parent.parent.name):
                self.assertNotIn("stable skill", self.call_from("local", "write_file", {"path": str(path), "content": "x"}))
                self.assertEqual(path.read_text().strip(), "x")

    def test_every_copy_of_a_stable_skill_is_protected(self) -> None:
        for folder in ("a", "z"):
            copy = self.profile.home / "skills" / folder / "coding-loop"
            copy.mkdir(parents=True)
            (copy / "SKILL.md").write_text(self.body("coding-loop"))
        for path in sorted((self.profile.home / "skills").rglob("coding-loop/SKILL.md")):
            with self.subTest(path.parent.parent.name):
                args = {"path": str(path), "old_string": "Original", "new_string": "Changed"}
                self.assertIn("stable skill(s) coding-loop", self.call_from("local", "patch", args))
                self.assertIn("Original coding loop body.", path.read_text())

    def test_the_displayed_name_reaches_no_stable_skill(self) -> None:
        path = self.profile.home / "skills" / "coding-loop" / "SKILL.md"
        path.write_text(path.read_text().replace("name: coding-loop", "name: coding-loop-guide"))
        result = self.call_from("local", "skill_manage", {"operations": [self.edit("coding-loop-guide")]})
        self.assertIn("stable skill(s) coding-loop-guide", result)
        self.assertIn("Original coding loop body.", self.body("coding-loop"))

    def test_a_folder_name_wins_over_the_displayed_name_of_a_stable_skill(self) -> None:
        path = self.profile.home / "skills" / "coding-loop" / "SKILL.md"
        path.write_text(path.read_text().replace("name: coding-loop", "name: deploy-notes"))
        result = self.call_from("local", "skill_manage", {"operations": [self.edit("deploy-notes")]})
        self.assertNotIn("stable skill", result)
        self.assertIn("Changed deploy body.", self.body("deploy-notes"))

    def test_a_slow_check_refuses_its_own_write_and_no_other_tool(self) -> None:
        # Hermes blocks every tool of every session for a minute after a hook that overran its limit.
        import tools.skill_manager_tool as manager

        self.profile.configure(self.settings, plugins={
            "enabled": [PLUGIN_ID], "entries": {PLUGIN_ID: {"settings": self.settings}}, "hook_callback_timeout": 3,
        })
        walk, release = manager._iter_skill_dirs, threading.Event()
        self.addCleanup(release.set)

        def slow_walk(root: Path):
            release.wait(60)
            return walk(root)

        edit = {"operations": [self.edit("deploy-notes")]}
        with mock.patch.object(manager, "_iter_skill_dirs", slow_walk):
            refused = self.call_from("local", "skill_manage", edit)
            other = self.call_from("discord", "read_file", {"path": str(self.profile.home / "config.yaml")})
        self.assertIn("Nothing was written", refused)
        self.assertIn("Original deploy body.", self.body("deploy-notes"))
        self.assertIn("hook_callback_timeout", other)
        release.set()
        self.call_from("local", "skill_manage", edit)
        self.assertIn("Changed deploy body.", self.body("deploy-notes"))

    def test_file_tools_reach_no_stable_skill(self) -> None:
        path = self.profile.home / "skills" / "coding-loop" / "SKILL.md"
        link = Path(self.directory.name) / "link"
        link.symlink_to(path.parent)
        patch = f"*** Begin Patch\n*** Update File: {path}\n@@\n-Original coding loop body.\n+Changed.\n*** End Patch"
        for label, tool, args in (
            ("write", "write_file", {"path": str(path), "content": "x"}),
            ("new reference", "write_file", {"path": str(path.parent / "references" / "n.md"), "content": "x"}),
            ("through a link", "write_file", {"path": str(link / "SKILL.md"), "content": "x"}),
            ("replace", "patch", {"path": str(path), "old_string": "Original", "new_string": "Changed"}),
            ("patch body", "patch", {"mode": "patch", "patch": patch}),
            ("patch header with two spaces", "patch", {"patch": patch.replace("*** Update", "***  Update")}),
            ("patch header without a space", "patch", {"patch": patch.replace("*** Update", "***Update")}),
            ("move out", "patch", {"patch": f"*** Begin Patch\n*** Move File: {path} -> {path.parent.parent}/x.md\n*** End Patch"}),
        ):
            with self.subTest(label):
                self.assertIn("stable skill(s) coding-loop", self.call_from("local", tool, args))
        self.assertIn("Original coding loop body.", self.body("coding-loop"))

    def test_invalid_list_protects_nothing_and_never_raises(self) -> None:
        self.profile.configure({**self.settings, "stable_skills": "coding-loop"})
        self.review_reads("deploy-notes")
        result = self.call([self.edit("deploy-notes")], review=True)
        self.assertNotIn("stable skill", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
