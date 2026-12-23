"""Background review never writes a stable skill; foreground sessions still can."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness import Profile, Skill, Wire, provider_boundary, settings, stop_plugins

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

    def test_foreground_session_may_write_a_stable_skill(self) -> None:
        result = self.call([self.edit("coding-loop")], review=False)
        self.assertNotIn("stable skill", json.dumps(result))
        self.assertIn("Changed coding loop body.", self.body("coding-loop"))

    def test_invalid_list_protects_nothing_and_never_raises(self) -> None:
        self.profile.configure({**self.settings, "stable_skills": "coding-loop"})
        self.review_reads("deploy-notes")
        result = self.call([self.edit("deploy-notes")], review=True)
        self.assertNotIn("stable skill", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
