"""Turns judge the current message in the context of the latest answer the human actually saw."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness import (
    JsonObject, Profile, Skill, Wire, by_skill, json_text, provider_boundary, recommended, section, settings,
    stop_plugins,
)

SKILLS = (
    Skill("gmail-thread-watch", "Watch an email thread and act on the reply.", "Watch the email thread for replies."),
    Skill("communicating-as-user", "Compose and send email as the user.", "Draft and send the email."),
    Skill("codex-pooler", "Diagnose codex-pooler errors.", "Read the pooler logs."),
    Skill("weather-report", "Report the weather.", "Fetch the weather forecast."),
    # Unrelated to any proposal, yet a bare "Approved" embeds against it above the retrieval floor.
    Skill("release-gate", "Approve release gates.", "Record the approval of a release gate."),
)
PROPOSAL = (
    "Draft email to a supplier: Please send the completed form. After their reply, "
    "I will complete our section. Approved to send?"
)
OPAQUE = "ArbitraryOpaqueCredential123456789"


def proposal_history(answer: str = PROPOSAL) -> list[JsonObject]:
    return [
        {"role": "user", "content": "Draft the supplier email"},
        {"role": "assistant", "content": answer},
    ]


def contextual(previous: str, message: str) -> str:
    """The query that names the task a reply continues."""
    return f"{previous}\n\n{message}"


BACKFILL = "[Recent channel messages]\nAlice: BACKFILL_SENTINEL lunch at noon?"


def gateway_message(text: str, *, sender: str | None = None, backfill: str | None = None) -> str:
    """*text* as the native gateway hands it to the agent: ``[sender] `` in a shared multi-user
    session, the channel backfill before ``[New message]`` when the event carries one."""
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run_inbound import GatewayInboundMixin
    from gateway.session import SessionSource

    class Gateway(GatewayInboundMixin):
        def __init__(self, config: GatewayConfig) -> None:
            self.config = config

    source = SessionSource(Platform.TELEGRAM, "chat", chat_type="group", user_name=sender)
    gateway = Gateway(GatewayConfig(group_sessions_per_user=sender is None))
    event = MessageEvent(text, source=source, channel_context=backfill)
    return gateway._prefix_inbound_sender_context(event, source, text)


class ApprovalContextTests(unittest.TestCase):
    def setUp(self) -> None:
        # The canonical host resets plugin managers before each test, not each class.
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.wire = Wire()
        self.boundary = provider_boundary(self.wire)
        self.boundary.__enter__()
        self.addCleanup(self.boundary.__exit__, None, None, None)
        self.addCleanup(stop_plugins)
        self.profile = Profile(Path(self.directory.name), "approval", SKILLS, settings())
        self.profile.start()
        self.wire.reset()
        self.wire.relevance.update({skill.name: 0.9 for skill in SKILLS})
        self.profile.configure(settings())

    def jev_state(self, index: int = 0) -> JsonObject:
        return section(self.wire.jevs[index], "state")

    def test_latest_visible_final_answer_reaches_both_jev_stages(self) -> None:
        from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY

        history: list[JsonObject] = [
            {"role": "user", "content": "What is the weather?"},
            {"role": "assistant", "content": "OLDER_FINAL_SENTINEL The weather is clear."},
            {"role": "user", "content": "Draft the supplier email"},
            {
                "role": "assistant", "content": "TOOL_COMMENTARY_SENTINEL checking the thread",
                "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "TOOL_OUTPUT_SENTINEL"},
            {
                "role": "assistant",
                "content": [
                    {"type": "reasoning", "text": "REASONING_PART_SENTINEL"},
                    {"type": "thinking", "thinking": "THINKING_PART_SENTINEL"},
                    {"type": "text", "text": f"<think>INLINE_THINK_SENTINEL</think>{PROPOSAL}"},
                ],
                "reasoning_content": "REASONING_FIELD_SENTINEL",
            },
            {"role": "assistant", "content": "FOREIGN_SESSION_SENTINEL", "session_id": "another-session"},
            {"role": "assistant", "content": "COMPACTION_SENTINEL summary", COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"role": "assistant", "content": "HIDDEN_NOTICE_SENTINEL", "display_kind": "hidden"},
            {"role": "assistant", "content": "SYNTHETIC_SENTINEL", "_kanban_stop_synthetic": True},
        ]
        self.wire.nouls.update({"gmail-thread-watch": 0.9, "communicating-as-user": 0.8})

        context = self.profile.turn("Approved", history=history)

        self.assertEqual((len(self.wire.sweeps), len(self.wire.jevs)), (1, 1))
        for state in (section(self.wire.sweeps[0], "state"), self.jev_state()):
            self.assertEqual((state["previous_assistant_message"], state["message"]), (PROPOSAL, "Approved"))
        for sentinel in (
            "OLDER_FINAL", "TOOL_COMMENTARY", "TOOL_OUTPUT", "REASONING_PART", "THINKING_PART", "INLINE_THINK",
            "REASONING_FIELD", "FOREIGN_SESSION", "COMPACTION", "HIDDEN_NOTICE", "SYNTHETIC",
        ):
            self.assertNotIn(sentinel, self.wire.bodies())
        # An approval names no task of its own: the answer it approves does.
        self.assertEqual(self.wire.embeddings, [[contextual(PROPOSAL, "Approved")]])
        self.assertEqual(recommended(context)[:2], ["gmail-thread-watch", "communicating-as-user"])

    def test_trivial_approval_retrieves_with_the_previous_answer(self) -> None:
        self.wire.nouls["gmail-thread-watch"] = 0.9

        context = self.profile.turn("Yes", history=proposal_history())

        self.assertEqual(self.wire.embeddings, [[contextual(PROPOSAL, "Yes")]])
        self.assertEqual([body["query"] for body in self.wire.reranks], [contextual(PROPOSAL, "Yes")])
        self.assertEqual(self.jev_state()["message"], "Yes")
        self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
        self.assertEqual(recommended(context), ["gmail-thread-watch"])

    def test_bare_approval_retrieves_the_task_its_previous_answer_proposes(self) -> None:
        # Parent labels approve-email-watch and approve-email-send. "Approved" alone scores on
        # release-gate, which no proposal mentions. Jev is down in the second round, so the index
        # and the reranker have to find the task themselves.
        for previous, skill in (
            (PROPOSAL, "gmail-thread-watch"),
            ("Here is the email draft to the supplier. Approved to send?", "communicating-as-user"),
        ):
            for jev_status in (200, 500):
                with self.subTest(skill=skill, jev_status=jev_status):
                    self.wire.reset()
                    self.wire.topical = True
                    self.wire.jev_status = jev_status
                    self.wire.relevance[skill] = 0.9
                    self.wire.nouls[skill] = 0.9

                    context = self.profile.turn("Approved", history=proposal_history(previous))

                    self.assertEqual(self.wire.embeddings, [[contextual(previous, "Approved")]])
                    self.assertEqual([body["query"] for body in self.wire.reranks], [contextual(previous, "Approved")])
                    self.assertEqual(recommended(context), [skill])

    def test_gateway_approval_is_judged_on_the_text_the_human_typed(self) -> None:
        for name, sender, backfill in (
            ("backfill", None, BACKFILL), ("shared-sender", "Bob", None), ("both", "Bob", BACKFILL),
        ):
            with self.subTest(name):
                self.wire.reset()
                self.wire.relevance["gmail-thread-watch"] = 0.9
                self.wire.nouls["gmail-thread-watch"] = 0.9
                history: list[JsonObject] = [
                    {"role": "user", "content": gateway_message("Draft the supplier email", sender=sender)},
                    {"role": "assistant", "content": PROPOSAL},
                ]
                message = gateway_message("Approved", sender=sender, backfill=backfill)

                context = self.profile.turn(message, history=history)

                self.assertEqual(self.wire.embeddings, [[contextual(PROPOSAL, "Approved")]])
                self.assertEqual([body["query"] for body in self.wire.reranks], [contextual(PROPOSAL, "Approved")])
                self.assertEqual(self.jev_state()["message"], "Approved")
                self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
                self.assertNotIn("BACKFILL_SENTINEL", self.wire.bodies())
                self.assertEqual(recommended(context), ["gmail-thread-watch"])

    def test_a_wrapped_skill_invocation_is_read_like_a_bare_one(self) -> None:
        # The gateway puts the sender and the channel backfill in front of the skill text, and a
        # channel can auto-load a skill in front of invoked ones.
        from types import SimpleNamespace

        from agent.skill_commands import build_skill_invocation_message, build_stacked_skill_invocation_message
        from gateway.run import GatewayRunner

        task = "check today's weather"
        self.wire.nouls.update({"weather-report": 0.9, "codex-pooler": 0.95, "gmail-thread-watch": 0.96, "release-gate": 0.97})
        for invoked in (["codex-pooler"], ["codex-pooler", "gmail-thread-watch"]):
            for name, sender, backfill, auto in (
                ("bare", None, None, False), ("sender", "Bob", None, False), ("backfill", None, BACKFILL, False),
                ("both", "Bob", BACKFILL, False), ("auto-loaded", None, None, True), ("everything", "Bob", BACKFILL, True),
            ):
                with self.subTest(name, invoked=len(invoked)), self.profile.active():
                    if len(invoked) == 1:
                        message = build_skill_invocation_message("/codex-pooler", task)
                    else:
                        [message, *_rest] = build_stacked_skill_invocation_message([f"/{skill}" for skill in invoked], task)
                    self.assertIn("Read the pooler logs.", message)
                    if auto:
                        event = SimpleNamespace(text=message)
                        GatewayRunner._hmwa_auto_load_skills(SimpleNamespace(), event, "release-gate", "chat", "session")
                        message = event.text
                    message = gateway_message(message, sender=sender, backfill=backfill)
                    carried = ["release-gate", *invoked] if auto else invoked
                    shown = [skill for skill in ("release-gate", "gmail-thread-watch", "weather-report") if skill not in carried]
                    later = [{"role": "user", "content": message}, {"role": "assistant", "content": "It rains."}]
                    self.wire.embeddings.clear()

                    self.assertEqual(recommended(self.profile.turn(message)), shown)
                    self.assertEqual(self.wire.embeddings, [[task]])
                    self.assertEqual((self.jev_state(-1)["message"], self.jev_state(-1)["already_loaded"]), (task, carried))
                    self.assertNotIn("BACKFILL_SENTINEL", self.wire.bodies())
                    self.assertEqual(recommended(self.profile.turn("and tomorrow?", history=later)), shown)

    def test_a_label_the_person_typed_stays_in_the_message(self) -> None:
        # It looks like the tag the gateway puts in front of a sender's message.
        message = "[codex-pooler] check tomorrow"
        self.wire.nouls["codex-pooler"] = 0.9

        context = self.profile.turn(message)

        self.assertIn("- codex-pooler (score 0.90, name, semantic)", context)
        self.assertEqual(self.jev_state()["message"], message)
        self.assertEqual(self.wire.embeddings, [[message]])

    def test_a_tagged_acknowledgement_asks_nothing_and_a_label_still_asks_for_its_skill(self) -> None:
        done = proposal_history("The report is complete. Nothing else remains.")
        for text in ("Thanks", "No"):
            with self.subTest(text):
                self.assertEqual(self.profile.turn(gateway_message(text, sender="Bob"), history=done), "")
                self.assertEqual(self.wire.bodies(), "[[], [], [], []]")

        self.wire.nouls["codex-pooler"] = 0.9
        self.assertEqual(recommended(self.profile.turn("[codex-pooler] thanks", history=done)), ["codex-pooler"])

    def test_trivial_message_without_a_previous_answer_is_skipped(self) -> None:
        context = self.profile.turn("Yes")

        self.assertEqual(context, "")
        self.assertEqual(self.wire.bodies(), "[[], [], [], []]")

    def test_new_topic_is_judged_against_the_answer_it_leaves(self) -> None:
        message = "Instead, diagnose the codex-pooler error"
        self.wire.nouls.update({"gmail-thread-watch": 0.1, "codex-pooler": 0.9})

        context = self.profile.turn(message, history=proposal_history())

        for state in (section(self.wire.sweeps[0], "state"), self.jev_state()):
            self.assertEqual((state["previous_assistant_message"], state["message"]), (PROPOSAL, message))
        self.assertEqual(recommended(context), ["codex-pooler"])

    def test_without_jev_a_new_topic_never_brings_back_the_task_it_leaves(self) -> None:
        # Only Jev can tell a reply from a change of topic. The proposal still names the email task,
        # so an index or a reranker that read it would recommend a task the human left. No indexed
        # skill covers the parser.
        message = "Instead, fix the parser tests"
        for rerank_enabled in (False, True):
            with self.subTest(rerank=rerank_enabled):
                self.wire.reset()
                self.wire.topical = True
                self.wire.relevance.update({skill.name: 0.9 for skill in SKILLS})
                self.wire.jev_status = 500
                self.profile.configure(settings(rerank={"enabled": rerank_enabled}))
                before = len(self.profile.receipts())

                context = self.profile.turn(message, history=proposal_history())

                self.assertEqual(context, "")
                self.assertEqual([body["query"] for body in self.wire.reranks], [message] if rerank_enabled else [])
                receipt = self.profile.receipts()[before]
                self.assertEqual(receipt["path"], "rerank" if rerank_enabled else "embedding")
                self.assertEqual(section(receipt, "retrieval")["query"], message)
                self.assertNotIn("recommended", {row["stage"] for row in by_skill(receipt).values()})

    def test_rejection_and_edit_are_judged_with_the_proposal_they_answer(self) -> None:
        # Parent labels reject-send and approval-edit.
        previous = "Here is the email draft. Approved to send?"
        for message, noul, shown in (
            ("Do not send it", 0.05, []), ("Remove the deadline and send it", 0.9, ["communicating-as-user"]),
        ):
            with self.subTest(message=message):
                self.wire.reset()
                self.wire.nouls["communicating-as-user"] = noul

                context = self.profile.turn(message, history=proposal_history(previous))

                self.assertEqual(self.jev_state()["previous_assistant_message"], previous)
                self.assertEqual(self.jev_state()["message"], message)
                self.assertEqual(recommended(context), shown)

    def test_acknowledgment_of_completed_work_asks_nothing(self) -> None:
        # Parent label ack-complete: "Thanks" approves no action, so no provider is consulted.
        context = self.profile.turn("Thanks", history=proposal_history("The report is complete. Nothing else remains."))

        self.assertEqual(context, "")
        self.assertEqual(self.wire.bodies(), "[[], [], [], []]")

    def test_previous_answer_reaches_jev_untrimmed(self) -> None:
        previous = "  Draft the email. Approved?\n\n"
        self.wire.nouls["communicating-as-user"] = 0.9

        self.profile.turn("Yes", history=proposal_history(previous))

        self.assertEqual(self.jev_state()["previous_assistant_message"], previous)
        self.assertEqual(self.wire.embeddings, [[contextual(previous, "Yes")]])

    def test_bare_bearer_credential_never_leaves_the_process(self) -> None:
        previous = f"Use Bearer {OPAQUE} for the email. Approved?"
        self.wire.nouls["communicating-as-user"] = 0.9
        before = len(self.profile.receipts())

        self.profile.turn("Yes", history=proposal_history(previous))

        self.assertNotIn(OPAQUE, self.wire.bodies())
        self.assertIn("for the email. Approved?", json_text(self.jev_state()["previous_assistant_message"]))
        self.assertNotIn(OPAQUE, json.dumps(self.profile.receipts()[before]))

    def test_standalone_skill_query_sends_no_previous_answer(self) -> None:
        self.profile.turn("Approved", history=proposal_history())
        self.wire.reset()
        self.wire.relevance.update({skill.name: 0.9 for skill in SKILLS})

        self.profile.skill_query("Approved")

        self.assertEqual(self.wire.embeddings, [["Approved"]])
        self.assertEqual(self.jev_state().get("previous_assistant_message"), "")
        self.assertEqual(self.jev_state()["message"], "Approved")
        self.assertNotIn(PROPOSAL, self.wire.bodies())


if __name__ == "__main__":
    unittest.main()
