"""Turns judge the current message in the context of the latest answer the human actually saw."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness import (
    JsonObject, Profile, Skill, Wire, by_skill, json_list, json_object, json_text, provider_boundary, recommended,
    section, settings, stop_plugins,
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

    def test_latest_visible_final_answer_reaches_jev_state_and_inspect(self) -> None:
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

        self.assertEqual(len(self.wire.jevs), 1)
        self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
        self.assertEqual(self.jev_state()["message"], "Approved")
        for question in section(self.wire.jevs[0], "questions").values():
            instructions = section(json_object(question), "instructions")
            self.assertIn("previous_assistant_message", json_list(instructions["inspect"]))
        for sentinel in (
            "OLDER_FINAL", "TOOL_COMMENTARY", "TOOL_OUTPUT", "REASONING_PART", "THINKING_PART", "INLINE_THINK",
            "REASONING_FIELD", "FOREIGN_SESSION", "COMPACTION", "HIDDEN_NOTICE", "SYNTHETIC",
        ):
            self.assertNotIn(sentinel, self.wire.bodies())
        # An approval names no task of its own: the answer it approves is the retrieval query.
        self.assertEqual(self.wire.embeddings, [[f"{PROPOSAL}\nApproved"]])
        self.assertEqual(recommended(context)[:2], ["gmail-thread-watch", "communicating-as-user"])

    def test_trivial_approval_retrieves_with_the_previous_answer(self) -> None:
        self.wire.nouls["gmail-thread-watch"] = 0.9

        context = self.profile.turn("Yes", history=proposal_history())

        contextual = f"{PROPOSAL}\nYes"
        self.assertEqual(self.wire.embeddings, [[contextual]])
        self.assertEqual([body["query"] for body in self.wire.reranks], [contextual])
        self.assertEqual(self.jev_state()["message"], "Yes")
        self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
        self.assertEqual(recommended(context), ["gmail-thread-watch"])

    def test_bare_approval_retrieves_the_task_its_previous_answer_proposes(self) -> None:
        # Parent labels approve-email-watch and approve-email-send.
        for previous, skill in (
            (PROPOSAL, "gmail-thread-watch"),
            ("Here is the email draft to the supplier. Approved to send?", "communicating-as-user"),
        ):
            with self.subTest(skill=skill):
                self.wire.reset()
                self.wire.topical = True
                self.wire.relevance[skill] = 0.9
                self.wire.nouls[skill] = 0.9

                context = self.profile.turn("Approved", history=proposal_history(previous))

                contextual = f"{previous}\nApproved"
                self.assertEqual(self.wire.embeddings, [[contextual]])
                self.assertEqual([body["query"] for body in self.wire.reranks], [contextual])
                self.assertEqual(self.jev_state()["message"], "Approved")
                self.assertEqual(self.jev_state()["previous_assistant_message"], previous)
                self.assertEqual(recommended(context), [skill])

    def test_approval_is_contextual_whatever_an_unrelated_skill_scores_on_it(self) -> None:
        # "Approved" alone clears the retrieval floor on release-gate, which the proposal never mentions.
        self.wire.topical = True
        self.wire.relevance["gmail-thread-watch"] = 0.9
        self.wire.nouls["gmail-thread-watch"] = 0.9
        before = len(self.profile.receipts())

        context = self.profile.turn("Approved", history=proposal_history())

        self.assertEqual(self.wire.embeddings, [[f"{PROPOSAL}\nApproved"]])
        self.assertEqual([body["query"] for body in self.wire.reranks], [f"{PROPOSAL}\nApproved"])
        self.assertEqual(recommended(context), ["gmail-thread-watch"])
        receipt = self.profile.receipts()[before]
        self.assertEqual(section(receipt, "retrieval")["source"], "contextual")
        self.assertEqual(by_skill(receipt)["release-gate"]["stage"], "jev_floor")

    def test_gateway_approval_is_judged_on_the_text_the_human_typed(self) -> None:
        contextual = f"{PROPOSAL}\nApproved"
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
                before = len(self.profile.receipts())

                context = self.profile.turn(message, history=history)

                self.assertEqual(self.wire.embeddings, [[contextual]])
                self.assertEqual([body["query"] for body in self.wire.reranks], [contextual])
                self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
                self.assertNotIn("BACKFILL_SENTINEL", self.wire.bodies())
                self.assertEqual(section(self.profile.receipts()[before], "retrieval")["source"], "contextual")
                self.assertEqual(recommended(context), ["gmail-thread-watch"])

    def test_shared_query_is_validated_against_the_gateway_message_unchanged(self) -> None:
        from agent.retrieval_query import RetrievalQuery

        message = gateway_message("Approved", sender="Bob", backfill=BACKFILL)
        for original, embedded in ((message, "watch the supplier email reply"), ("Approved", f"{PROPOSAL}\nApproved")):
            with self.subTest(original=original):
                self.wire.reset()
                shared = RetrievalQuery("session", "turn", 2, original, "watch the supplier email reply", "expanded")

                self.profile.turn(message, history=proposal_history(), retrieval_query=shared)

                self.assertEqual(self.wire.embeddings, [[embedded]])

    def test_trivial_message_without_a_previous_answer_is_skipped(self) -> None:
        context = self.profile.turn("Yes")

        self.assertEqual(context, "")
        self.assertEqual(self.wire.bodies(), "[[], [], []]")

    def test_valid_shared_query_serves_a_trivial_approval(self) -> None:
        from agent.retrieval_query import RetrievalQuery

        self.wire.nouls["gmail-thread-watch"] = 0.9
        shared = RetrievalQuery("session", "turn", 2, "Yes", "watch the supplier email reply", "expanded")

        context = self.profile.turn("Yes", history=proposal_history(), retrieval_query=shared)

        self.assertEqual(self.wire.embeddings, [["watch the supplier email reply"]])
        self.assertEqual(self.jev_state()["conversation_topic"], "watch the supplier email reply")
        self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
        self.assertEqual(recommended(context), ["gmail-thread-watch"])

    def test_new_topic_retrieves_on_the_current_message_only(self) -> None:
        message = "Instead, diagnose the codex-pooler error"
        self.wire.nouls.update({"gmail-thread-watch": 0.1, "codex-pooler": 0.9})

        context = self.profile.turn(message, history=proposal_history())

        self.assertEqual(self.wire.embeddings, [[message]])
        self.assertEqual([body["query"] for body in self.wire.reranks], [message])
        self.assertEqual(self.jev_state()["previous_assistant_message"], PROPOSAL)
        self.assertEqual(recommended(context), ["codex-pooler"])

    def test_new_topic_below_the_retrieval_floor_never_retrieves_the_previous_task(self) -> None:
        # No indexed skill covers the parser, so the message clears no floor on its own text. The
        # proposal still names the email task; serving it would recommend a task the human left.
        message = "Instead, fix the parser tests"
        for rerank_enabled, jev_status in ((False, 200), (True, 200), (True, 500)):
            with self.subTest(rerank=rerank_enabled, jev_status=jev_status):
                self.wire.reset()
                self.wire.topical = True
                self.wire.relevance.update({skill.name: 0.9 for skill in SKILLS})
                self.wire.nouls.update({skill.name: 0.9 for skill in SKILLS})
                self.wire.jev_status = jev_status
                self.profile.configure(settings(rerank={"enabled": rerank_enabled}))
                before = len(self.profile.receipts())

                context = self.profile.turn(message, history=proposal_history())

                self.assertEqual(self.wire.embeddings, [[message]])
                self.assertEqual([body["query"] for body in self.wire.reranks], [message] if rerank_enabled else [])
                self.assertEqual(context, "")
                # Jev still reads the proposal; retrieval and reranking never do.
                self.assertNotIn(PROPOSAL, json.dumps([self.wire.embeddings, self.wire.reranks]))
                receipt = self.profile.receipts()[before]
                self.assertEqual(section(receipt, "retrieval")["query"], message)
                self.assertEqual(section(receipt, "retrieval")["source"], "message")
                self.assertNotIn("recommended", {row["stage"] for row in by_skill(receipt).values()})

    def test_rejection_and_edit_retrieve_on_the_current_message_with_the_previous_answer_for_jev(self) -> None:
        # Parent labels reject-send and approval-edit: the current message is authoritative for
        # retrieval and Jev reads the proposal it answers.
        previous = "Here is the email draft. Approved to send?"
        for message in ("Do not send it", "Remove the deadline and send it"):
            with self.subTest(message=message):
                self.wire.reset()
                self.wire.relevance.update({skill.name: 0.9 for skill in SKILLS})
                self.wire.nouls.update({skill.name: 0.05 for skill in SKILLS})

                context = self.profile.turn(message, history=proposal_history(previous))

                self.assertEqual(self.wire.embeddings, [[message]])
                self.assertEqual(len(self.wire.jevs), 1)
                self.assertEqual(self.jev_state()["previous_assistant_message"], previous)
                self.assertEqual(self.jev_state()["message"], message)
                self.assertEqual(context, "")

    def test_acknowledgment_of_completed_work_asks_nothing(self) -> None:
        # Parent label ack-complete: "Thanks" approves no action, so no provider is consulted.
        context = self.profile.turn("Thanks", history=proposal_history("The report is complete. Nothing else remains."))

        self.assertEqual(context, "")
        self.assertEqual(self.wire.bodies(), "[[], [], []]")

    def test_previous_answer_reaches_jev_untrimmed(self) -> None:
        previous = "  Draft the email. Approved?\n\n"
        self.wire.nouls["communicating-as-user"] = 0.9

        self.profile.turn("Yes", history=proposal_history(previous))

        self.assertEqual(self.jev_state()["previous_assistant_message"], previous)
        self.assertEqual(self.wire.embeddings, [[f"{previous}\nYes"]])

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
