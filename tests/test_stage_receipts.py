"""Every turn leaves one private, redacted receipt of where each skill left the pipeline."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path

from harness import (
    JEV_KEY, VOYAGE_KEY, Json, JsonObject, Profile, Skill, Wire, by_skill, close, json_list, json_number,
    json_object, json_text, provider_boundary, recommended, section, settings, stop_plugins,
)

EMAIL = ("alpha", "bravo", "charlie", "delta", "echo", "offline")
SKILLS = (
    *(Skill(name, f"{name.title()} handles email.", f"{name} PASSAGE_SENTINEL email notes.") for name in EMAIL),
    Skill("guarded", "Guarded email skill.", "Guarded email body.", "anti_triggers: [skip-guard]\n"),
    Skill("loaded-notes", "Loaded email notes.", "Loaded email body."),
    Skill("far", "Weather notes.", "Weather body."),
    Skill("forecast", "Weather forecasts.", "Forecast weather body.", "triggers: [forecast-tool]\n"),
    Skill("setup", "Weather station installs.", "Station weather body."),
)
MESSAGE = "check the email skip-guard"
# One scenario reaches every exclusion stage: Jev asks about the top five reranked skills, two
# semantic rows fit, and pool_size admits exactly the six eligible email documents.
STAGE_SETTINGS = settings(
    semantic={"top_k": 2}, rerank={"pool_size": 6}, jev={"candidates": 5},
)
RELEVANCE = {"offline": 0.95, "alpha": 0.9, "bravo": 0.8, "delta": 0.7, "echo": 0.45, "charlie": 0.3}
NOULS = {"offline": 0.95, "alpha": 0.9, "bravo": 0.85, "delta": 0.2, "echo": 0.9, "charlie": 0.9}
LOADED_HISTORY: list[JsonObject] = [
    {"role": "user", "content": "Load the notes"},
    {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "view-1", "type": "function", "function": {"name": "skill_view", "arguments": "{}"}}],
    },
    {
        "role": "tool", "tool_call_id": "view-1",
        "content": json.dumps({"success": True, "name": "loaded-notes", "content": "Loaded email body."}),
    },
    {"role": "assistant", "content": "The notes are loaded."},
]
OPAQUE = "ArbitraryOpaqueCredential123456789"
TOKEN = "ghp_" + "Fx7Kq2Lm9Pz4Rt8Vw3Yb6Nc1Hd5Js0Ga2Ue4"


def stages(receipt: JsonObject) -> dict[str, Json]:
    return {name: row["stage"] for name, row in by_skill(receipt).items()}


class StageReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        # The canonical host resets plugin managers before each test, not each class.
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.wire = Wire()
        self.boundary = provider_boundary(self.wire)
        self.boundary.__enter__()
        self.addCleanup(self.boundary.__exit__, None, None, None)
        self.addCleanup(stop_plugins)
        self.profile = Profile(Path(self.directory.name), "receipts", SKILLS, STAGE_SETTINGS)
        self.profile.start()
        self.wire.reset()
        self.wire.relevance.update(RELEVANCE)
        self.wire.nouls.update(NOULS)
        # Disabled after the snapshot was published: only the turn's native eligibility drops it.
        self.profile.configure(STAGE_SETTINGS, skills={"disabled": ["offline"]})

    def latest_receipt(self, before: int) -> JsonObject:
        receipts = self.profile.receipts()
        self.assertEqual(len(receipts), before + 1)
        return receipts[-1]

    def test_receipt_records_every_skill_stage_and_the_exact_jev_exchange(self) -> None:
        before = len(self.profile.receipts())

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY, session_id="stage", turn_id="t-1")

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["session_id"], receipt["turn_id"]), ("stage", "t-1"))
        self.assertEqual(receipt["message"], MESSAGE)
        self.assertEqual(receipt["previous_assistant_message"], "The notes are loaded.")
        self.assertEqual((receipt["path"], receipt["fallback"], receipt["failure"]), ("jev", None, None))
        rows = by_skill(receipt)
        self.assertEqual(
            stages(receipt),
            {
                "alpha": "recommended", "offline": "disabled", "bravo": "top_k", "delta": "jev_floor",
                "echo": "rerank_floor", "charlie": "jev_candidates", "far": "pool", "guarded": "anti",
                "loaded-notes": "loaded", "forecast": "pool", "setup": "pool",
            },
        )
        for name in EMAIL:
            self.assertTrue(close(rows[name]["retrieval_score"], 1.0), name)
            self.assertEqual(rows[name]["retrieval_document"], "")
            self.assertTrue(close(rows[name]["rerank_score"], RELEVANCE[name]), name)
            self.assertEqual(rows[name]["rerank_document"], "")
        for name in ("offline", "alpha", "bravo", "delta", "echo"):
            self.assertTrue(close(rows[name]["jev_noul"], NOULS[name]), name)
        self.assertIsNone(rows["charlie"]["jev_noul"])
        self.assertTrue(close(rows["far"]["retrieval_score"], 0.0))
        self.assertIsNone(rows["far"]["rerank_score"])
        for name in ("guarded", "loaded-notes"):
            self.assertIsNone(rows[name]["rerank_score"])
            self.assertIsNone(rows[name]["jev_noul"])

        retrieval, rerank, jev = (section(receipt, name) for name in ("retrieval", "rerank", "jev"))
        self.assertEqual(
            (retrieval["status"], retrieval["state"], retrieval["source"], retrieval["query"], retrieval["model"]),
            ("ok", "absent", "message", MESSAGE, "voyage-4-large"),
        )
        self.assertEqual((retrieval["min_score"], retrieval["top_k"], retrieval["error"]), (0.72, 2, None))
        self.assertEqual(
            {key: rerank[key] for key in ("status", "model", "pool_size", "pool", "min_score", "doc_chars", "timeout")},
            {"status": "ok", "model": "rerank-2.5", "pool_size": 6, "pool": 6, "min_score": 0.5,
             "doc_chars": 20000, "timeout": 4.0},
        )
        self.assertEqual(
            {key: jev[key] for key in ("status", "model", "candidates", "min_score", "doc_chars", "timeout")},
            {"status": "ok", "model": "jev-1.13.0", "candidates": 5, "min_score": 0.4, "doc_chars": 1000,
             "timeout": 2.0},
        )
        self.assertEqual(jev["request"], self.wire.jevs[0])
        self.assertEqual(jev["response"], self.wire.jev_replies[0])
        self.assertEqual((jev["http_status"], jev["attempts"], jev["error"]), (200, 1, None))
        self.assertEqual(jev["usage"], {"input_tokens": 17, "output_tokens": 3})
        self.assertIsNone(jev["cost"])
        self.assertTrue(json_text(jev["revision"]))
        for timing in (receipt["ms"], retrieval["ms"], rerank["ms"], jev["ms"]):
            self.assertIsInstance(timing, float)
            self.assertGreaterEqual(json_number(timing), 0.0)

    def test_receipt_records_the_exact_rerank_exchange(self) -> None:
        before = len(self.profile.receipts())

        self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        rerank = section(self.latest_receipt(before), "rerank")
        self.assertEqual(rerank["request"], self.wire.reranks[0])
        self.assertIn("PASSAGE_SENTINEL", json.dumps(rerank["request"]))
        self.assertEqual(rerank["response"], self.wire.rerank_replies[0])
        self.assertEqual((rerank["http_status"], rerank["attempts"], rerank["error"]), (200, 1, None))

    def test_rerank_failure_receipt_records_the_embedding_fallback_and_the_failed_exchange(self) -> None:
        before = len(self.profile.receipts())
        self.wire.rerank_status = 500

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha", "bravo"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["path"], receipt["fallback"]), ("embedding", "rerank_failed"))
        rerank, jev = section(receipt, "rerank"), section(receipt, "jev")
        self.assertEqual((rerank["status"], jev["status"]), ("failed", "skipped"))
        self.assertEqual(rerank["request"], self.wire.reranks[0])
        self.assertEqual(rerank["response"], {"error": "fixture"})
        self.assertEqual((rerank["http_status"], rerank["attempts"], rerank["error"]), (500, 1, "HTTPStatusError"))
        self.assertIsNone(jev["request"])
        rows = by_skill(receipt)
        self.assertEqual(
            stages(receipt),
            {
                "alpha": "recommended", "bravo": "recommended", "charlie": "top_k", "delta": "top_k",
                "echo": "top_k", "offline": "top_k", "far": "retrieval_floor", "guarded": "anti",
                "loaded-notes": "loaded", "forecast": "retrieval_floor", "setup": "retrieval_floor",
            },
        )
        self.assertTrue(all(row["rerank_score"] is None and row["jev_noul"] is None for row in rows.values()))

    def test_rerank_off_receipt_records_the_embedding_path(self) -> None:
        before = len(self.profile.receipts())
        self.profile.configure(
            settings(semantic={"top_k": 2}, rerank={"enabled": False}, jev={"enabled": False}),
            skills={"disabled": ["offline"]},
        )

        self.profile.turn(MESSAGE)

        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["path"], receipt["fallback"]), ("embedding", None))
        rerank, jev = section(receipt, "rerank"), section(receipt, "jev")
        self.assertEqual((rerank["status"], jev["status"]), ("off", "off"))
        self.assertEqual((rerank["request"], rerank["attempts"]), (None, 0))
        self.assertEqual(self.wire.reranks, [])
        self.assertEqual(by_skill(receipt)["far"]["stage"], "retrieval_floor")
        self.assertEqual(by_skill(receipt)["loaded-notes"]["stage"], "top_k")

    def test_jev_failure_receipt_records_the_rerank_fallback_and_unknown_usage(self) -> None:
        before = len(self.profile.receipts())
        self.wire.jev_status = 500

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["path"], receipt["fallback"]), ("rerank", "jev_failed"))
        jev = section(receipt, "jev")
        self.assertEqual(jev["status"], "failed")
        self.assertEqual(jev["request"], self.wire.jevs[0])
        self.assertEqual(jev["response"], {"error": "fixture"})
        self.assertEqual((jev["http_status"], jev["attempts"], jev["error"]), (500, 1, "HTTPStatusError"))
        self.assertIsNone(jev["usage"])
        self.assertIsNone(jev["cost"])
        rows = by_skill(receipt)
        self.assertEqual(
            {name: rows[name]["stage"] for name in ("offline", "alpha", "bravo", "delta", "echo", "charlie")},
            {"offline": "disabled", "alpha": "recommended", "bravo": "top_k", "delta": "top_k",
             "echo": "rerank_floor", "charlie": "rerank_floor"},
        )
        self.assertTrue(all(row["jev_noul"] is None for row in rows.values()))

    def test_retrieval_failure_leaves_a_receipt_and_no_recommendation(self) -> None:
        before = len(self.profile.receipts())
        self.wire.embedding_status = 500

        with self.assertLogs(level="WARNING") as logs:
            context = self.profile.turn(MESSAGE, history=LOADED_HISTORY, session_id="stage", turn_id="t-500")

        self.assertEqual(context, "")
        self.assertTrue(any("skill recommendation failed" in line for line in logs.output))
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["session_id"], receipt["turn_id"]), ("stage", "t-500"))
        self.assertEqual((receipt["message"], receipt["previous_assistant_message"]), (MESSAGE, "The notes are loaded."))
        self.assertEqual((receipt["path"], receipt["fallback"]), (None, None))
        self.assertEqual(receipt["failure"], {"stage": "retrieval", "error": "SemanticUnavailable"})
        retrieval = section(receipt, "retrieval")
        self.assertEqual(
            (retrieval["status"], retrieval["error"], retrieval["query"], retrieval["model"], retrieval["source"]),
            ("failed", "SemanticUnavailable", MESSAGE, "voyage-4-large", "message"),
        )
        self.assertEqual((retrieval["min_score"], retrieval["top_k"], retrieval["embedding_requests"]), (0.72, 2, 1))
        self.assertGreaterEqual(json_number(retrieval["ms"]), 0.0)
        self.assertEqual(json_list(receipt["skills"]), [])
        self.assertEqual((section(receipt, "rerank")["status"], section(receipt, "jev")["status"]), ("skipped", "skipped"))
        self.assertEqual(section(receipt, "jev")["usage"], None)
        self.assertEqual(section(receipt, "jev")["cost"], None)
        self.assertEqual(self.wire.reranks, [])

    def test_exact_hits_record_trigger_recommendations_and_dropped_bare_names(self) -> None:
        before = len(self.profile.receipts())
        self.wire.nouls.update({"forecast": 0.1, "setup": 0.1})

        context = self.profile.turn(f"{MESSAGE} with forecast-tool setup", history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha", "forecast"])
        asked = [json_object(skill)["name"] for skill in section(section(self.wire.jevs[0], "state"), "skills").values()]
        self.assertEqual(asked[-2:], ["forecast", "setup"])
        rows = by_skill(self.latest_receipt(before))
        self.assertEqual((rows["forecast"]["stage"], rows["setup"]["stage"]), ("recommended", "name_dropped"))
        self.assertTrue(close(rows["forecast"]["jev_noul"], 0.1))
        self.assertTrue(close(rows["setup"]["jev_noul"], 0.1))
        self.assertIsNone(rows["setup"]["rerank_score"])

    def test_receipts_are_private_top_level_scratch_entries_under_native_retention(self) -> None:
        from hermes_constants import prune_scratch_dir

        self.profile.turn(MESSAGE)
        self.profile.turn(MESSAGE)
        entries = sorted(self.profile.receipt_entries(), key=lambda entry: entry.stat().st_mtime_ns)
        for entry in entries:
            self.assertEqual(entry.parent, self.profile.scratch)
            self.assertEqual(stat.S_IMODE(entry.lstat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((entry / "receipt.json").lstat().st_mode), 0o600)
        idle = time.time() - 25 * 3600
        for path in (entries[0] / "receipt.json", entries[0]):
            os.utime(path, (idle, idle))

        prune_scratch_dir(self.profile.scratch)

        self.assertFalse(entries[0].exists())
        self.assertTrue(entries[-1].exists())

    def test_symlinked_scratch_is_refused_without_touching_its_target(self) -> None:
        scratch = self.profile.scratch
        self.profile.turn(MESSAGE)
        aside = scratch.with_name("scratch-aside")
        target = Path(self.directory.name) / "outside-target"
        target.mkdir(mode=0o755)
        os.chmod(target, 0o755)
        scratch.rename(aside)
        scratch.symlink_to(target, target_is_directory=True)
        try:
            with self.assertLogs(level="WARNING") as logs:
                context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)
        finally:
            scratch.unlink()
            aside.rename(scratch)

        self.assertEqual(recommended(context), ["alpha"])
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
        self.assertEqual(list(target.iterdir()), [])
        self.assertTrue(any("receipt_failed" in line for line in logs.output))

    def test_forwarding_mkdir_guard_preserves_receipt_writes(self) -> None:
        before = len(self.profile.receipts())
        original_mkdir = os.mkdir
        capabilities = frozenset(os.supports_dir_fd)
        descriptor_calls: list[str] = []

        def guarded_mkdir(path: str, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
            if dir_fd is not None:
                descriptor_calls.append(path)
            original_mkdir(path, mode, dir_fd=dir_fd)

        os.mkdir = guarded_mkdir
        try:
            self.profile.turn(MESSAGE, history=LOADED_HISTORY)
        finally:
            os.mkdir = original_mkdir

        self.latest_receipt(before)
        self.assertEqual(frozenset(os.supports_dir_fd), capabilities)
        self.assertIn("scratch", descriptor_calls)
        self.assertTrue(any(name.startswith("skill-recommendation-") for name in descriptor_calls))

    def test_unrelated_cache_links_do_not_block_receipts(self) -> None:
        legacy = self.profile.home / "cache" / "skills" / "receipts"
        legacy.mkdir(parents=True, exist_ok=True)
        link = legacy / "stage.json"
        if not link.is_symlink():
            link.symlink_to(Path(self.directory.name) / "elsewhere.json")
        before = len(self.profile.receipts())

        self.profile.turn(MESSAGE)

        self.latest_receipt(before)

    def test_credentials_are_redacted_before_transmission_and_storage(self) -> None:
        previous = f"Push with {TOKEN} to https://bot:SecretPass99@git.example.com/repo.git then email them. Approved?"
        before = len(self.profile.receipts())

        self.profile.turn("Yes", history=[{"role": "user", "content": "Plan it"}, {"role": "assistant", "content": previous}])

        sent = self.wire.bodies()
        self.assertIn("then email them. Approved?", sent)
        self.assertIn(
            "then email them. Approved?",
            json_text(section(self.wire.jevs[0], "state")["previous_assistant_message"]),
        )
        stored = json.dumps(self.latest_receipt(before))
        for secret in (TOKEN, "SecretPass99", VOYAGE_KEY, JEV_KEY):
            self.assertNotIn(secret, sent)
            self.assertNotIn(secret, stored)

        self.wire.reset()
        self.profile.turn(f"{MESSAGE} {TOKEN}", history=LOADED_HISTORY)
        self.assertTrue(json_text(section(self.wire.jevs[0], "state")["message"]).startswith(MESSAGE))
        self.assertNotIn(TOKEN, self.wire.bodies())
        stored = json.dumps(self.latest_receipt(before + 1))
        self.assertIn(MESSAGE, stored)
        self.assertNotIn(TOKEN, stored)

    def test_skill_query_redacts_the_query_before_every_provider_request(self) -> None:
        # The snapshot path, then the inline path that refresh off selects.
        for refresh in (True, False):
            with self.subTest(refresh=refresh):
                refresh_settings = {**section(STAGE_SETTINGS, "refresh"), "enabled": refresh}
                self.profile.configure({**STAGE_SETTINGS, "refresh": refresh_settings})
                self.wire.reset()
                self.wire.relevance.update(RELEVANCE)
                self.wire.nouls.update(NOULS)

                self.profile.skill_query(f"{MESSAGE} {TOKEN}")

                self.assertTrue(self.wire.reranks and self.wire.jevs)
                rerank_query = json_text(self.wire.reranks[0]["query"])
                jev_message = json_text(section(self.wire.jevs[0], "state")["message"])
                for sent in (rerank_query, jev_message):
                    self.assertTrue(sent.startswith(MESSAGE))
                    self.assertNotIn(TOKEN, sent)
                self.assertNotIn(TOKEN, self.wire.bodies())

    def test_credential_fields_in_provider_replies_are_masked_by_field_name(self) -> None:
        # An opaque value under a credential-named field carries no shape a text scrub can key on;
        # a credential used as a field name has no value to scrub at all.
        self.wire.jev_reply_extra = {"password": OPAQUE, TOKEN: "fixture"}
        for jev_status in (200, 500):
            with self.subTest(jev_status=jev_status):
                self.wire.jev_status = jev_status
                before = len(self.profile.receipts())

                self.profile.turn(MESSAGE, history=LOADED_HISTORY)

                receipt = self.latest_receipt(before)
                stored = json.dumps(receipt)
                self.assertNotIn(OPAQUE, stored)
                self.assertNotIn(TOKEN, stored)
                response = section(section(receipt, "jev"), "response")
                self.assertEqual(section(receipt, "jev")["http_status"], jev_status)
                self.assertIn("password", response)
                self.assertEqual("answers" in response, jev_status == 200)

    def test_ordinary_logs_carry_metadata_only(self) -> None:
        previous = "PREVIOUS_SENTINEL email draft. Approved?"
        with self.assertLogs(level="DEBUG") as logs:
            self.profile.turn(
                f"{MESSAGE} MESSAGE_SENTINEL",
                history=[{"role": "user", "content": "Plan it"}, {"role": "assistant", "content": previous}],
            )
            self.wire.jev_status = 500
            self.profile.turn(f"{MESSAGE} MESSAGE_SENTINEL")

        output = "\n".join(logs.output)
        self.assertIn("skill_recommendation ", output)
        for secret in ("MESSAGE_SENTINEL", "PREVIOUS_SENTINEL", "PASSAGE_SENTINEL", VOYAGE_KEY, JEV_KEY, "fixture"):
            self.assertNotIn(secret, output)
        self.assertIn("MESSAGE_SENTINEL", json.dumps(self.profile.receipts()[-1]))


class ProfileSeparationTests(unittest.TestCase):
    def test_profiles_keep_their_receipts_apart(self) -> None:
        skills = (Skill("alpha", "Alpha handles email.", "Alpha email notes."),)
        with tempfile.TemporaryDirectory() as directory, provider_boundary(Wire()):
            try:
                first = Profile(Path(directory), "first", skills, settings(rerank={"enabled": False}))
                second = Profile(Path(directory), "second", skills, settings(rerank={"enabled": False}))
                first.start()
                second.start()

                first.turn("check the email", session_id="first-1")
                second.turn("check the email", session_id="second-1")
                first.turn("check the email", session_id="first-2")

                self.assertEqual({receipt["session_id"] for receipt in first.receipts()}, {"first-1", "first-2"})
                self.assertEqual({receipt["session_id"] for receipt in second.receipts()}, {"second-1"})
            finally:
                stop_plugins()


if __name__ == "__main__":
    unittest.main()
