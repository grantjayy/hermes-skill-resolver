"""Every turn leaves one private, redacted receipt of where each skill left the pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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
# One scenario reaches every stage a skill can stop at: the check asks about the sweep's best skill
# and the index's best eight, two rows fit, and pool_size admits the six eligible email documents.
STAGE_SETTINGS = settings(
    semantic={"top_k": 2}, rerank={"pool_size": 6}, jev={"candidates": 1},
)
RELEVANCE = {"offline": 0.95, "alpha": 0.9, "bravo": 0.8, "delta": 0.7, "echo": 0.45, "charlie": 0.3}
NOULS = {"offline": 0.95, "alpha": 0.9, "bravo": 0.85, "delta": 0.2, "echo": 0.5, "charlie": 0.3}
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

    def test_receipt_records_every_skill_stage_and_the_exact_check_exchange(self) -> None:
        before = len(self.profile.receipts())

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY, session_id="stage", turn_id="t-1")

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["session_id"], receipt["turn_id"]), ("stage", "t-1"))
        self.assertEqual(receipt["message"], MESSAGE)
        self.assertEqual(receipt["previous_assistant_message"], "The notes are loaded.")
        self.assertEqual((receipt["path"], receipt["failure"]), ("jev", None))
        rows = by_skill(receipt)
        self.assertEqual(
            stages(receipt),
            {
                "alpha": "recommended", "offline": "disabled", "bravo": "top_k", "echo": "top_k", "delta": "jev_floor",
                "charlie": "jev_floor", "far": "jev_floor", "forecast": "jev_floor", "setup": "jev_candidates",
                "guarded": "anti", "loaded-notes": "loaded",
            },
        )
        for name in EMAIL:
            self.assertTrue(close(rows[name]["retrieval_score"], 1.0), name)
            self.assertEqual(rows[name]["retrieval_document"], "")
            self.assertTrue(close(rows[name]["rerank_score"], RELEVANCE[name]), name)
            self.assertEqual(rows[name]["rerank_document"], "")
            self.assertTrue(close(rows[name]["sweep_noul"], NOULS[name]), name)
            self.assertTrue(close(rows[name]["jev_noul"], NOULS[name]), name)
        self.assertTrue(close(rows["far"]["retrieval_score"], 0.0))
        self.assertIsNone(rows["far"]["rerank_score"])
        for name in ("setup", "guarded", "loaded-notes"):
            self.assertIsNone(rows[name]["rerank_score"])
            self.assertIsNone(rows[name]["jev_noul"])

        retrieval, sweep, jev, rerank = (section(receipt, name) for name in ("retrieval", "sweep", "jev", "rerank"))
        self.assertEqual(
            {key: retrieval[key] for key in ("status", "query", "model", "min_score", "top_k", "error", "embedding_requests")},
            {
                "status": "ok", "query": f"The notes are loaded.\n\n{MESSAGE}", "model": "voyage-4-large",
                "min_score": 0.72, "top_k": 2, "error": None, "embedding_requests": 1,
            },
        )
        self.assertEqual(sweep["status"], "ok")
        [request] = json_list(sweep["requests"])
        self.assertEqual(
            {key: json_object(request)[key] for key in ("http_status", "attempts", "error", "usage")},
            {"http_status": 200, "attempts": 1, "error": None, "usage": {"input_tokens": 1}},
        )
        self.assertEqual(
            {key: jev[key] for key in ("status", "model", "candidates", "min_score", "doc_chars", "timeout")},
            {"status": "ok", "model": "jev-1.16.0", "candidates": 1, "min_score": 0.4, "doc_chars": 2000, "timeout": 2.0},
        )
        self.assertEqual(jev["request"], self.wire.jevs[0])
        self.assertEqual(jev["response"], self.wire.jev_replies[0])
        self.assertEqual((jev["http_status"], jev["attempts"], jev["error"]), (200, 1, None))
        self.assertEqual(jev["usage"], {"input_tokens": 17, "output_tokens": 3})
        self.assertTrue(json_text(jev["revision"]))
        self.assertEqual(
            {key: rerank[key] for key in ("status", "model", "pool_size", "pool", "min_score", "doc_chars", "timeout")},
            {"status": "ok", "model": "rerank-2.5", "pool_size": 6, "pool": 6, "min_score": 0.5,
             "doc_chars": 2000, "timeout": 4.0},
        )
        for timing in (receipt["ms"], retrieval["ms"], sweep["ms"], jev["ms"], rerank["ms"]):
            self.assertIsInstance(timing, float)
            self.assertGreaterEqual(json_number(timing), 0.0)

    def test_excluded_skills_reach_no_provider(self) -> None:
        self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(sorted(self.wire.asked()), sorted(skill.name for skill in SKILLS if skill.name not in ("guarded", "loaded-notes")))
        for text in ("Guarded email", "Loaded email"):
            self.assertNotIn(text, self.wire.bodies())

    def test_receipt_records_the_exact_rerank_exchange(self) -> None:
        before = len(self.profile.receipts())

        self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        rerank = section(self.latest_receipt(before), "rerank")
        self.assertEqual(rerank["request"], self.wire.reranks[0])
        self.assertIn("PASSAGE_SENTINEL", json.dumps(rerank["request"]))
        self.assertEqual(rerank["response"], self.wire.rerank_replies[0])
        self.assertEqual((rerank["http_status"], rerank["attempts"], rerank["error"]), (200, 1, None))

    def test_a_failed_rerank_leaves_the_check_in_charge(self) -> None:
        before = len(self.profile.receipts())
        self.wire.rerank_status = 500

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["path"], receipt["failure"]), ("jev", None))
        rerank = section(receipt, "rerank")
        self.assertEqual(rerank["request"], self.wire.reranks[0])
        self.assertEqual(rerank["response"], {"error": "fixture"})
        self.assertEqual(
            (rerank["status"], rerank["http_status"], rerank["attempts"], rerank["error"]), ("failed", 500, 1, "HTTPStatusError"),
        )
        self.assertTrue(all(row["rerank_score"] is None for row in by_skill(receipt).values()))

    def test_a_failed_check_leaves_the_near_certain_sweep_answers(self) -> None:
        before = len(self.profile.receipts())
        self.wire.check_status = 500

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["path"], section(receipt, "sweep")["status"]), ("sweep", "ok"))
        jev = section(receipt, "jev")
        self.assertEqual(jev["request"], self.wire.jevs[0])
        self.assertEqual(jev["response"], {"error": "fixture"})
        self.assertEqual(
            (jev["status"], jev["http_status"], jev["attempts"], jev["error"]), ("failed", 500, 1, "HTTPStatusError"),
        )
        self.assertIsNone(jev["usage"])
        rows = by_skill(receipt)
        # bravo's 0.85 clears jev.min_score, but a description alone has to earn 0.9.
        self.assertEqual(
            {name: rows[name]["stage"] for name in EMAIL},
            {"offline": "disabled", "alpha": "recommended", "bravo": "sweep_floor", "delta": "sweep_floor",
             "echo": "sweep_floor", "charlie": "sweep_floor"},
        )
        self.assertTrue(all(row["jev_noul"] is None for row in rows.values()))

    def test_without_jev_the_reranker_decides(self) -> None:
        before = len(self.profile.receipts())
        self.wire.jev_status = 500

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual(
            (receipt["path"], section(receipt, "sweep")["status"], section(receipt, "jev")["status"]),
            ("rerank", "failed", "skipped"),
        )
        self.assertEqual(self.wire.jevs, [])
        rows = by_skill(receipt)
        self.assertEqual(
            stages(receipt),
            {
                "offline": "disabled", "alpha": "recommended", "bravo": "top_k", "delta": "top_k",
                "echo": "rerank_floor", "charlie": "rerank_floor", "far": "pool", "forecast": "pool", "setup": "pool",
                "guarded": "anti", "loaded-notes": "loaded",
            },
        )
        self.assertTrue(all(row["sweep_noul"] is None and row["jev_noul"] is None for row in rows.values()))

    def test_without_jev_and_the_reranker_the_embedding_decides(self) -> None:
        self.wire.jev_status = self.wire.rerank_status = 500
        for rerank in ({"pool_size": 6}, {"enabled": False}):
            with self.subTest(rerank=rerank):
                before = len(self.profile.receipts())
                self.profile.configure(
                    settings(semantic={"top_k": 2}, rerank=rerank), skills={"disabled": ["offline"]},
                )

                context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

                self.assertEqual(recommended(context), ["alpha", "bravo"])
                receipt = self.latest_receipt(before)
                self.assertEqual(receipt["path"], "embedding")
                self.assertEqual(section(receipt, "rerank")["status"], "off" if rerank == {"enabled": False} else "failed")
                self.assertEqual(
                    stages(receipt),
                    {
                        "alpha": "recommended", "bravo": "recommended", "charlie": "top_k", "delta": "top_k",
                        "echo": "top_k", "offline": "top_k", "far": "retrieval_floor", "forecast": "retrieval_floor",
                        "setup": "retrieval_floor", "guarded": "anti", "loaded-notes": "loaded",
                    },
                )

    def test_jev_ranks_the_library_when_the_index_gives_no_answer(self) -> None:
        self.profile.configure(
            settings(semantic={"top_k": 2}, jev={"candidates": 5}), skills={"disabled": ["offline"]},
        )
        before = len(self.profile.receipts())
        self.wire.embedding_status = 500

        context = self.profile.turn(MESSAGE, history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha"])
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["path"], receipt["failure"]), ("jev", None))
        retrieval = section(receipt, "retrieval")
        self.assertEqual(retrieval["status"], "failed")
        self.assertTrue(json_text(retrieval["error"]))
        self.assertEqual(self.wire.reranks, [])

    def test_a_turn_that_no_stage_could_rank_leaves_a_receipt_and_keeps_exact_triggers(self) -> None:
        before = len(self.profile.receipts())
        self.wire.embedding_status = self.wire.jev_status = 500

        with self.assertLogs(level="WARNING") as logs:
            context = self.profile.turn(
                f"{MESSAGE} with forecast-tool", history=LOADED_HISTORY, session_id="stage", turn_id="t-500",
            )

        self.assertEqual(recommended(context), ["forecast"])
        self.assertTrue(any("skill recommendation failed" in line for line in logs.output))
        receipt = self.latest_receipt(before)
        self.assertEqual((receipt["session_id"], receipt["turn_id"]), ("stage", "t-500"))
        self.assertEqual(receipt["previous_assistant_message"], "The notes are loaded.")
        self.assertEqual(receipt["path"], "exact")
        self.assertEqual(section(receipt, "failure")["stage"], "retrieval")
        self.assertEqual(
            (section(receipt, "retrieval")["status"], section(receipt, "sweep")["status"], section(receipt, "jev")["status"]),
            ("failed", "failed", "skipped"),
        )
        self.assertEqual(json_list(receipt["skills"]), [])
        self.assertEqual(self.wire.reranks, [])

    def test_exact_hits_record_trigger_recommendations_and_dropped_bare_names(self) -> None:
        before = len(self.profile.receipts())
        self.wire.nouls.update({"forecast": 0.1, "setup": 0.1})

        context = self.profile.turn(f"{MESSAGE} with forecast-tool setup", history=LOADED_HISTORY)

        self.assertEqual(recommended(context), ["alpha", "forecast"])
        asked = [json_object(skill)["name"] for skill in section(section(self.wire.jevs[0], "state"), "skills").values()]
        self.assertEqual(asked[-1], "setup")  # neither the sweep nor the index picked it
        rows = by_skill(self.latest_receipt(before))
        self.assertEqual((rows["forecast"]["stage"], rows["setup"]["stage"]), ("recommended", "name_dropped"))
        self.assertTrue(close(rows["forecast"]["jev_noul"], 0.1))
        self.assertTrue(close(rows["setup"]["jev_noul"], 0.1))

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
        for check_status in (200, 500):
            with self.subTest(check_status=check_status):
                self.wire.check_status = check_status
                before = len(self.profile.receipts())

                self.profile.turn(MESSAGE, history=LOADED_HISTORY)

                receipt = self.latest_receipt(before)
                stored = json.dumps(receipt)
                self.assertNotIn(OPAQUE, stored)
                self.assertNotIn(TOKEN, stored)
                response = section(section(receipt, "jev"), "response")
                self.assertEqual(section(receipt, "jev")["http_status"], check_status)
                self.assertIn("password", response)
                self.assertEqual("answers" in response, check_status == 200)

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


class LibraryCredentialTests(unittest.TestCase):
    """A credential that someone left in a skill stays in the process like one in a message."""

    def test_a_credential_in_a_skill_reaches_no_provider_and_no_receipt(self) -> None:
        # In every field a request or a receipt row can carry, once across the end of an excerpt.
        cut = "Email notes. " + "word " * 394 + TOKEN + " more email notes."
        self.assertTrue(cut.index(TOKEN) < 2000 < cut.index(TOKEN) + len(TOKEN))
        skills = (
            Skill("alpha", f"Alpha handles email with {TOKEN}.", f"Email with Bearer {OPAQUE} in the header."),
            Skill("bravo", "Bravo handles email.", cut, f"triggers: [send {TOKEN}]\n"),
            Skill("charlie", "Charlie keeps notes.", "Charlie notes."),
        )
        for keys in ("both", "jev"):
            with self.subTest(keys=keys), tempfile.TemporaryDirectory() as directory:
                self.check(Path(directory), skills, keys)

    def test_a_credential_across_a_cut_of_a_long_document_is_not_indexed(self) -> None:
        # The index sends a document in inputs of at most 32,000 bytes. Cut there, the header and
        # its credential land in different inputs, and neither looks like a secret alone.
        for size in (32_000, 31_900):
            head = ("word " * (size // 5))[:-8] + " Bearer "
            with self.subTest(size=size), tempfile.TemporaryDirectory() as directory:
                wire = Wire()
                with provider_boundary(wire), self.long_document(Path(directory), f"{head}{OPAQUE} email notes."):
                    pass
                sent = [text for batch in wire.embeddings for text in batch]
                self.assertTrue(all(len(text) <= 32_000 for text in sent))
                self.assertTrue(any(text.endswith(" email notes.") for text in sent))
                self.assertNotIn(OPAQUE, wire.bodies())

    def test_an_edit_behind_a_masked_credential_replaces_the_old_text_in_the_index(self) -> None:
        # The mask is shorter than the credential, so what follows sits elsewhere in the text that
        # is sent than in the file. The vector of an input must still stand for its own part.
        head = (f"Bearer {OPAQUE}\n" + "word " * 6_400)[:31_999] + "\n"
        for keep_index in (True, False):
            with self.subTest(keep_index=keep_index), tempfile.TemporaryDirectory() as directory:
                wire = Wire()
                with provider_boundary(wire), self.long_document(Path(directory), f"{head}weather notes.") as profile:
                    self.assertEqual(recommended(profile.turn("check the weather")), ["alpha"])
                    self.assertEqual(recommended(profile.turn("check the deploy")), [])
                    document = profile.home / "skills" / "alpha" / "references" / "notes.md"
                    document.write_text(f"{head}deploy notes.")
                    if not keep_index:
                        (profile.home / "cache" / "skills" / "semantic_index-v2.sqlite").unlink()
                    with profile.active():
                        self.assertEqual(profile.worker().tick(), "refreshed")
                    self.assertEqual(recommended(profile.turn("check the weather")), [])
                    self.assertEqual(recommended(profile.turn("check the deploy")), ["alpha"])
                self.assertNotIn(OPAQUE, wire.bodies())

    def test_a_mask_longer_than_its_credential_costs_no_text(self) -> None:
        text = ("https://a:b@example.com/\n" * 10 + "word " * 6_400)[:31_992] + " deploy\n"
        with tempfile.TemporaryDirectory() as directory:
            wire = Wire()
            with provider_boundary(wire), self.long_document(Path(directory), text) as profile:
                self.assertEqual(recommended(profile.turn("check the deploy")), ["alpha"])
            self.assertIn("https://***:***@example.com/", wire.bodies())
            self.assertNotIn("a:b@", wire.bodies())

    @contextmanager
    def long_document(self, root: Path, text: str) -> Iterator[Profile]:
        """A started profile that ranks by the embedding alone, with *text* as a reference of alpha."""
        embedding_only = settings(rerank={"enabled": False}, jev={"enabled": False})
        profile = Profile(root, "long", (Skill("alpha", "Alpha keeps notes.", "Alpha notes."),), embedding_only)
        references = profile.home / "skills" / "alpha" / "references"
        references.mkdir()
        (references / "notes.md").write_text(text)
        try:
            profile.start()
            yield profile
        finally:
            stop_plugins()

    def check(self, root: Path, skills: tuple[Skill, ...], keys: str) -> None:
        wire = Wire()
        with provider_boundary(wire):
            if keys == "jev":
                os.environ.pop("VOYAGE_AI_API_KEY")
            profile = Profile(root, "library", skills, settings())
            references = profile.home / "skills" / "charlie" / "references"
            references.mkdir()
            (references / f"{TOKEN}.md").write_text(f"Email reference with {TOKEN}.\n")
            if keys == "jev":
                (profile.home / ".env").write_text(f"TYPESAFE_AI_JEV_KEY={JEV_KEY}\n")
            try:
                profile.start()
                wire.nouls.update({name: 0.9 for name in ("alpha", "bravo", "charlie")})
                context = profile.turn("check the email")
                profile.skill_query("check the email")
            finally:
                stop_plugins()

        self.assertEqual(recommended(context), ["alpha", "bravo", "charlie"])
        self.assertEqual(bool(wire.embeddings and wire.reranks), keys == "both")
        for text in (wire.bodies(), json.dumps(profile.receipts()[-1])):
            self.assertNotIn(TOKEN[:16], text)
            self.assertNotIn(OPAQUE, text)
        # The scrub changes what leaves the process, never what the model is told to load.
        if keys == "both":
            self.assertIn(f'file_path="references/{TOKEN}.md"', context)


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
