"""Real hermes-skill-resolver plugin in isolated profile homes; only the provider HTTP boundary is faked.

Each profile installs the package files through native plugin discovery, so turns run the hook the
plugin registered for ``pre_llm_call`` and skill_query runs the registered tool. Voyage embeddings,
Voyage rerank and the TypeSafe Jev endpoint are answered by an ``httpx.MockTransport``: requests are
built and serialized by the plugin's own code and parsed here from the bytes on the wire.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
from types import SimpleNamespace
from typing import Protocol, runtime_checkable
from unittest import mock

import httpx

# As Hermes' own conftest does: a test process is not a launched Hermes, so importing its process
# bootstrap (native history helpers reach it lazily) must not run source-update dependency sync.
os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"

import hermes_yaml as yaml  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
PLUGIN_ID = "hermes-skill-resolver"
PLUGIN_FILES = ("plugin.yaml", "__init__.py", "semantic.py", "requirements.txt")
EMBEDDINGS_URL = "https://api.voyageai.com/v1/embeddings"
RERANK_URL = "https://api.voyageai.com/v1/rerank"
JEV_URL = "https://api.typesafe.ai/v1/systemone"
SWEEP_NAME = re.compile(r'load the skill "([^"]+)" \(')  # the skill a sweep question asks about
# Credential-shaped fixture keys: tests assert that neither reaches a log line or a receipt.
VOYAGE_KEY = "pa-FixtureVoyageCredential0123456789abcdef"
JEV_KEY = "jev-FixtureJevCredential0123456789abcdef"
# One-hot fixture embeddings: a text scores 1.0 against documents sharing its topic word, 0.0
# otherwise, and text with no topic word is orthogonal to every document. "approv" lets a skill
# about approvals score on a bare "Approved" the way an unrelated indexed skill can in production.
TOPICS = ("email", "pooler", "weather", "deploy", "approv")

# JSON exactly as the wire and the receipt files carry it. Everything parsed from bytes is
# validated into this shape at the boundary, so tests index typed values rather than Any.
Json = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
JsonObject = dict[str, Json]


def json_value(value: object) -> Json:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise AssertionError(f"JSON object keys must be strings: {value!r}")
        return {str(key): json_value(item) for key, item in value.items()}
    raise AssertionError(f"not a JSON value: {value!r}")


def json_object(value: object) -> JsonObject:
    parsed = json_value(value)
    if not isinstance(parsed, dict):
        raise AssertionError(f"expected a JSON object, got {parsed!r}")
    return parsed


def json_list(value: object) -> list[Json]:
    parsed = json_value(value)
    if not isinstance(parsed, list):
        raise AssertionError(f"expected a JSON array, got {parsed!r}")
    return parsed


def json_text(value: object) -> str:
    if not isinstance(value, str):
        raise AssertionError(f"expected a JSON string, got {value!r}")
    return value


def json_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError(f"expected a JSON number, got {value!r}")
    return float(value)


def section(record: JsonObject, name: str) -> JsonObject:
    """The nested object *record* holds under *name*."""
    return json_object(record[name])


def vector(text: str) -> list[float]:
    lowered = text.lower()
    hits = [1.0 if topic in lowered else 0.0 for topic in TOPICS]
    return hits + [0.0 if any(hits) else 1.0]


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    frontmatter: str = ""


@dataclass
class Wire:
    """What crossed the provider boundary, and how the fake providers answer."""

    embeddings: list[list[str]] = field(default_factory=list)
    reranks: list[JsonObject] = field(default_factory=list)
    rerank_replies: list[JsonObject] = field(default_factory=list)
    sweeps: list[JsonObject] = field(default_factory=list)  # Jev requests about the whole library
    jevs: list[JsonObject] = field(default_factory=list)  # Jev requests about the candidates' text
    jev_replies: list[JsonObject] = field(default_factory=list)
    authorizations: list[str] = field(default_factory=list)
    relevance: dict[str, float] = field(default_factory=dict)  # skill name -> rerank relevance
    # On: a document sharing no topic word with the rerank query scores 0.0 whatever ``relevance``
    # says, so only a query that names the task can rerank its skills above the floor.
    topical: bool = False
    nouls: dict[str, float] = field(default_factory=dict)  # skill name -> Jev noul, in both stages
    sweep_nouls: dict[str, float] = field(default_factory=dict)  # where the sweep answers differently
    embedding_status: int = 200
    rerank_status: int = 200
    jev_status: int = 200  # both Jev stages
    check_status: int = 200  # the check alone
    jev_usage: JsonObject | None = None
    jev_reply_extra: JsonObject = field(default_factory=dict)  # merged into every Jev reply body

    def reset(self) -> None:
        for records in (
            self.embeddings, self.reranks, self.rerank_replies, self.sweeps, self.jevs, self.jev_replies,
            self.authorizations,
        ):
            records.clear()
        self.relevance.clear()
        self.nouls.clear()
        self.sweep_nouls.clear()
        self.embedding_status = self.rerank_status = self.jev_status = self.check_status = 200
        self.topical = False
        self.jev_usage = {"input_tokens": 17, "output_tokens": 3}
        self.jev_reply_extra = {}

    def bodies(self) -> str:
        """Every request body as sent, for content assertions."""
        return json.dumps([self.embeddings, self.reranks, self.sweeps, self.jevs])

    def asked(self) -> list[str]:
        """The skills the sweep asked about, in the order it asked."""
        questions = [json_object(question) for sweep in self.sweeps for question in section(sweep, "questions").values()]
        return [match[1] for question in questions if (match := SWEEP_NAME.search(json_text(question["instructions"])))]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.authorizations.append(request.headers.get("authorization", ""))
        body = json_object(json.loads(request.content))
        url = str(request.url)
        if url == EMBEDDINGS_URL:
            inputs = [json_text(text) for text in json_list(body["input"])]
            self.embeddings.append(inputs)
            if self.embedding_status != 200:
                return httpx.Response(self.embedding_status, json={"error": "fixture"})
            data = [{"index": index, "embedding": vector(text)} for index, text in enumerate(inputs)]
            return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 1}})
        if url == RERANK_URL:
            self.reranks.append(body)
            reply: JsonObject
            if self.rerank_status != 200:
                reply = {"error": "fixture"}
                self.rerank_replies.append(reply)
                return httpx.Response(self.rerank_status, json=reply)
            query = vector(json_text(body["query"]))[:-1]
            data: list[Json] = []
            for index, document in enumerate(json_list(body["documents"])):
                text = json_text(document)
                name = text.split("\n", 1)[0].removeprefix("Skill: ")
                shared = any(left and right for left, right in zip(query, vector(text)[:-1]))
                score = self.relevance.get(name, 0.0) if shared or not self.topical else 0.0
                data.append({"index": index, "relevance_score": score})
            reply = {"data": data}
            self.rerank_replies.append(reply)
            return httpx.Response(200, json=reply)
        if url == JEV_URL and "skills" not in section(body, "state"):
            self.sweeps.append(body)
            if self.jev_status != 200:
                return httpx.Response(self.jev_status, json={"error": "fixture"})
            nouls = {**self.nouls, **self.sweep_nouls}
            swept: JsonObject = {}
            for key, question in section(body, "questions").items():
                match = SWEEP_NAME.search(json_text(json_object(question)["instructions"]))
                if match is None:
                    raise AssertionError(f"sweep question names no skill: {question!r}")
                swept[key] = {"type": "noul", "noul": nouls.get(match[1], 0.0)}
            return httpx.Response(200, json={"model": body["model"], "answers": swept, "usage": {"input_tokens": 1}})
        if url == JEV_URL:
            self.jevs.append(body)
            status = self.jev_status if self.jev_status != 200 else self.check_status
            if status != 200:
                reply = {"error": "fixture", **self.jev_reply_extra}
                self.jev_replies.append(reply)
                return httpx.Response(status, json=reply)
            skills = section(section(body, "state"), "skills")
            answers: JsonObject = {
                key: {"type": "noul", "noul": self.nouls.get(json_text(json_object(skill)["name"]), 0.0)}
                for key, skill in skills.items()
            }
            reply = {"model": body["model"], "answers": answers, **self.jev_reply_extra}
            if self.jev_usage is not None:
                reply["usage"] = self.jev_usage
            self.jev_replies.append(reply)
            return httpx.Response(200, json=reply)
        raise AssertionError(f"unexpected provider request: {url}")


@contextmanager
def provider_boundary(wire: Wire) -> Iterator[None]:
    """Route every httpx client the plugin opens through *wire*, with fixture credentials."""
    real = httpx.Client
    lock = threading.Lock()

    def handle(request: httpx.Request) -> httpx.Response:
        with lock:
            return wire.handle(request)

    def client(*, timeout: float) -> httpx.Client:
        return real(transport=httpx.MockTransport(handle), timeout=timeout)

    with mock.patch.object(httpx, "Client", client), mock.patch.dict(
        os.environ, {"VOYAGE_AI_API_KEY": VOYAGE_KEY, "TYPESAFE_AI_JEV_KEY": JEV_KEY},
    ):
        yield


def settings(**overrides: JsonObject) -> JsonObject:
    """Plugin settings with rerank and Jev on; the worker refreshes once at startup only."""
    base: dict[str, JsonObject] = {
        "refresh": {"enabled": True, "interval_seconds": 3600},
        "semantic": {"min_score": 0.72, "top_k": 8},
        "rerank": {"enabled": True, "pool_size": 40, "min_score": 0.5},
        "jev": {"enabled": True, "candidates": 6, "min_score": 0.4},
    }
    for name, values in overrides.items():
        base[name] = {**base.get(name, {}), **values}
    return dict(base)


@runtime_checkable
class Worker(Protocol):
    """The plugin's background refresher as the harness drives it."""

    home: Path
    key: str
    startup_done: threading.Event
    stop: threading.Event

    def warm(self) -> None: ...

    def tick(self) -> str: ...


@runtime_checkable
class PluginModule(Protocol):
    """The plugin module native discovery imported for a profile."""

    logger: logging.Logger
    skills_list: Callable[..., str]
    _REFRESHERS: Sequence[Worker]
    _SNAPSHOTS: Mapping[str, object]


class Profile:
    """One isolated profile home with the plugin installed and its first snapshot published."""

    def __init__(self, root: Path, name: str, skills: Sequence[Skill], plugin_settings: JsonObject) -> None:
        self.home = (root / "profiles" / name).resolve()
        for skill in skills:
            directory = self.home / "skills" / skill.name
            directory.mkdir(parents=True)
            (directory / "SKILL.md").write_text(
                f"---\nname: {skill.name}\ndescription: {skill.description}\n{skill.frontmatter}---\n{skill.body}\n"
            )
        destination = self.home / "plugins" / PLUGIN_ID
        destination.mkdir(parents=True)
        for name in PLUGIN_FILES:
            shutil.copyfile(PACKAGE / name, destination / name)
        # The worker resolves credentials through the profile's own secret scope; turns read the
        # process environment that ``provider_boundary`` patches.
        (self.home / ".env").write_text(f"VOYAGE_AI_API_KEY={VOYAGE_KEY}\nTYPESAFE_AI_JEV_KEY={JEV_KEY}\n")
        self.configure(plugin_settings)

    def configure(self, plugin_settings: JsonObject, **top_level: Json) -> None:
        config: JsonObject = {
            "plugins": {"enabled": [PLUGIN_ID], "entries": {PLUGIN_ID: {"settings": plugin_settings}}},
            **top_level,
        }
        (self.home / "config.yaml").write_text(yaml.safe_dump(config))

    @contextmanager
    def active(self) -> Iterator[None]:
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        token = set_hermes_home_override(str(self.home))
        try:
            yield
        finally:
            reset_hermes_home_override(token)

    def start(self) -> None:
        """Load the plugin through native discovery and wait for its worker's first snapshot."""
        from hermes_cli.plugins import discover_plugins

        with self.active():
            discover_plugins(force=True)
            worker = self.worker()
            if not worker.startup_done.wait(30):
                raise AssertionError("the background worker did not finish startup preparation")
            if worker.key not in self.module()._SNAPSHOTS:
                raise AssertionError("the background worker published no snapshot")

    def module(self) -> PluginModule:
        for module in list(sys.modules.values()):
            if isinstance(module, PluginModule) and any(
                Path(worker.home) == self.home and not worker.stop.is_set() for worker in module._REFRESHERS
            ):
                return module
        raise AssertionError(f"no {PLUGIN_ID} plugin is loaded for this profile")

    def worker(self) -> Worker:
        return next(
            worker for worker in reversed(self.module()._REFRESHERS)
            if Path(worker.home) == self.home and not worker.stop.is_set()
        )

    def turn(
        self, message: str, *, history: Sequence[JsonObject] = (), session_id: str = "session", turn_id: str = "turn",
    ) -> str:
        """The context native pre_llm_call collection injects for one human turn after *history*.
        Returns once the turn's receipt is written too, which a real turn does not wait for."""
        from agent.turn_context import _collect_pre_llm_call_context

        agent = SimpleNamespace(
            session_id=session_id, model="main", platform="cli", _parent_session_id="", _user_id="",
        )
        with self.active():
            context = _collect_pre_llm_call_context(
                agent, effective_task_id="task", turn_id=turn_id, original_user_message=message,
                messages=[*history, {"role": "user", "content": message}], conversation_history=list(history),
                available_tools=frozenset({"skill_view"}), is_user_turn=True,
            )
        finish_receipts()
        return json_text(context)

    def skill_query(self, query: str) -> JsonObject:
        from tools.registry import registry

        with self.active():
            return json_object(json.loads(registry.dispatch("skill_query", {"query": query})))

    @property
    def scratch(self) -> Path:
        return self.home / "cache" / "scratch"

    def receipts(self) -> list[JsonObject]:
        """Every turn receipt in this profile's scratch, oldest first."""
        if not self.scratch.is_dir():
            return []
        entries = sorted(
            (entry for entry in self.scratch.iterdir() if entry.name.startswith("skill-recommendation-")),
            key=lambda entry: entry.stat().st_mtime_ns,
        )
        return [json_object(json.loads((entry / "receipt.json").read_text())) for entry in entries]

    def receipt_entries(self) -> list[Path]:
        return [entry for entry in self.scratch.iterdir() if entry.name.startswith("skill-recommendation-")]


def finish_receipts() -> None:
    """Wait for the receipts that returned turns are still writing."""
    for thread in threading.enumerate():
        if thread.name == f"{PLUGIN_ID}-receipt":
            thread.join(30)
            if thread.is_alive():
                raise AssertionError("a receipt was not written")


def stop_plugins() -> None:
    """Unload every plugin manager and wait for the background workers to exit."""
    from hermes_cli.plugins import _reset_plugin_managers_for_tests

    _reset_plugin_managers_for_tests()
    for thread in threading.enumerate():
        if thread.name == f"{PLUGIN_ID}-refresh":
            thread.join(30)
            if thread.is_alive():
                raise AssertionError(f"a {PLUGIN_ID} worker did not stop")


def recommended(context: str) -> list[str]:
    return [line[2:].split(" (", 1)[0] for line in context.splitlines() if line.startswith("- ")]


def by_skill(receipt: JsonObject) -> dict[str, JsonObject]:
    rows = [json_object(row) for row in json_list(receipt["skills"])]
    return {json_text(row["skill"]): row for row in rows}


def close(value: object, expected: float) -> bool:
    return isinstance(value, float) and math.isclose(value, expected, abs_tol=1e-9)
