"""Explicit metadata recommendations; native skill_view owns all loading."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Container, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
import contextvars
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
import copy
import json
import logging
import math
import os
from pathlib import Path
import re
import stat as stat_module
import sys
import threading
import time
from typing import Any, Literal, cast
import uuid

import httpx

from agent.secret_scope import get_secret
from hermes_constants import get_hermes_home, hermes_home_key
from hermes_cli.plugins import PluginContext
from tools.arg_coercion import coerce_tool_args
from tools.skills_tool import _is_skill_disabled, skills_list
import tools.skills_tool as _skills_tool
from .semantic import (
    JEV_REVISION,
    JevCheck,
    JevSkill,
    RerankCheck,
    Scores,
    SkillCandidate,
    SkillDocument,
    SemanticConfig,
    SemanticUnavailable,
    _Generation,
    _Obsolete,
    ask_jev,
    check_questions,
    clip_message,
    current_generation,
    jev_state,
    rank,
    recommendations,
    redact,
    redact_known_values,
    redact_library,
    refresh,
    rerank_check,
    sweep_batches,
    sweep_questions,
    warm_generation,
)

# Upstream 93fafc4d6f made these skills_tool helpers public with no underscore aliases.
# Older hosts have only the private names, so resolve whichever this host provides once.
skill_search_dirs = getattr(_skills_tool, "skill_search_dirs", None) or _skills_tool._skill_search_dirs
locate_skill = getattr(_skills_tool, "locate_skill", None) or _skills_tool._locate_skill

logger = logging.getLogger(__name__)


class SkillDiscoveryFailed(RuntimeError):
    """Native discovery could not enumerate the eligible skill set.

    Recommendation must fail closed on this: a partial candidate set would delete the missing
    skills' index rows and still report semantic success.
    """


class SkillLibraryChanging(SkillDiscoveryFailed):
    """The library changed through every discovery attempt: a race with writers, not a broken
    library. The background worker keeps serving its snapshot and retries promptly."""


def _discovery_error(payload: Mapping[str, object]) -> str:
    """Native discovery diagnostics as one line. Only the skill name, its skill-relative path
    and the error class cross this boundary — never file contents."""
    reason = payload.get("error")
    detail = ", ".join(
        f"{label}={payload[key]}"
        for label, key in (("skill", "skill"), ("path", "path"), ("error", "error_class"))
        if isinstance(payload.get(key), str) and payload[key]
    )
    reason = reason if isinstance(reason, str) and reason else "Native skill discovery failed"
    return f"{reason} ({detail})" if detail else reason


def _stat_key(path: str) -> tuple[object, ...]:
    """Metadata that changes on any content, permission, ownership or replacement change.
    ctime catches same-size rewrites whose mtime was restored. One lstat per path; a symlink
    also records its target's metadata."""
    try:
        info = os.lstat(path)
        link_key = None
        if stat_module.S_ISLNK(info.st_mode):
            link_key = (info.st_ino, info.st_ctime_ns)
            info = os.stat(path)
    except OSError as error:
        return (path, "missing", error.errno)
    return (
        path, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size,
        info.st_mode, info.st_uid, info.st_gid, link_key,
    )


def _library_state() -> tuple[object, list[str]]:
    """Inputs that decide *which* paths discovery depends on, re-evaluated on every query:
    search roots (config, cwd/project trust), plugin skill registrations, config.yaml metadata
    and the platform's disabled-skill rule. Returns (key, extra dependency paths)."""
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    from agent.skill_utils import TIER_PROJECT

    roots, _active = skill_search_dirs()
    directories = [directory for _tier, directory in roots]
    project = [directory for tier, directory in roots if tier == TIER_PROJECT]
    discover_plugins()
    manager = get_plugin_manager()
    plugin_paths: list[tuple[str, str | None]] = []
    for entry in manager.list_plugin_skill_metadata():
        path = manager.find_plugin_skill(entry["name"])
        plugin_paths.append((entry["name"], str(path) if path is not None else None))
    platform = os.getenv("HERMES_PLATFORM") or ""
    if not platform:
        try:
            from gateway.session_context import get_session_env
            platform = get_session_env("HERMES_SESSION_PLATFORM") or ""
        except Exception:
            platform = ""
    # The platform only changes the result through its skills.platform_disabled list, so key on
    # that list: a cache warmed without a platform then matches every platform with no list.
    try:
        from hermes_cli.config import cfg_get, load_config
        platform_rule = (repr(cfg_get(load_config().get("skills", {}), "platform_disabled", platform))
                         if platform else "None")
    except Exception:
        platform_rule = "platform:" + platform
    config = _stat_key(str(get_hermes_home() / "config.yaml"))
    key = (tuple(map(str, directories)), tuple(map(str, project)), tuple(plugin_paths), config, platform_rule)
    extra = [os.path.dirname(path) for _name, path in plugin_paths if path]
    return key, [str(d) for d in directories] + extra


def _relevant_file(directory: str, name: str, full: bool) -> bool:
    """Files native discovery can read: any markdown (SKILL.md, legacy flat skills), reference
    .json under a ``references`` directory, the org marker, and any entry named ``references``
    (a non-directory there is a discovery error). Suffixes match case-insensitively, as native
    discovery does. Trusted project trees are hashed in full by the quarantine scan, so every
    file there counts. Bookkeeping such as ``.usage.json`` at the library root is not read by
    discovery and must not invalidate it."""
    lowered = name.lower()
    if full or lowered.endswith(".md") or name in (".active_org", "references"):
        return True
    return lowered.endswith(".json") and "references" in Path(directory).parts


def _relevant_entries(directory: str, full: bool) -> tuple[str, ...] | None:
    """Sorted names of every subdirectory and every relevant file directly inside *directory*."""
    try:
        with os.scandir(directory) as entries:
            names = [
                entry.name for entry in entries
                if entry.is_dir(follow_symlinks=True)
                or _relevant_file(directory, entry.name, full)
            ]
    except OSError:
        return None
    return tuple(sorted(names))


def _dependency_manifest(roots: list[str], full_roots: set[str]) -> tuple[tuple, ...]:
    """(path, is_directory, full) for every directory under *roots* and every relevant file.

    A directory's own metadata changes whenever anything inside it is written or renamed, so a
    directory whose metadata changed is re-listed and accepted only if its relevant entries are
    unchanged; a changed relevant file is never accepted."""
    manifest: list[tuple] = []
    for root in roots:
        full = root in full_roots
        manifest.append((root, True, full))
        for directory, subdirs, files in os.walk(root, followlinks=True):
            subdirs.sort()
            for name in subdirs:
                manifest.append((os.path.join(directory, name), True, full))
            for name in sorted(files):
                if _relevant_file(directory, name, full):
                    manifest.append((os.path.join(directory, name), False, full))
    return tuple(manifest)


def _record(manifest: tuple[tuple, ...]) -> tuple:
    """Per-path state: stat key, plus the relevant entry names for directories."""
    return tuple(
        (_stat_key(path), _relevant_entries(path, full) if is_dir else None)
        for path, is_dir, full in manifest
    )


def _same_place(now: tuple, before: tuple) -> bool:
    """Whether two stats of a path show the same object with the same rights, reached the same way."""
    return now[1:3] == before[1:3] and now[6:] == before[6:]


def _unwatched(manifest: Sequence[tuple], recorded: Sequence[tuple]) -> str | None:
    """A recorded entry that has no row of its own. It came back between the walk and the record,
    so nothing would notice an edit to it, and its absence would pass as a removal."""
    paths = {row[0] for row in manifest}
    for (directory, _is_dir, _full), (_key, names) in zip(manifest, recorded):
        for name in names or ():
            if (path := os.path.join(directory, name)) not in paths:
                return path
    return None


def _still_valid(manifest: tuple[tuple, ...], recorded: tuple) -> bool:
    for (path, is_dir, full), (key, names) in zip(manifest, recorded):
        current = _stat_key(path)
        if current == key:
            continue
        if not is_dir:
            return False
        # Same directory, different times: fine only if no relevant entry was added, removed
        # or renamed (relevant files themselves are checked by their own manifest rows).
        if not _same_place(current, key) or _relevant_entries(path, full) != names:
            return False
    return True


def _for_bookkeeping(path: str, roots: Collection[str]) -> bool:
    """Whether *path* is a search root itself, or in a folder that native discovery takes no skill
    from. Hermes writes there all the time: ``.usage.json`` on every skill_view, the curator ledger
    on every skill_manage, a new file in ``.locks`` for every skill that is edited for the first time."""
    from agent.skill_utils import EXCLUDED_SKILL_DIRS

    return path in roots or any(
        not EXCLUDED_SKILL_DIRS.isdisjoint(path[len(root):].split(os.sep)) for root in _above(path, roots)
    )


def _scan_change(manifest: tuple[tuple, ...], before: tuple, roots: Collection[str]) -> str | None:
    """The first dependency that moved since *before* was recorded, or None if a scan run in
    between saw a library that held still.

    Strict, with one exception: a folder for bookkeeping may change its own metadata while its
    relevant entries stay the same. Discovery never reads what Hermes writes there, and a strict
    check let those writes discard scan after scan on a busy library. Other directories stay
    strict, so a skill folder that appears and vanishes mid-scan still discards the scan."""
    for (path, is_dir, full), (key, names) in zip(manifest, before):
        current = _stat_key(path)
        if current == key and (not is_dir or _relevant_entries(path, full) == names):
            continue
        if is_dir and _for_bookkeeping(path, roots) and _same_place(current, key) and _relevant_entries(path, full) == names:
            continue
        return path
    return None


def _process_state() -> dict[str, Any]:
    """What all profiles of a gateway share. Every one of them imports its own copy of this module,
    so a module global would be one per profile."""
    import types

    name = "_hermes_skill_recommendations_process"
    return sys.modules.setdefault(name, types.ModuleType(name)).__dict__


_CANDIDATE_CACHE: tuple[object, tuple[tuple, ...], tuple, tuple[SkillCandidate, ...]] | None = None
# Discovery for sessions inside trusted projects, keyed by the project skill dirs. Kept apart from
# the profile-wide cache above so a project query and the background worker never evict each other.
# Each entry holds full document text, so a long-lived gateway keeps only the most recently used
# few scopes; a scope used again after eviction runs one native discovery.
_PROJECT_CACHE_LIMIT = 4
_PROJECT_CANDIDATE_CACHE: dict[tuple[str, ...], tuple[object, tuple[tuple, ...], tuple, tuple[SkillCandidate, ...]]] = {}
_DISCOVERY_LOCK = threading.Lock()
# One discovery scan at a time in this process. Profiles share one library, and parallel scans each
# took many times longer than a lone scan, which let library writes land inside nearly every scan.
_SCAN_LOCK: threading.Lock = _process_state().setdefault("scan_lock", threading.Lock())
_SCAN_SWITCH_INTERVAL = 0.0005


@contextmanager
def _short_switch_interval() -> Iterator[None]:
    """For the time of a scan, which holds `_SCAN_LOCK`. A scan opens thousands of files, and each
    gives the interpreter lock away. Beside busy threads it then waits a whole switch interval to
    get it back: native discovery that takes 1.2 seconds alone took 3 minutes beside two of them,
    and 9 seconds with this interval. The other waiting threads get their turn sooner as well.

    Hermes does the same for its MCP discovery, and each of the two can end while the other still
    runs. So a scan leaves the longest interval that is set now or that a scan here ever found."""
    state = _process_state()
    usual = state["switch_interval"] = max(state.get("switch_interval", 0.0), sys.getswitchinterval())
    sys.setswitchinterval(min(usual, _SCAN_SWITCH_INTERVAL))
    try:
        yield
    finally:
        sys.setswitchinterval(max(usual, sys.getswitchinterval()))


# How this version stores its index and its saved discovery, and part of their file names. A process
# keeps the version it started with, so after an update two versions work side by side until the
# older processes end. One that stores anything differently raises this and gets files of its own:
# in one file, each would undo the other's rows and take its writes for changes of its own.
_LAYOUT = 2
# Between saves of a discovery that was only updated: writing it takes longer than several updates,
# and a process that starts from an older one updates it the same way.
_SAVE_SECONDS = 600.0
# A save takes seconds, so an unfinished file this old belongs to a process that ended during one.
_ABANDONED_SECONDS = 3600.0
# The saved file as this process last wrote or read it, so that it is read again only when another
# process has replaced it.
_SAVED_STATE: dict[str, tuple] = {}


def _saved_sequence(value: object, length: int | None = None) -> list:
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError("Invalid discovery sequence")
    return value


def _saved_strings(value: object) -> tuple[str, ...]:
    items = _saved_sequence(value)
    if not all(isinstance(item, str) for item in items):
        raise ValueError("Invalid discovery strings")
    return tuple(items)


def _saved_stat(value: object) -> tuple:
    items = _saved_sequence(value)
    if not items or not isinstance(items[0], str):
        raise ValueError("Invalid discovery stat")
    if len(items) == 3 and items[1] == "missing" and (items[2] is None or type(items[2]) is int):
        return tuple(items)
    if len(items) != 10 or not all(type(item) is int for item in items[1:9]):
        raise ValueError("Invalid discovery stat fields")
    link = items[9]
    if link is not None:
        link = _saved_sequence(link, 2)
        if not all(type(item) is int for item in link):
            raise ValueError("Invalid discovery link")
        link = tuple(link)
    return (*items[:9], link)


def _discovery_digest(payload: Mapping[str, object]) -> str:
    # Detect JSON-valid cache corruption before saved metadata can bypass discovery.
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_discovery(path: Path) -> tuple[object, tuple[tuple, ...], tuple, tuple[SkillCandidate, ...]] | None:
    """Derived data is decoded before any filesystem validation or publication."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"version", "key", "manifest", "recorded", "candidates", "digest"}:
            raise ValueError("Invalid discovery object")
        digest = payload.pop("digest")
        if not isinstance(digest, str) or digest != _discovery_digest(payload):
            raise ValueError("Invalid discovery digest")
        if type(payload["version"]) is not int or payload["version"] != _LAYOUT:
            raise ValueError("Invalid discovery version")
        raw_key = _saved_sequence(payload["key"], 5)
        plugins = []
        for entry in _saved_sequence(raw_key[2]):
            name, location = _saved_sequence(entry, 2)
            if not isinstance(name, str) or not (location is None or isinstance(location, str)):
                raise ValueError("Invalid discovery plugin")
            plugins.append((name, location))
        if not isinstance(raw_key[4], str):
            raise ValueError("Invalid discovery platform")
        key = (_saved_strings(raw_key[0]), _saved_strings(raw_key[1]), tuple(plugins),
               _saved_stat(raw_key[3]), raw_key[4])
        manifest = []
        for entry in _saved_sequence(payload["manifest"]):
            location, directory, full = _saved_sequence(entry, 3)
            if not isinstance(location, str) or type(directory) is not bool or type(full) is not bool:
                raise ValueError("Invalid discovery dependency")
            manifest.append((location, directory, full))
        recorded = []
        for dependency, entry in zip(manifest, _saved_sequence(payload["recorded"], len(manifest))):
            raw_stat, names = _saved_sequence(entry, 2)
            saved_stat = _saved_stat(raw_stat)
            if saved_stat[0] != dependency[0] or (not dependency[1] and names is not None):
                raise ValueError("Invalid discovery record")
            recorded.append((saved_stat, None if names is None else _saved_strings(names)))
        candidates = []
        identifiers: set[str] = set()
        for item in _saved_sequence(payload["candidates"]):
            if not isinstance(item, dict) or set(item) != {"name", "description", "triggers", "documents", "anti_triggers", "category", "directory", "head", "unique"}:
                raise ValueError("Invalid discovery candidate")
            if not all(isinstance(item[field], str) for field in ("name", "description", "category", "directory", "head")) or type(item["unique"]) is not bool:
                raise ValueError("Invalid discovery candidate text")
            if not item["name"] or item["name"] in identifiers:
                raise ValueError("Invalid discovery candidate identity")
            identifiers.add(item["name"])
            documents = []
            paths: set[str] = set()
            for document in _saved_sequence(item["documents"]):
                if not isinstance(document, dict) or set(document) != {"path", "identity", "text", "start"}:
                    raise ValueError("Invalid discovery document")
                if not all(isinstance(document[field], str) for field in ("path", "identity", "text")):
                    raise ValueError("Invalid discovery document text")
                if (document["path"] in paths or not document["identity"]
                        or type(document["start"]) is not int or not 0 <= document["start"] <= len(document["text"])):
                    raise ValueError("Invalid discovery document bounds")
                paths.add(document["path"])
                documents.append(SkillDocument(**document))
            if "" not in paths:
                raise ValueError("Missing discovery main document")
            candidates.append(SkillCandidate(item["name"], item["description"], _saved_strings(item["triggers"]),
                                             tuple(documents), _saved_strings(item["anti_triggers"]), item["category"],
                                             item["directory"], item["head"], item["unique"]))
        return key, tuple(manifest), tuple(recorded), tuple(candidates)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, RecursionError) as error:
        logger.warning("skill_discovery cache_rejected: %s", type(error).__name__)
        return None


def _scope_suffix(kind: str, scope: Collection[str]) -> str:
    """File-name suffix for a scope that changes which skills there are: "" for an empty one, else a
    digest of it. A session inside a trusted *project* discovers more skills than the background
    worker. A process in which a plugin did not load, or loaded before an update gave it another
    skill, has other *plugins* skills. In one file, each side would undo the other's rows."""
    if not scope:
        return ""
    digest = sha256("\n".join(sorted(scope)).encode("utf-8")).hexdigest()[:16]
    return f"-{kind}-{digest}"


def _main_checkout(root: Path) -> Path:
    """The main checkout of a linked git worktree at *root*, else *root*. Only a cache key: trust
    is decided by core before any project skill directory reaches this plugin."""
    try:
        line = (root / ".git").read_text(encoding="utf-8-sig").splitlines()[0]
    except (OSError, UnicodeDecodeError, IndexError):
        return root
    if not line.startswith("gitdir:"):
        return root
    admin = Path(line[len("gitdir:"):].strip())
    admin = (admin if admin.is_absolute() else root / admin).resolve()
    if admin.parent.name == "worktrees" and admin.parent.parent.name == ".git":
        return admin.parent.parent.parent
    return root


def _index_path(home: Path, project: Sequence[str], candidates: Sequence[SkillCandidate]) -> Path:
    """The semantic index for *candidates* in *project*'s scope under *home* (the profile's own scope
    when empty).

    Every worktree of one repo shares that repo's index, keyed by the main checkout of the
    session's project root: a Kanban card gets a fresh worktree, and a per-worktree index would
    rebuild the whole library each time and leave one large file per card. The key ignores which
    skill directories a branch has or where they resolve. Rows are keyed by content identity, so
    worktrees with the same skills reuse them."""
    repo = project
    if project:
        from agent.skill_utils import find_project_root

        root = find_project_root()
        repo = [str(_main_checkout(root))] if root is not None else project
    plugins = [item.name for item in candidates if ":" in item.name]
    scope = _scope_suffix("project", repo) + _scope_suffix("plugins", plugins)
    return home / f"cache/skills/semantic_index-v{_LAYOUT}{scope}.sqlite"


def _cached_discovery(project: tuple[str, ...]):
    if not project:
        return _CANDIDATE_CACHE
    entry = _PROJECT_CANDIDATE_CACHE.pop(project, None)
    if entry is not None:
        _PROJECT_CANDIDATE_CACHE[project] = entry  # most recently used scopes are evicted last
    return entry


def _store_discovery(project: tuple[str, ...], entry) -> None:
    global _CANDIDATE_CACHE
    if project:
        _PROJECT_CANDIDATE_CACHE.pop(project, None)
        _PROJECT_CANDIDATE_CACHE[project] = entry
        while len(_PROJECT_CANDIDATE_CACHE) > _PROJECT_CACHE_LIMIT:
            _PROJECT_CANDIDATE_CACHE.pop(next(iter(_PROJECT_CANDIDATE_CACHE)))
    else:
        _CANDIDATE_CACHE = entry


def _above(path: str, folders: Collection[str]) -> list[str]:
    """Those of *folders* that are *path* or hold it, nearest first."""
    found = []
    while path != (parent := os.path.dirname(path)):
        if path in folders:
            found.append(path)
        path = parent
    return found


def _inside(rows: Mapping[tuple, tuple], folders: Collection[str]) -> dict[tuple, tuple]:
    """Those of *rows* that describe one of *folders* or something in it."""
    within = tuple(f"{folder}/" for folder in folders)
    return {row: state for row, state in rows.items() if f"{row[0]}/".startswith(within)}


def _reread(item: SkillCandidate, *, body: bool, references: bool) -> SkillCandidate | None:
    """*item* with the text its files hold now; None when its SKILL.md changed above the body."""
    from tools.skills_tool import _parse_frontmatter, _read_skill_text, _skill_reference_documents

    def document(path: str, text: str, start: int) -> SkillDocument:
        return SkillDocument(path, sha256(text.encode("utf-8")).hexdigest(), text, start)

    folder = Path(item.directory)
    main, *others = item.documents
    if body:
        text = _read_skill_text(folder / "SKILL.md")
        frontmatter, own = _parse_frontmatter(text)
        if _head_digest(text, own) != item.head or not frontmatter.get("description"):
            return None  # without a description in the frontmatter, native discovery takes it from the body
        main = document("", main.text[:main.start] + own, main.start)
    if references:
        known = {other.path: other for other in others}
        others = [
            known[path] if path in known and known[path].text == text
            else document(path, text, len(text) - len(_parse_frontmatter(text)[1]))
            for path, text in _skill_reference_documents(item.name, folder)
        ]
    return replace(item, documents=(main, *others))


_Discovery = tuple[object, tuple[tuple, ...], tuple, tuple[SkillCandidate, ...]]


def _updated(entry: _Discovery, roots: Collection[str], *, spoiled: bool = False) -> _Discovery | None:
    """*entry* brought up to date when all that changed since is text of skills that it lists: the
    body of a SKILL.md, or files under a skill's ``references``. Native discovery takes everything
    else it says about a skill from the frontmatter and the folder names, so such an edit replaces
    documents and nothing more. None for anything else, or when in doubt: that needs native
    discovery. Raises ``SkillLibraryChanging`` when one of those skills was edited meanwhile.

    A *spoiled* entry comes from a scan during which the library changed. It can hold what was there
    for a moment only, or frontmatter that is half old and half new. So nothing but files under
    ``references`` may differ, and all of that skill's are read again."""
    key, manifest, recorded, candidates = entry
    skill_files = {path for path, is_dir, _full in manifest if not is_dir and os.path.basename(path) == "SKILL.md"}
    folders = {os.path.dirname(path) for path in skill_files}
    # Only files without a rival for a name, and only folders that supply one listed skill: an edit
    # elsewhere can change which skills there are, or concerns more than one of them.
    shared = Counter(item.directory for item in candidates)
    listed = {item.directory: index for index, item in enumerate(candidates) if item.unique and shared[item.directory] == 1}
    rows = dict(zip(manifest, recorded))
    bodies: set[str] = set()
    references: set[str] = set()
    for row, (before, names) in zip(manifest, recorded):
        path, is_dir, full = row
        now = _stat_key(path)
        if now == before:
            continue
        if full:
            return None  # a trusted project, where native discovery checks each file
        owners = _above(path, folders)
        inside = {folder for folder in owners if f"{path}/".startswith(f"{folder}/references/")}
        if spoiled and not inside and not _for_bookkeeping(path, roots):
            return None
        entries = _relevant_entries(path, full) if is_dir else None
        if is_dir and entries == names and _same_place(now, before) and not (spoiled and inside):
            rows[row] = (now, names)  # what is inside has rows of its own, also behind a link
            continue
        if before[-1] is not None:
            return None  # a link, or nothing, before
        gone = now[1] == "missing"
        if not gone and (now[-1] is not None or now[6:] != before[6:] or (is_dir and not _same_place(now, before))):
            return None  # other rights, a link, or another folder in its place
        if inside and inside <= listed.keys() and path not in skill_files:
            references |= inside
        elif path in skill_files and not inside and not gone and owners[0] in listed:
            bodies.add(owners[0])
            rows[row] = (now, None)
        elif is_dir and path in listed and set(entries or ()) ^ set(names or ()) == {"references"}:
            references.add(path)
            rows[row] = (now, entries)
        else:
            return None
    if references:
        trees = [f"{folder}/references" for folder in references]
        within = tuple(f"{tree}/" for tree in trees)
        rows = {row: state for row, state in rows.items() if not f"{row[0]}/".startswith(within)}
        found = _dependency_manifest([tree for tree in trees if os.path.lexists(tree)], set())
        states = _record(found)
        if any(state[-1] is not None for state, _names in states):
            return None  # a link, which native discovery may not follow, or something that is gone again
        rows.update(zip(found, states))
        if skill_files != {path for path, is_dir, _full in rows if not is_dir and os.path.basename(path) == "SKILL.md"}:
            return None
    result = list(candidates)
    for folder in bodies | references:
        try:
            item = _reread(result[listed[folder]], body=folder in bodies, references=folder in references)
        except Exception:  # native discovery reports what is wrong with the file
            return None
        if item is None:
            return None
        result[listed[folder]] = item
    # A writer at work on one of these skills: its text just read may be gone again, or no longer be
    # one to serve. An edit elsewhere is newer than what is recorded here, so the next look finds it.
    read = _inside(rows, bodies | references)
    if changed := _unwatched(tuple(read), tuple(read.values())) or _scan_change(tuple(read), tuple(read.values()), roots):
        raise SkillLibraryChanging(f"{changed} changed while its text was read; retry shortly")
    if _library_state()[0] != key:
        return None
    return key, tuple(rows), tuple(rows.values()), candidates if result == list(candidates) else tuple(result)


def _updated_between_edits(
    entry: _Discovery, roots: Collection[str], *, spoiled: bool = False,
) -> _Discovery | None:
    """`_updated`, tried again when the same skill is edited meanwhile. After the third time the
    caller has to wait: native discovery takes longer, so the same writer would spoil that as well."""
    for _attempt in range(2):
        with suppress(SkillLibraryChanging):
            return _updated(entry, roots, spoiled=spoiled)
    return _updated(entry, roots, spoiled=spoiled)


def _save_discovery(path: Path, entry: _Discovery) -> None:
    from utils import atomic_json_write

    key, manifest, recorded, candidates = entry
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": _LAYOUT, "key": key, "manifest": manifest,
                   "recorded": recorded, "candidates": [asdict(item) for item in candidates]}
        atomic_json_write(path, {**payload, "digest": _discovery_digest(payload)})
        _SAVED_STATE[str(path)] = _stat_key(str(path))
    except Exception as error:
        logger.warning("skill_discovery cache_write_failed: %s", type(error).__name__)
    _remove_abandoned_saves(path.parent)


def _remove_abandoned_saves(folder: Path) -> None:
    """Delete what processes left behind that ended while they saved, whatever version they ran.
    Such a process cannot do it itself: the save runs in a daemon thread, and a short command can be
    over before it is done. Each file is as large as the whole saved discovery."""
    for unfinished in folder.glob(".discovery*.tmp"):
        try:
            if time.time() - unfinished.stat().st_mtime > _ABANDONED_SECONDS:
                unfinished.unlink()
                logger.info("skill_discovery removed_unfinished: %s", unfinished.name)
        except FileNotFoundError:  # another process removed or finished it
            continue
        except OSError as error:
            logger.warning("skill_discovery remove_unfinished_failed: %s", type(error).__name__)


def _candidates() -> tuple[SkillCandidate, ...]:
    """Native fresh discovery, reused only while every dependency is provably unchanged.

    The dependency manifest is recorded around a full discovery; a later query re-stats those
    exact paths (no directory walk). When only text of known skills changed since, that text is
    read again (see `_updated`). Any other difference -- an added, removed or renamed skill, new
    frontmatter, a permission change, a new root, config or platform rule -- runs full native
    discovery again before anything is served."""
    home = get_hermes_home()
    key, roots = _library_state()
    project = tuple(key[1])
    cached = _cached_discovery(project)
    if cached is not None and cached[0] == key and _still_valid(cached[1], cached[2]):
        return cached[3]
    with _DISCOVERY_LOCK:
        cached = _cached_discovery(project)
        if cached is not None and cached[0] == key and _still_valid(cached[1], cached[2]):
            return cached[3]
        started = time.monotonic()
        entry = _updated_between_edits(cached, roots) if cached is not None and cached[0] == key else None
        # A project scope keeps discovery in memory only: each Kanban card is a new process in a new
        # worktree, so a saved file would never be read again and would leave one per card.
        plugins = _scope_suffix("plugins", [name for name, _path in key[2]])
        path = home / f"cache/skills/discovery-v{_LAYOUT}{plugins}.json"
        state = _stat_key(str(path))
        if entry is None and not project and (cached is None or _SAVED_STATE.get(str(path)) != state):
            saved = _read_discovery(path)
            _SAVED_STATE[str(path)] = state
            if saved is not None and saved[0] == key:
                with suppress(SkillLibraryChanging):
                    entry = saved if _still_valid(saved[1], saved[2]) else _updated_between_edits(saved, roots)
            if saved is not None and entry is None:
                logger.info("skill_discovery cache_rejected: stale")
        if entry is not None:
            _store_discovery(project, entry)
            logger.info("skill_discovery updated ms=%.1f", (time.monotonic() - started) * 1000)
            if not project and (state[1] == "missing" or time.time() - state[3] / 1e9 > _SAVE_SECONDS):
                _save_discovery(path, entry)
            return entry[3]
        full_roots = {str(p) for p in key[1]}
        root_set = set(roots)
        result: tuple[SkillCandidate, ...] = ()
        for attempt in (1, 2):
            failure: SkillDiscoveryFailed | None = None
            # Wait for any other profile's scan first, so this scan's window holds only itself.
            with _SCAN_LOCK, _short_switch_interval():
                started = time.monotonic()
                manifest = _dependency_manifest(roots, full_roots)
                before = _record(manifest)
                try:
                    result = _discover_candidates()
                except SkillDiscoveryFailed as error:
                    failure = error
                unwatched = _unwatched(manifest, before)
                changed = unwatched or _scan_change(manifest, before, root_set)
            if changed is None and _library_state()[0] != key:
                changed = "<library roots or configuration>"
            entry = (key, manifest, before, result)
            if changed is not None and failure is None and unwatched is None:
                # On a busy library some reference file is edited during nearly every scan.
                with suppress(SkillLibraryChanging):
                    if (completed := _updated_between_edits(entry, roots, spoiled=True)) is not None:
                        entry, changed = completed, None
            if changed is not None:
                logger.info("skill_discovery scan_discarded attempt=%d ms=%.1f changed=%s",
                            attempt, (time.monotonic() - started) * 1000, changed)
                # A writer that moved files mid-scan (a skill_manage batch rollback renames the
                # skill aside and copies it back) can also make native discovery see an entry
                # vanish, so a failed scan of a moving library is retried, not reported.
                continue
            if failure is not None:
                raise failure  # the library held still: a real defect
            _store_discovery(project, entry)
            logger.info("skill_discovery scanned ms=%.1f", (time.monotonic() - started) * 1000)
            if not project:
                _save_discovery(path, entry)
            return entry[3]
        # The library kept changing through every attempt: the last scan may mix old and new
        # files, and indexing it could delete rows that are still valid. Fail closed.
        raise SkillLibraryChanging("Skill library changed during discovery; retry shortly")


def _candidates_current(candidates: tuple[SkillCandidate, ...], names: Collection[str] | None) -> bool:
    """True when discovery would still return *candidates* (no re-discovery). With *names*, when it
    would still read the same in those skills: an edit to another one can wait for the next refresh."""
    try:
        key, _roots = _library_state()
    except Exception:
        return False
    cached = _cached_discovery(tuple(key[1]))
    if cached is None or cached[3] is not candidates or cached[0] != key:
        return False
    rows = dict(zip(cached[1], cached[2]))
    if names is not None:
        rows = _inside(rows, {item.directory for item in candidates if item.name in names})
    return _still_valid(tuple(rows), tuple(rows.values()))


# (the phrase as a plain-text prefilter, its pattern); the prefilter is None when case folding could
# make it miss a match.
_Phrase = tuple[str | None, re.Pattern[str]]
_Triggers = tuple[tuple[SkillCandidate, tuple[_Phrase, ...]], ...]
# re.IGNORECASE equates these characters with an ASCII letter; str.lower() alone does not.
_CASE_FOLD = str.maketrans({"\u0130": "i", "\u0131": "i", "\u017f": "s", "\u212a": "k"})


@lru_cache(maxsize=16384)
def _phrase(text: str) -> _Phrase:
    pattern = re.compile(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])", re.IGNORECASE)
    return text.lower() if text.isascii() else None, pattern


def _compiled_triggers(candidates: tuple[SkillCandidate, ...]) -> _Triggers:
    """Each skill's name and declared triggers as whole-phrase patterns, compiled once per
    candidate set. Only inline skill_query reads this cache; turns use their snapshot's."""
    cached = _TRIGGER_CACHE.get("value")
    if cached is not None and cached[0] is candidates:
        return cached[1]
    compiled = tuple((item, tuple(map(_phrase, (item.name, *item.triggers)))) for item in candidates)
    _TRIGGER_CACHE["value"] = (candidates, compiled)
    return compiled


_TRIGGER_CACHE: dict[str, tuple[tuple[SkillCandidate, ...], _Triggers]] = {}


def _exact_hits(triggers: _Triggers, text: str) -> dict[str, str]:
    """Every skill whose name or declared trigger occurs in *text*, in library order, with why:
    ``trigger "<phrase>"`` for its first declared trigger found, else ``name``.

    A declared trigger is a deliberate phrase. A name like ``setup`` or ``quality`` is an ordinary
    word, so Jev has to confirm a hit on the name alone. Thousands of phrases are searched on every
    turn: the plain substring test rejects nearly all of them before a pattern runs."""
    folded = text.translate(_CASE_FOLD).lower()

    def found(phrase: _Phrase) -> bool:
        plain, pattern = phrase
        return (plain is None or plain in folded) and pattern.search(text) is not None

    hits: dict[str, str] = {}
    for item, (name, *declared) in triggers:
        phrase = next((trigger for trigger, compiled in zip(item.triggers, declared) if found(compiled)), None)
        if phrase is not None:
            hits[item.name] = f"trigger {json.dumps(phrase, ensure_ascii=False)}"
        elif found(name):
            hits[item.name] = "name"
    return hits


def _skill_files(names: Sequence[str]) -> dict[str, tuple[Path, bool]]:
    """The SKILL.md native discovery read for each name, located exactly as
    ``_fresh_skill_metadata`` locates it: the plugin registry for qualified names, else the
    one-pass unambiguous resolver, else full native ``locate_skill`` resolution. The listing
    carries no path and no frontmatter beyond triggers, and anti-triggers live there. The flag tells
    the files that no other file rivals for a name, so that an edit cannot win or lose them one."""
    from hermes_cli.plugins import get_plugin_manager
    from tools.skills_tool import _fresh_unambiguous_resolver

    from agent.skill_utils import TIER_PROJECT

    roots, _active = skill_search_dirs()
    directories = [directory for _tier, directory in roots]
    project_dirs = [directory for tier, directory in roots if tier == TIER_PROJECT]
    manager = get_plugin_manager()
    resolve = _fresh_unambiguous_resolver(project_dirs, directories)
    found: dict[str, tuple[Path, bool]] = {}
    for name in names:
        path = manager.find_plugin_skill(name) if ":" in name else None
        unique = False
        if path is None:
            hit = resolve(name)
            # A SKILL.md answers to its folder's name as well as to its own, and where another file
            # claims either, native discovery compares their whole text.
            unique = hit is not None and resolve(hit[0].name) is not None
            if hit is None:
                error, _directory, located = locate_skill(name, None, roots)
                hit = (None, located) if error is None and located is not None else None
            path = hit[1] if hit is not None else None
        if path is None:
            # Discovery listed this name moments ago; losing it now is a concurrent write.
            raise SkillLibraryChanging(f"Skill {name!r} moved during discovery; retry shortly")
        found[name] = Path(path), unique
    return found


def _anti_trigger_phrases(name: str, frontmatter: Mapping[str, object]) -> tuple[str, ...]:
    """``metadata.hermes.anti_triggers`` (or ``anti-triggers``), else the top-level key, lowercased
    and stripped. A malformed value is ignored with a warning: failing discovery over it would stop
    every recommendation for the whole library."""
    metadata = frontmatter.get("metadata")
    hermes = metadata.get("hermes") if isinstance(metadata, dict) else None
    sources = (hermes, frontmatter) if isinstance(hermes, dict) else (frontmatter,)
    value = next(
        (source[key] for source in sources for key in ("anti_triggers", "anti-triggers")
         if source.get(key) is not None),
        None,
    )
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        logger.warning("hermes-skill-resolver skill=%s anti_triggers is not a list of text (%s); ignored", name, type(value).__name__)
        return ()
    return tuple(dict.fromkeys(phrase for phrase in (item.strip().lower() for item in value) if phrase))


def _head_digest(text: str, body: str) -> str:
    return sha256(text.removesuffix(body).encode("utf-8")).hexdigest()


def _discover_candidates() -> tuple[SkillCandidate, ...]:
    from tools.skills_tool import _parse_frontmatter, _read_skill_text

    payload = json.loads(skills_list(fresh=True))
    if not isinstance(payload, dict):
        raise SkillDiscoveryFailed("Native skill discovery returned an invalid payload")
    if payload.get("success") is not True:
        raise SkillDiscoveryFailed(_discovery_error(payload))
    rows = payload.get("skills")
    if not isinstance(rows, list):
        raise SkillDiscoveryFailed("Native skill metadata must be a list")
    if not all(isinstance(row, dict) and isinstance(row.get("name"), str) for row in rows):
        raise SkillDiscoveryFailed("Native skill metadata must be objects with a text name")
    files = _skill_files([row["name"] for row in rows])
    result: list[SkillCandidate] = []
    for row in rows:
        name, description, triggers, documents = (
            row.get(key) for key in ("name", "description", "triggers", "documents")
        )
        if not isinstance(name, str) or not isinstance(description, str):
            raise SkillDiscoveryFailed("Native skill metadata has invalid text fields")
        if not isinstance(triggers, list) or not all(
            isinstance(trigger, str) for trigger in triggers
        ):
            raise SkillDiscoveryFailed("Native skill metadata has invalid triggers")
        if not isinstance(documents, list) or not documents:
            raise SkillDiscoveryFailed("Native skill metadata has no indexable documents")
        try:
            file, unique = files[name]
            text = _read_skill_text(file)
            frontmatter, skill_body = _parse_frontmatter(text)
        except OSError as error:
            raise SkillLibraryChanging(f"Skill {name!r} became unreadable during discovery ({type(error).__name__})") from error
        parsed: list[SkillDocument] = []
        for document in documents:
            if not isinstance(document, dict):
                raise SkillDiscoveryFailed("Native skill document must be an object")
            path, identity, body = (
                document.get(key) for key in ("path", "identity", "text")
            )
            if (
                not isinstance(path, str)
                or not isinstance(identity, str)
                or not identity
                or not isinstance(body, str)
            ):
                raise SkillDiscoveryFailed("Native skill document has invalid fields")
            # The record ends with the SKILL.md body; a reference's own frontmatter is stripped
            # the way native parsing strips it (the body is always a suffix of the text).
            own = skill_body if path == "" else _parse_frontmatter(body)[1]
            if not body.endswith(own):
                raise SkillLibraryChanging(f"Skill {name!r} changed during discovery; retry shortly")
            parsed.append(SkillDocument(path, identity, body, len(body) - len(own)))
        result.append(
            SkillCandidate(
                name, description, tuple(triggers), tuple(parsed),
                _anti_trigger_phrases(name, frontmatter),
                row.get("category") if isinstance(row.get("category"), str) else "",
                str(file.parent), _head_digest(text, skill_body), unique,
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class _Snapshot:
    """What turns serve: one candidate set, its compiled trigger patterns and the generation built
    for exactly that set, published together by the background worker so a turn never pairs a
    skill with another set's vectors and never compiles a pattern. Without a Voyage key the worker
    publishes no generation, and nothing is ranked by its text."""

    candidates: tuple[SkillCandidate, ...]
    triggers: _Triggers
    generation: _Generation | None
    published: float  # time.monotonic()
    passages: _Passages
    descriptions: Mapping[str, str]
    anti_triggers: _AntiTriggers
    sweep: tuple[tuple[str, str], ...]  # every skill with Jev's question about it, ready to send


_EXCERPT_MARGIN = 500


@dataclass(frozen=True)
class _Passage:
    """One indexed document as the reranker and the Jev check read it, redacted. ``document.text``
    is the string the candidate already holds, so a passage copies no text."""

    name: str
    description: str
    document: SkillDocument

    def body(self, limit: int) -> str:
        """The document's own text after YAML frontmatter, first *limit* characters. The scrub
        reads past the excerpt, so a credential that its end would cut in half is still whole."""
        start = self.document.start
        return redact_library(self.document.text[start:start + limit + _EXCERPT_MARGIN])[:limit]

    def rerank_text(self, limit: int) -> str:
        path = self.document.path
        where = f"Reference file: {path}\n\n" if path else "Main skill file\n\n"
        return redact_library(f"Skill: {self.name}\nSkill description: {self.description}\n{where}") + self.body(limit)


_Passages = Mapping[tuple[str, str], _Passage]  # (skill, document path) -> passage


def _passages(candidates: Sequence[SkillCandidate]) -> dict[tuple[str, str], _Passage]:
    return {
        (item.name, document.path): _Passage(item.name, item.description, document)
        for item in candidates for document in item.documents
    }


def _snapshot(candidates: tuple[SkillCandidate, ...], generation: _Generation | None) -> _Snapshot:
    return _Snapshot(
        candidates, _compiled_triggers(candidates), generation, time.monotonic(), _passages(candidates),
        {item.name: item.description for item in candidates}, _anti_index(candidates), sweep_questions(candidates),
    )


# Latest snapshot per profile, keyed by ``hermes_home_key``. Replaced by a single assignment, so a
# turn reads either the previous pair or the new one, never a mix.
_SNAPSHOTS: dict[str, _Snapshot] = {}
# The error of a profile's latest failed background discovery, cleared by its next successful one.
# skill_query reports it instead of serving the retained snapshot, so a broken library stays loud
# for explicit queries while turns keep serving.
_DISCOVERY_ERRORS: dict[str, str] = {}


def rerank_document(name: str, path: str = "", doc_chars: int = 2000) -> str | None:
    """The rerank text turns send for skill *name*'s document *path* ("" is the main skill file)
    at ``rerank.doc_chars`` = *doc_chars*, from this profile's published snapshot (None before the
    first snapshot or for a document it does not hold). With ``semantic.rerank_scores`` it lets an
    offline evaluation rerank exactly the pool a turn would."""
    snapshot = _SNAPSHOTS.get(hermes_home_key())
    passage = None if snapshot is None else snapshot.passages.get((name, path))
    return None if passage is None else passage.rerank_text(doc_chars)


def _match(document: str) -> str:
    """The skill_view ``file_path`` for an indexed document; "" is the skill record itself."""
    return document or "SKILL.md"


_AntiTriggers = tuple[tuple[str, tuple[str, ...]], ...]


def _anti_index(candidates: Sequence[SkillCandidate]) -> _AntiTriggers:
    return tuple((item.name, item.anti_triggers) for item in candidates if item.anti_triggers)


def _current_message(text: str) -> str:
    """What the human typed this turn. A gateway channel backfill precedes ``[New message]``, so
    only the text after the last marker is the current message."""
    return text.rsplit("[New message]", 1)[-1].strip()


# Assistant content parts that hold model reasoning rather than the answer the human saw.
_REASONING_PARTS = frozenset({"reasoning", "thinking", "redacted_thinking"})

# A message that approves or continues the action the previous answer proposed: its task is in that
# answer even when Jev cannot say so. Native TRIVIAL_PROMPT_RE names every bare acknowledgement,
# approving or not ("no", "thanks", "hi"), and omits the explicit approvals ("Approved"). Anchored
# like the native pattern: the whole message is the phrase plus punctuation, so "Do not send it"
# and "Remove the deadline and send it" are no approvals.
_APPROVAL_RE = re.compile(
    r"^(?:yes|y|yep|yeah|ok|okay|sure|approved|approve|confirmed|agreed|continue|go ahead|do it|proceed|lgtm)"
    r"[\W_]*$",
    re.IGNORECASE,
)


def _approves(message: str) -> bool:
    return _APPROVAL_RE.match(message.strip()) is not None


# The gateway names the speaker in a shared multi-user session with a leading ``[name] `` on the
# message it hands the agent (native ``_prefix_inbound_sender_context``); no structured field
# carries the name to the hook or the history row, so this anchored tag is the only boundary.
_SENDER_TAG_RE = re.compile(r"^\[[^\n]*?\] ")


# Hermes puts a skill's whole text in the message when a session or a card preloads it, a channel
# auto-loads it, a scheduled job names it or someone invokes it, and one of these can hold another.
# So each skill's block is cut out where it stands, whatever surrounds it. A block opens with a note
# on its own line, which may follow the sender's tag; the first note of a bundle lists its skills.
_SKILL_NOTE_RE = re.compile(
    r"^(?:\[[^\n]*?\] )??(?:"
    r"\[IMPORTANT: The user has invoked the [^\n]* skill bundle, loading [^\n]*\]\n\n"
    r"(?:Bundle: [^\n]*\n)?Skills loaded: (?P<bundle>[^\n]+)"
    r'|\[IMPORTANT: The user has invoked the "(?P<invoked>[^"\n]+)" skill, [^\n]*The full skill content is loaded below\.\]'
    r'|\[IMPORTANT: The user launched this CLI session with the "(?P<preloaded>[^"\n]+)" skill preloaded\.[^\n]*\]'
    r'|\[IMPORTANT: The "(?P<auto>[^"\n]+)" skill is auto-loaded\.[^\n]*\]'
    r'|\[Loaded as part of the (?:"[^"\n]*" skill bundle|stacked skill invocation "[^"\n]*")\.\]'
    r")$",
    re.MULTILINE,
)
# What closes a block: the directory footer with up to three optional parts after it.
_SKILL_FOOTER_RE = re.compile(
    r"^\[Skill directory: [^\n]*\]\n[^\n]*then run them with the terminal tool using the absolute path\."
    r"(?:\s*\[Skill config \(.*?\n\])?(?:\s*\[Skill setup note: .*?\](?=\n\n|\Z))?"
    r"(?:\s*\[This skill has supporting files.*?/scripts/foo\.js`\)\.)?",
    re.MULTILINE | re.DOTALL,
)
_INVOCATION_LABEL = "The user has provided the following instruction alongside the skill invocation: "
_BUNDLE_LABEL = "\nUser instruction: "
_RUNTIME_NOTE_RE = re.compile(r"\n\n\[Runtime note: .*\Z", re.DOTALL)


def _typed_text(user_message: str) -> tuple[str, list[tuple[str, ...]]]:
    """(the current message without the skill text Hermes put in it, the skills that text belongs
    to: for each, the name in its note and the one its own text declares, see `_listed_names`).
    The text is "" when the message holds nothing but skills."""
    from tools.skills_tool import _parse_frontmatter

    kept: list[str] = []
    carried: list[tuple[str, ...]] = []
    at, label = 0, user_message.rfind(_INVOCATION_LABEL)
    note = _SKILL_NOTE_RE.search(user_message)
    while note is not None:
        following = _SKILL_NOTE_RE.search(user_message, note.end())
        kept.append(user_message[at:note.start()])
        if note["bundle"]:
            # The names, the author's instruction and the person's, then the first skill.
            at = following.start() if following else len(user_message)
            kept.append(user_message[note.end():at].partition(_BUNDLE_LABEL)[2])
            carried += [(name,) for name in note["bundle"].split(", ")]
        else:
            # A scheduled job's skills have no footer: there the next note or the label ends them.
            footer = _SKILL_FOOTER_RE.search(user_message, note.end())
            ends = [(footer.start(), footer.end())] if footer else []
            ends += [(start, start) for start in (following.start() if following else -1, label) if start >= note.end()]
            if not ends:
                at = note.start()
                break  # nothing marks where this skill stops
            at = min(ends)[1]
            if given := note["invoked"] or note["preloaded"] or note["auto"]:
                declared = _parse_frontmatter(user_message[note.end():at].lstrip())[0].get("name")
                carried.append((given, declared) if isinstance(declared, str) else (given,))
        note = _SKILL_NOTE_RE.search(user_message, at)
    text = "".join([*kept, user_message[at:]])
    if carried:
        text = _RUNTIME_NOTE_RE.sub("", text.replace(_INVOCATION_LABEL, ""))
    return _current_message(text), carried


def _listed_names(carried: Iterable[tuple[str, ...]], listed: Container[str]) -> list[str]:
    """One name per carried skill: the first of its names that the library lists, else the one in
    its note. A scheduled job can attach a skill by its folder, and the note then gives that."""
    return list(dict.fromkeys(next((name for name in names if name in listed), names[0]) for names in carried))


def _previous_assistant_message(history: object, session_id: str) -> str:
    """The latest final answer the human saw before this turn's message, redacted for transmission
    ("" when there is none). An approval names no task of its own; the action it approves is in
    this answer.

    The current message is the last human row (native ``human_view``). Rows before it that are not
    a final answer are skipped: tool calls and their commentary, tool results, compaction summaries,
    runtime notices (any ``display_kind``), synthetic rows (native ``*_synthetic`` flags) and rows
    explicitly tagged with another session. Reasoning parts and inline think blocks are removed
    (native ``strip_think_blocks``). Credentials are redacted here, before the text can reach the
    embedding, rerank or Jev request."""
    from agent.agent_runtime_helpers import strip_think_blocks
    try:  # Current Hermes keeps both message rules in session_rules.turns.
        from session_rules.turns import flatten_message_text, is_compaction_summary_message
    except ImportError:  # older Hermes cores
        from agent.context_compressor import is_compaction_summary_message
        from agent.message_content import flatten_message_text
    from agent.retrieval_query import human_view

    if not isinstance(history, list):
        return ""
    current = next((index for index in range(len(history) - 1, -1, -1) if human_view(history[index]) is not None), 0)
    for row in reversed(history[:current]):
        if (
            not isinstance(row, dict) or row.get("role") != "assistant" or row.get("tool_calls")
            or row.get("display_kind") or is_compaction_summary_message(row)
            or any(key.endswith("_synthetic") and row[key] for key in row)
            or row.get("session_id", session_id) != session_id
        ):
            continue
        content = row.get("content")
        if isinstance(content, list):
            content = [
                part for part in content
                if not (isinstance(part, dict) and str(part.get("type", "")).lower() in _REASONING_PARTS)
            ]
        text = strip_think_blocks(None, flatten_message_text(content, sep=""))
        if text.strip():
            return redact(text)  # the answer as seen, whitespace included: only credentials change
    return ""


def _write_receipt(home: Path, record: Mapping[str, object], decisions: Collection[_Decision]) -> None:
    """Store one turn's receipt as ``<home>/cache/scratch/skill-recommendation-<id>/receipt.json``:
    *record*, and one row of ``skills`` per decision.

    Each receipt is its own top-level scratch entry so native scratch retention (an entry goes
    24h after its last write) bounds storage; nothing here deletes. All of it is redacted with
    its structure before it is serialized: a field the native classifier names as a credential
    (``password``, ``token``, ``*_api_key``...) is masked whole, since an opaque value under it has
    no shape a text scrub can key on; every other string, keys included, gets the text scrub.
    Every path component is opened without following links and the entry is created exclusively,
    so a planted symlink fails the write (OSError) instead of redirecting it or a chmod; the entry
    is 0700 and the file 0600 whatever the scratch directory's own mode."""
    from agent.redact import is_secret_field_name

    def redacted(value: object) -> object:
        if isinstance(value, str):
            return redact(value)
        if isinstance(value, Mapping):
            return {
                redact(str(key)): "***" if is_secret_field_name(key) else redacted(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [redacted(item) for item in value]
        return value

    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise OSError("receipts need no-follow directory descriptors, which this platform lacks")
    skills = [
        {key: redact_library(value) if isinstance(value, str) else value for key, value in asdict(decision).items()}
        for decision in decisions
    ]
    data = json.dumps({**{key: redacted(value) for key, value in record.items()}, "skills": skills}, ensure_ascii=False).encode("utf-8")
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptors = [os.open(home, os.O_RDONLY | os.O_DIRECTORY)]  # the profile root is trusted as configured
    try:
        for name in ("cache", "scratch"):
            try:
                os.mkdir(name, 0o700, dir_fd=descriptors[-1])
            except FileExistsError:
                pass
            descriptors.append(os.open(name, directory, dir_fd=descriptors[-1]))
        entry = f"skill-recommendation-{uuid.uuid4().hex}"
        os.mkdir(entry, 0o700, dir_fd=descriptors[-1])
        descriptors.append(os.open(entry, directory, dir_fd=descriptors[-1]))
        os.fchmod(descriptors[-1], 0o700)
        fd = os.open(
            "receipt.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=descriptors[-1],
        )
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(data)
    except NotImplementedError as error:
        raise OSError("receipts need no-follow directory descriptors, which this platform lacks") from error
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _keep_receipt(home: Path, record: Mapping[str, object], decisions: Collection[_Decision]) -> None:
    """Store a receipt beside the turn: redacting and writing it takes longer than the rest of the
    plugin's own work. A failure only warns: the turn already has its answer."""

    def write() -> None:
        try:
            _write_receipt(home, record, decisions)
        except Exception as error:  # nothing waits for this thread, so the log is where a failure shows
            logger.warning("skill_recommendation receipt_failed: %s", type(error).__name__)

    # The host runs hooks on daemon threads, and a thread inherits that. A one-shot process would
    # exit with its receipt half done.
    thread = threading.Thread(
        target=contextvars.copy_context().run, args=(write,), name="hermes-skill-resolver-receipt", daemon=False,
    )
    try:
        thread.start()
    except RuntimeError as error:  # out of threads, or the interpreter is shutting down
        logger.warning("skill_recommendation receipt_failed: %s", type(error).__name__)


def _anti_triggered(index: _AntiTriggers, text: str) -> set[str]:
    """Skills with an anti-trigger phrase inside *text*'s current message."""
    lowered = _current_message(text).lower()
    return {name for name, phrases in index if any(phrase in lowered for phrase in phrases)}


def _loaded_skills(history: object, listed: Container[str]) -> set[str]:
    """Skills whose complete instructions this conversation already holds: an earlier message
    carried them, or a native ``skill_view`` result did (the loader's JSON with ``success`` true, a
    nonempty ``content`` and ``name``, and no ``file`` key). A linked-file read carries ``file`` and
    a repeat-view dedup stub carries ``file`` and no content, so neither counts; persisted, pruned
    or otherwise non-JSON results are ignored, which leaves the skill recommendable."""
    if not isinstance(history, list):
        return set()
    called: dict[str, object] = {}
    loaded: set[str] = set()
    for message in history:
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls")
        for call in calls if isinstance(calls, list) else ():
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and isinstance(call.get("id"), str):
                called[call["id"]] = function.get("name")
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            loaded.update(_listed_names(_typed_text(message["content"])[1], listed))
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        tool = message.get("name") or message.get("tool_name") or (called.get(call_id) if isinstance(call_id, str) else None)
        content = message.get("content")
        if tool != "skill_view" or not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except (ValueError, RecursionError):
            continue
        if (
            isinstance(payload, dict) and payload.get("success") is True and "file" not in payload
            and isinstance(payload.get("content"), str) and payload["content"]
            and isinstance(payload.get("name"), str) and payload["name"]
        ):
            loaded.add(payload["name"])
    return loaded


# The plugin's earlier ID. Installs configured before the rename keep their settings under it.
_EARLIER_ID = "hermes-skill-recommendations"
# Profiles already warned this process: a warning per read would repeat on every turn.
_EARLIER_SETTINGS_WARNED: set[str] = set()
_MISSING_CREDENTIAL_WARNED: set[tuple[str, str]] = set()


def _settings_at(config: object, plugin_id: str) -> Mapping[str, object] | None:
    """``plugins.entries.<plugin_id>.settings`` when it is a mapping, else None."""
    value = config
    for segment in ("plugins", "entries", plugin_id, "settings"):
        if not isinstance(value, Mapping):
            return None
        value = value.get(segment)
    return value if isinstance(value, Mapping) else None


def _setting(ctx: PluginContext, key: str, default: object) -> object:
    """One plugin setting, reread on every call. While this plugin's own entry has no ``settings``,
    an install configured under the plugin's earlier ID keeps working: that entry's settings are
    read instead, with one warning per profile."""
    from hermes_cli.config import load_config_readonly

    config = load_config_readonly()
    earlier = None if _settings_at(config, ctx.plugin_id) is not None else _settings_at(config, _EARLIER_ID)
    if earlier is None:
        return ctx.get_config(key, default)
    if hermes_home_key() not in _EARLIER_SETTINGS_WARNED:
        _EARLIER_SETTINGS_WARNED.add(hermes_home_key())
        logger.warning(
            "hermes-skill-resolver reads its settings from plugins.entries.%s.settings, the plugin's earlier ID; "
            "move them to plugins.entries.%s.settings", _EARLIER_ID, ctx.plugin_id,
        )
    value: object = earlier
    for segment in key.split("."):
        if not isinstance(value, Mapping) or segment not in value:
            return default
        value = value[segment]
    return value


def _warn_missing_credential(name: str, effect: str) -> None:
    """Log one warning per profile and credential, so a missing key does not warn on every turn."""
    marker = (hermes_home_key(), name)
    if marker not in _MISSING_CREDENTIAL_WARNED:
        _MISSING_CREDENTIAL_WARNED.add(marker)
        logger.warning("hermes-skill-resolver: %s is not set; %s", name, effect)


def _voyage_missing() -> None:
    _warn_missing_credential(
        "VOYAGE_AI_API_KEY", "skills are not indexed, so only Jev and exact-trigger matches recommend them",
    )


@dataclass(frozen=True)
class _Rerank:
    enabled: bool = True
    model: str = "rerank-2.5"
    pool_size: int = 40
    timeout: float = 4.0
    min_score: float = 0.5  # decides only when Jev gave no answer
    doc_chars: int = 2000


@dataclass(frozen=True)
class _Jev:
    enabled: bool = True
    model: str = "jev-1.16.0"  # pinned: the question wording was measured against this model
    candidates: int = 16
    doc_chars: int = 2000
    min_score: float = 0.6
    timeout: float = 2.0


def _number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _integer(value: object, low: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= low


_Checks = dict[str, tuple[Callable[[object], bool], str]]
_COMMON_CHECKS: _Checks = {
    "enabled": (lambda value: isinstance(value, bool), "true or false"),
    "model": (lambda value: isinstance(value, str) and bool(value.strip()), "a nonempty string"),
    "timeout": (lambda value: _number(value) and 0 < value < math.inf, "a finite number of seconds > 0"),
    # Voyage relevance scores and Jev nouls lie in [0, 1]; a floor outside it would admit or drop
    # everything.
    "min_score": (lambda value: _number(value) and 0 <= value <= 1, "a number in [0, 1]"),
}
_RERANK_CHECKS: _Checks = {
    **_COMMON_CHECKS,
    "pool_size": (lambda value: _integer(value, 1), "an integer >= 1"),
    "doc_chars": (lambda value: _integer(value, 1), "an integer >= 1"),
}
_JEV_CHECKS: _Checks = {
    **_COMMON_CHECKS,
    "candidates": (lambda value: _integer(value, 1), "an integer >= 1"),
    "doc_chars": (lambda value: _integer(value, 0), "an integer >= 0"),
}


def _section(ctx: PluginContext, name: str, defaults: object, checks: _Checks) -> dict[str, object]:
    """``<name>.*``, reread on every call like `_scoring` so an edit applies without a reload. Each
    invalid value keeps its default and warns on each read; nothing here raises into a turn."""
    section = _setting(ctx, name, {})
    if not isinstance(section, dict):
        logger.warning("hermes-skill-resolver %s=%r is not a mapping; using defaults", name, section)
        section = {}
    values: dict[str, object] = {}
    for field, (valid, expected) in checks.items():
        default = getattr(defaults, field)
        value = section.get(field, default)
        if not valid(value):
            logger.warning("hermes-skill-resolver %s.%s=%r is not %s; using %r", name, field, value, expected, default)
            value = default
        values[field] = value
    return values


def _rerank_settings(ctx: PluginContext) -> _Rerank:
    values = _section(ctx, "rerank", _Rerank(), _RERANK_CHECKS)
    # Each value passed its check, so these casts only name the proven types.
    return _Rerank(
        enabled=cast(bool, values["enabled"]), model=cast(str, values["model"]),
        pool_size=cast(int, values["pool_size"]), timeout=float(cast(float, values["timeout"])),
        min_score=float(cast(float, values["min_score"])), doc_chars=cast(int, values["doc_chars"]),
    )


def _jev_settings(ctx: PluginContext) -> _Jev:
    values = _section(ctx, "jev", _Jev(), _JEV_CHECKS)
    # Each value passed its check, so these casts only name the proven types.
    return _Jev(
        enabled=cast(bool, values["enabled"]), model=cast(str, values["model"]),
        candidates=cast(int, values["candidates"]), doc_chars=cast(int, values["doc_chars"]),
        min_score=float(cast(float, values["min_score"])), timeout=float(cast(float, values["timeout"])),
    )


def _unfiltered(api_key: str, model: str) -> SemanticConfig:
    """Every skill and every document, best-scoring first, from one query embedding: the floor,
    top_k, exclusions, the reranker and Jev all apply afterwards to these same scores, so a
    fallback never embeds again."""
    return SemanticConfig(api_key=api_key, model=model, top_k=sys.maxsize, min_score=-math.inf)


# Scores each query against one index, on a lookup's shared connections.
_Retrieve = Callable[[Sequence[str], httpx.Client], list[Scores]]


def _voyage_key() -> str:
    """The Voyage key, or "" after the one warning that it is missing."""
    key = get_secret("VOYAGE_AI_API_KEY", "")
    if not isinstance(key, str):
        raise ValueError("Voyage credential must be a string")
    if not key:
        _voyage_missing()
    return key


def _retriever(
    snapshot: _Snapshot, on_embedding_request: Callable[[], None] | None = None,
) -> tuple[str, _Retrieve | None]:
    """(the Voyage key, how to score queries against *snapshot*'s index); None without a key or an
    index."""
    key, generation = _voyage_key(), snapshot.generation
    if not key or generation is None:
        return key, None
    config = _unfiltered(key, generation.model)
    return key, lambda queries, client: rank(queries, generation, config, on_embedding_request=on_embedding_request, client=client)


_Ranked = list[tuple[str, float, str]]  # (skill, reported score, best document path)

# Where one skill's path through a recommendation ended. ``selected`` is a ranked row before a
# turn's eligibility check, which resolves it to ``recommended`` or ``disabled``.
_Stage = Literal[
    "selected", "recommended", "disabled", "anti", "loaded", "jev_candidates", "jev_floor", "sweep_floor",
    "pool", "rerank_floor", "retrieval_floor", "top_k", "name_dropped",
]

# Skills the index adds to the check beside the sweep's best: it reads whole files, so it finds a
# skill whose description never mentions the task.
_INDEX_CANDIDATES = 8
# The sweep judges a skill by its description alone. When it has to decide without the check, only
# a near-certain yes counts.
_SWEEP_FLOOR = 0.9
# The end of the previous answer names the task that a short reply continues.
_CONTEXT_CHARS = 1500


@dataclass
class _Decision:
    """One skill's scores at each stage it reached and the stage that decided it; a turn
    receipt's per-skill row."""

    skill: str
    stage: _Stage | None = None
    retrieval_score: float | None = None
    retrieval_document: str | None = None
    sweep_noul: float | None = None
    rerank_score: float | None = None
    rerank_document: str | None = None
    jev_noul: float | None = None


@dataclass(frozen=True)
class _Choice:
    rows: _Ranked
    path: str  # what ordered the rows: jev | sweep | rerank | embedding | exact (nothing ranked)
    query: str
    retrieval: str  # ok | failed | skipped (no key or no index)
    retrieval_ms: float
    sweep: str  # off | no_credential | ok | partial | failed
    sweep_ms: float
    jev: str  # off | no_credential | ok | failed | skipped
    jev_ms: float
    rerank: str  # off | ok | failed | skipped
    rerank_ms: float
    pool: int
    passed: int  # ranked skills that cleared the floor, before top_k
    exact: Mapping[str, tuple[float, str]]  # exact hit -> (Jev's score, document), when Jev answered
    dropped: frozenset[str]  # hits on a bare name that Jev did not confirm
    decisions: Mapping[str, _Decision]
    error: str | None  # why the index gave no answer
    swept: Sequence[JevCheck]
    check: JevCheck | None
    reranked: RerankCheck | None


def _jev_credential(jev: _Jev) -> tuple[str, str]:
    """(key, status). A key that cannot be resolved at all, such as a read with no profile scope
    while multiplexing, is a failure and not a missing key."""
    if not jev.enabled:
        return "", "off"
    try:
        key = get_secret("TYPESAFE_AI_JEV_KEY", "")
    except Exception as error:
        logger.warning("skill jev sweep failed: %s", type(error).__name__)
        return "", "failed"
    if isinstance(key, str) and key:
        return key, "ok"
    _warn_missing_credential("TYPESAFE_AI_JEV_KEY", "ranking skills without Jev")
    return "", "no_credential"


def _choose(
    snapshot: _Snapshot, retrieve: _Retrieve | None, voyage_key: str, message: str,
    excluded: Mapping[str, _Stage], hits: Mapping[str, str], min_score: float, top_k: int, rerank: _Rerank, jev: _Jev,
    *, previous: str = "", carried: Sequence[str] = (),
) -> _Choice:
    """Rank the library for *message* (what the human typed) in two rounds of parallel requests.

    1. The sweep asks Jev about every skill from its name, description and triggers, while the
       query embedding scores every indexed file against the message after the end of *previous*,
       the answer that it replies to.
    2. The check asks Jev about the sweep's best ``jev.candidates`` skills, the index's best few
       and every exact hit, this time with their text. Voyage rerank meanwhile picks the file of
       each candidate that fits best.

    The check orders the rows and its floor cuts them. Each stage that gives no answer leaves the
    decision to the next best one: the sweep, then rerank over the embedding pool, then the
    embedding. No failure raises, and with every stage down only exact hits remain. Only Jev can
    tell a reply to *previous* from a change of topic, so without it the message ranks alone,
    unless it is a bare approval: a task the human left is never recommended.

    *excluded* maps a skill that must not be recommended to the stage that removed it. *hits* are
    the exact hits and why each matched (see `_exact_hits`). A declared trigger stays whatever its
    score. A hit on a bare name needs Jev's yes, unless Jev gave no answer. *carried* are the
    skills whose text came with the message."""
    query = f"{previous[-_CONTEXT_CHARS:]}\n\n{message}" if previous else message
    queries = [query] if not previous or _approves(message) else [query, message]
    exact = [name for name in hits if name not in excluded]
    jev_key, sweep_status = _jev_credential(jev)
    jev_status = sweep_status if sweep_status != "failed" else "skipped"
    found: list[Scores] = []  # aligned to queries
    retrieval, error, retrieval_ms = "skipped", None, 0.0
    state = jev_state(message, previous, carried)
    swept: list[JevCheck] = []
    judged: dict[str, float] = {}  # skill -> the sweep's noul
    reranked: RerankCheck | None = None
    checking: Future[JevCheck] | None = None
    rerank_ms = 0.0
    client: httpx.Client | None = None
    if jev_key or retrieve is not None:
        try:
            client = httpx.Client(timeout=jev.timeout)
        except Exception as failure:  # a broken trust store or proxy setting fails here, before any request
            logger.warning("skill providers unavailable: %s", type(failure).__name__)
            error = f"No provider can be reached: {type(failure).__name__}"
            sweep_status = "failed" if jev_key else sweep_status
            retrieval = "failed" if retrieve is not None else retrieval
    batches = sweep_batches([
        (name, redact_known_values(question)) for name, question in snapshot.sweep if name not in excluded
    ]) if client and jev_key else []

    with client or nullcontext(), ThreadPoolExecutor(max(1, len(batches))) as pool:

        def ask(asked: Mapping[str, object], questions: Sequence[str]) -> Future[JevCheck]:
            assert client is not None  # only a lookup that reached Jev asks it anything
            return pool.submit(ask_jev, client, asked, questions, api_key=jev_key, model=jev.model, timeout=jev.timeout)

        parts = [ask(state, [question for _name, question in batch]) for batch in batches]
        if client is not None and retrieve is not None:
            started = time.monotonic()
            try:
                found, retrieval = retrieve(queries, client), "ok"
            except SemanticUnavailable as failure:
                retrieval, error = "failed", str(failure)
                logger.warning("skill embedding failed: %s", error)
            retrieval_ms = (time.monotonic() - started) * 1000
        swept = [part.result() for part in parts]
        for batch, answer in zip(batches, swept):
            judged.update(zip((name for name, _question in batch), answer.nouls or ()))
        failures = [answer.error for answer in swept if answer.nouls is None]
        if failures:
            sweep_status = "partial" if judged else "failed"
            logger.warning("skill jev sweep failed: %s parts=%d/%d", failures[0], len(failures), len(swept))

        if not judged:
            query = queries[-1]
        scores = (found[0] if judged else found[-1]) if found else Scores([], [])
        indexed = [row for row in scores.skills if row[0] not in excluded]
        files = {name: path for name, _score, path in indexed}
        documents = [row for row in scores.documents if row[0] not in excluded]
        if judged:
            best = sorted((name for name in judged if name not in excluded), key=lambda name: (-judged[name], name))
            ranked = list(dict.fromkeys(best[:jev.candidates] + [row[0] for row in indexed[:_INDEX_CANDIDATES]]))
            asked = ranked + [name for name in exact if name not in ranked]
            if asked:
                skills = [_jev_skill(snapshot, name, files.get(name, "")) for name in asked]
                checking = ask(*check_questions(state, skills, jev.doc_chars))
            else:
                jev_status = "skipped"
            # Every candidate gets its best file into the pool before any gets a second one.
            documents = [row for row in documents if row[0] in asked]
            documents.sort(key=lambda row: files[row[0]] != row[1])
        else:
            ranked = [row[0] for row in indexed]
            jev_status = "skipped" if jev_status == "ok" else jev_status
        documents = documents[:rerank.pool_size]
        if rerank.enabled and documents:
            started = time.monotonic()
            reranked = rerank_check(
                clip_message(query),
                [snapshot.passages[(name, path)].rerank_text(rerank.doc_chars) for name, path, _score in documents],
                api_key=voyage_key, model=rerank.model, timeout=rerank.timeout, client=client,
            )
            rerank_ms = (time.monotonic() - started) * 1000
        check = checking.result() if checking else None

    relevance: dict[str, tuple[float, str]] = {}  # skill -> (relevance, its best file)
    if reranked is not None and reranked.relevance is not None:
        for (name, path, _score), value in sorted(zip(documents, reranked.relevance), key=lambda item: -item[1]):
            relevance.setdefault(name, (value, path))
        files.update((name, path) for name, (_value, path) in relevance.items())
    if check is not None and check.nouls is None:
        jev_status = "failed"
        logger.warning("skill jev check failed: %s", check.error)

    path: str
    unreached: _Stage
    below: _Stage
    if check is not None and check.nouls is not None:
        path, unreached, below, floor = "jev", "jev_candidates", "jev_floor", jev.min_score
        values = dict(zip(asked, check.nouls))
    elif judged:
        path, unreached, below, floor = "sweep", "jev_candidates", "sweep_floor", max(_SWEEP_FLOOR, jev.min_score)
        values = {name: judged[name] for name in asked if name in judged}
    elif relevance:
        path, unreached, below, floor = "rerank", "pool", "rerank_floor", rerank.min_score
        values = {name: value for name, (value, _path) in relevance.items()}
    elif found:
        path, unreached, below, floor = "embedding", "retrieval_floor", "retrieval_floor", min_score
        values = {name: score for name, score, _path in indexed}
    else:
        path, unreached, below, floor, values = "exact", "retrieval_floor", "retrieval_floor", 0.0, {}
    passing = sorted(
        (name for name in ranked if name in values and values[name] >= floor), key=lambda name: (-values[name], name),
    )
    by_jev = path in ("jev", "sweep")
    decisions: dict[str, _Decision] = {}
    if path != "exact":
        for name in snapshot.descriptions:
            decisions[name] = _Decision(name, excluded.get(name) or (below if name in values else unreached), sweep_noul=judged.get(name))
        for name, score, document in scores.skills:
            decisions[name].retrieval_score, decisions[name].retrieval_document = score, document
        for name, (value, document) in relevance.items():
            decisions[name].rerank_score, decisions[name].rerank_document = value, document
        for index, name in enumerate(passing):
            decisions[name].stage = "selected" if index < top_k else "top_k"
        if path == "jev":
            for name, value in values.items():
                decisions[name].jev_noul = value
    return _Choice(
        rows=[(name, values[name], files.get(name, "")) for name in passing[:top_k]], path=path, query=query,
        retrieval=retrieval, retrieval_ms=retrieval_ms,
        sweep=sweep_status, sweep_ms=max((answer.ms for answer in swept), default=0.0),
        jev=jev_status, jev_ms=check.ms if check else 0.0,
        rerank="off" if not rerank.enabled else "skipped" if reranked is None else "failed" if reranked.relevance is None else "ok",
        rerank_ms=rerank_ms, pool=len(documents) if reranked is not None else 0, passed=len(passing),
        exact={name: (values[name], files.get(name, "")) for name in exact if name in values} if by_jev else {},
        dropped=frozenset(
            name for name in exact if by_jev and hits[name] == "name" and values.get(name, 1.0) < jev.min_score
        ),
        decisions=decisions, error=error, swept=swept, check=check, reranked=reranked,
    )


def _jev_skill(snapshot: _Snapshot, name: str, path: str) -> JevSkill:
    """*name* as the check reads it, with its best-matching file *path* when that is a reference."""
    main = snapshot.passages[(name, "")]
    reference = (redact_library(path), snapshot.passages[(name, path)].body) if path else None
    return JevSkill(redact_library(name), redact_library(main.description), main.body, reference)


def _reported(score: float) -> float:
    """The score skill_query returns and the injected line shows, at the same two decimals."""
    return round(score, 2)


@dataclass(frozen=True)
class _Entry:
    """One recommended skill as both paths report it."""

    name: str
    score: float | None  # None only when no stage scored it (exact hit, Jev off or failed)
    matched_by: tuple[str, ...]  # "semantic", "name", 'trigger "<phrase>"'
    document: str  # best-matching document; "" is the main skill file


def _entries(hits: Mapping[str, str], choice: _Choice) -> list[_Entry]:
    """Exact hits and ranked skills in one list sorted by score, best first. A ranked skill keeps
    its ranked score and an exact hit gets Jev's. An exact hit that Jev never scored has no score
    and leads, in library order."""
    ranked = {name: (score, document) for name, score, document in choice.rows}
    entries: list[_Entry] = []
    for name in dict.fromkeys([*hits, *ranked]):
        why = tuple(reason for reason in (hits.get(name), "semantic" if name in ranked else None) if reason)
        score, document = ranked.get(name) or choice.exact.get(name) or (None, "")
        entries.append(_Entry(name, score, why, document))
    return sorted(entries, key=lambda entry: (entry.score is not None, -(entry.score or 0.0)))


def _line(entry: _Entry, description: str, category: str) -> str:
    """``- name (score 0.82, semantic, category): description``, then the exact load calls: the
    skill itself, and after it the reference file that fits the turn best."""
    parts = ([] if entry.score is None else [f"score {_reported(entry.score):.2f}"]) + list(entry.matched_by) + (
        [category] if category else []
    )
    load = f"skill_view(name={json.dumps(entry.name)})"
    if entry.document:
        load += f", then skill_view(name={json.dumps(entry.name)}, file_path={json.dumps(entry.document, ensure_ascii=False)})"
    return f"- {entry.name} ({', '.join(parts)}): {description}\n  load: {load}"


def _scoring(ctx: PluginContext) -> tuple[float, int]:
    """``semantic.min_score`` and ``semantic.top_k``, reread from config on every call so an edit
    applies without a reload. An invalid value keeps the SemanticConfig default and warns on each
    read: a config typo must never raise into a turn. Scores are cosines of unit vectors, so a
    floor outside [-1, 1] would admit or filter everything."""
    min_score = _setting(ctx, "semantic.min_score", SemanticConfig.min_score)
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not -1 <= min_score <= 1:
        logger.warning("hermes-skill-resolver semantic.min_score=%r is not a number in [-1, 1]; using %s",
                       min_score, SemanticConfig.min_score)
        min_score = SemanticConfig.min_score
    top_k = _setting(ctx, "semantic.top_k", SemanticConfig.top_k)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        logger.warning("hermes-skill-resolver semantic.top_k=%r is not an integer >= 1; using %s", top_k, SemanticConfig.top_k)
        top_k = SemanticConfig.top_k
    return float(min_score), top_k



def _stable_skill_names(ctx: PluginContext) -> frozenset[str]:
    """``stable_skills``: skill names that no session may write. Reread on every call."""
    value = _setting(ctx, "stable_skills", [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        logger.warning("hermes-skill-resolver stable_skills=%r is not a list of names; protecting none", value)
        return frozenset()
    return frozenset(item.strip() for item in value if item.strip())


def _skill_manage_targets(args: object) -> set[str]:
    """Bare skill names one ``skill_manage`` call touches (flat shape and ``operations`` batch).

    The agent loop fires ``pre_tool_call`` on the model's raw arguments and coerces them only at
    dispatch, so read a coerced copy: the tool runs a JSON-string or bare-object ``operations``
    after coercion, and the raw shape names no skill here."""
    if not isinstance(args, dict):
        return set()
    args = coerce_tool_args("skill_manage", copy.deepcopy(args))
    default = args.get("name")
    names = [default]
    operations = args.get("operations")
    if isinstance(operations, list):
        names += [op.get("name") or default for op in operations if isinstance(op, dict)]
    return {name.strip().rstrip("/").rsplit("/", 1)[-1] for name in names if isinstance(name, str) and name.strip()}


def _library_folders() -> list[Path]:
    """Every skill folder ``skill_manage`` can write, from one walk of the library."""
    from agent.skill_utils import get_all_skills_dirs
    from tools.skill_manager_tool import _iter_skill_dirs

    return [folder for root in get_all_skills_dirs() if root.is_dir() for folder in _iter_skill_dirs(root)]


def _named_stable_skills(names: set[str], stable: frozenset[str]) -> set[str]:
    """The *names* that reach a stable skill: by its folder, or by its displayed name where no folder
    has that name, as ``skill_manage`` resolves them. One walk answers for the whole batch."""
    protected = names & stable
    if protected == names:
        return protected
    from tools.skill_manager_tool import _read_frontmatter_name

    folders = _library_folders()
    unknown = names - protected - {folder.name for folder in folders}
    if unknown:
        protected |= unknown & {
            _read_frontmatter_name(folder / "SKILL.md") for folder in folders if folder.name in stable
        }
    return protected


def _run_within[Result](seconds: float | None, work: Callable[[], Result]) -> Result:
    """*work*'s result, or TimeoutError after *seconds* (None waits). The abandoned thread ends when
    *work* does; the walks it does here only read."""
    future: Future[Result] = Future()
    context = contextvars.copy_context()

    def run() -> None:
        try:
            future.set_result(context.run(work))
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=run, name="hermes-skill-resolver-guard", daemon=True).start()
    return future.result(timeout=seconds)


def _written_stable_skills(tool_name: str, args: object, task_id: str, stable: frozenset[str]) -> set[str]:
    """The stable skills whose folders one ``write_file`` or ``patch`` call writes into.

    Read with the core's own patch parser and skill walk, so the guard and the tool agree on the target.
    A trusted project's skill of the same name belongs to that repository and is not a stable skill."""
    args = coerce_tool_args(tool_name, copy.deepcopy(args)) if isinstance(args, dict) else {}
    paths = [args.get("path")]
    if tool_name == "patch" and isinstance(args.get("patch"), str):
        from tools.builtin.files.v4a import parse_v4a_patch

        for operation in parse_v4a_patch(args["patch"])[0]:
            paths += [operation.file_path, operation.new_path]
    from tools.builtin.files.guards import _resolved_or_raw

    targets = [Path(os.path.realpath(os.path.expanduser(_resolved_or_raw(path.strip(), task_id or "default"))))
               for path in paths if isinstance(path, str) and path.strip()]
    # The walk over the library runs only when a path names a stable skill at all.
    named = stable.intersection(part for target in targets for part in target.parts)
    if not named:
        return set()
    # Every copy counts: a profile's own copy must not leave the shared one open.
    folders = [folder for folder in _library_folders() if folder.name in named]
    return {folder.name for folder in folders if any(target.is_relative_to(os.path.realpath(folder)) for target in targets)}


def _register_stable_guard(ctx: PluginContext) -> None:
    """Stable skills change only on the user's order. Upstream lets every session and the background
    review write any skill (pins block only deletion), so this ``pre_tool_call`` veto refuses the
    agent's own write tools on the names in ``stable_skills``, whatever session calls them."""
    def protect_stable_skills(
        *, tool_name: str = "", args: object = None, task_id: str = "", **kwargs: object,
    ) -> dict[str, str] | None:
        if tool_name not in {"skill_manage", "write_file", "patch"}:
            return None
        from hermes_cli.plugins import _resolve_hook_callback_timeout

        # A hook that overruns this limit makes Hermes refuse every tool of every session for a
        # minute. So the check ends first, with room to answer, and refuses only its own write.
        # At 0 or less Hermes waits for the hook, and so does this.
        limit = _resolve_hook_callback_timeout() * 2 / 3
        try:
            return _run_within(limit if limit > 0 else None, lambda: judge(tool_name, args, task_id))
        except TimeoutError:
            logger.warning("hermes-skill-resolver refused %s: its stable skill check took over %gs", tool_name, limit)
            return {"action": "block", "message": (
                f"Refusing {tool_name}: this machine is busy, and the check for protected skills did not finish in "
                f"{limit:g} seconds. Nothing was written. Send the same call again.")}

    def judge(tool_name: str, args: object, task_id: str) -> dict[str, str] | None:
        stable = _stable_skill_names(ctx)
        if not stable:
            return None
        from tools.skill_provenance import is_background_review

        review = is_background_review()
        if tool_name == "skill_manage":
            targets = _skill_manage_targets(args)
            if not targets and review:
                # Fail closed: a write whose target this guard cannot read could be a stable skill.
                logger.warning("hermes-skill-resolver refused a background review skill_manage call "
                               "with no readable skill name")
                return {"action": "block", "message": (
                    "Refusing background review skill write: no skill name could be read from the "
                    "arguments. Send operations as an array of objects, each with its own name.")}
            protected = sorted(_named_stable_skills(targets, stable))
        else:
            protected = sorted(_written_stable_skills(tool_name, args, task_id, stable))
        if not protected:
            return None
        names = ", ".join(protected)
        if review:
            return {"action": "block", "message": (
                f"Refusing background review write to stable skill(s) {names}: these skills "
                "change only when the user asks. Do not save the lesson in another skill instead. If "
                "nothing else qualifies, say 'Nothing to save.'")}
        logger.info("hermes-skill-resolver refused %s on stable skill(s) %s", tool_name, names)
        return {"action": "block", "message": (
            f"Refusing write to stable skill(s) {names}: they change only when the user orders that "
            "change. If the user did, follow `edit_policy` in the skill's frontmatter. Otherwise leave "
            "the skill alone, tell whoever gave you this work what you would change, and go on. Do not "
            "write it another way or into another skill.")}

    ctx.register_hook("pre_tool_call", protect_stable_skills)


def register(ctx: PluginContext) -> None:
    _register_stable_guard(ctx)

    def recommend_for_turn(
        *, user_message: object, is_user_turn: bool = False, available_tools: frozenset[str] = frozenset(),
        parent_session_id: str = "", session_id: str = "", turn_id: str = "", conversation_history: object = None,
        **kwargs: object,
    ) -> dict[str, str] | None:
        started = time.monotonic()
        if (
            is_user_turn is not True or not isinstance(user_message, str) or not user_message.strip()
            or user_message.strip().startswith("/") or parent_session_id or "skill_view" not in available_tools
        ):
            return None
        from agent.memory_provider import is_trivial_prompt

        previous = _previous_assistant_message(conversation_history, session_id)
        typed, notes = _typed_text(user_message)
        # A bracketed start can be the sender's name or a label the person typed. An approval or an
        # acknowledgement is nothing but its phrase, so only those are read without it.
        human = _SENDER_TAG_RE.sub("", typed, count=1)
        approval = bool(previous) and _approves(human)
        # A bare acknowledgement, with no proposal before it or declining one, asks for nothing.
        idle = is_trivial_prompt(human) and not approval
        if idle and human == typed:
            return None
        # Turns never discover the library or refresh the index: after a skill write either can
        # take seconds, and background review writes nearly every turn. They serve the worker's
        # last published snapshot, even if the library has changed since.
        snapshot = _SNAPSHOTS.get(hermes_home_key())
        waited_ms = 0.0
        rerank, jev = _rerank_settings(ctx), _jev_settings(ctx)
        if snapshot is None and worker.key == hermes_home_key() and not worker.startup_done.is_set():
            from hermes_cli.plugins import _resolve_hook_callback_timeout

            timeout = _resolve_hook_callback_timeout()
            judge = jev.timeout if jev.enabled else 0.0
            services = max(SemanticConfig.query_timeout, judge) + max(rerank.timeout if rerank.enabled else 0.0, judge)
            remaining = timeout - services - (time.monotonic() - started)
            waiting = time.monotonic()
            if timeout == 0 or remaining > 0:
                worker.startup_done.wait(None if timeout == 0 else remaining)
            waited_ms = (time.monotonic() - waiting) * 1000
            snapshot = _SNAPSHOTS.get(hermes_home_key())
        if snapshot is None:
            # Startup may have published after the first read but before the startup check.
            snapshot = _SNAPSHOTS.get(hermes_home_key())
        if snapshot is None:
            reason = "no_snapshot" if worker.startup_done.is_set() else "warmup_pending"
            logger.info("skill_recommendation session=%s turn=%s skipped reason=%s waited_ms=%.1f",
                        session_id, turn_id, reason, waited_ms)
            return None
        hits = _exact_hits(snapshot.triggers, typed)
        if idle and not hits:
            return None  # the bracketed start was a name, not a label that asks for a skill
        carried = _listed_names(notes, snapshot.descriptions)
        # What the human typed is redacted like the previous answer before any provider sees it.
        message = redact(human if approval else typed)
        min_score, top_k = _scoring(ctx)
        embedding_requests = 0

        def counted() -> None:
            nonlocal embedding_requests
            embedding_requests += 1

        def keep(choice: _Choice | None, failure: Mapping[str, str] | None) -> None:
            """Store this turn's receipt: every skill's scores and each exchange as transmitted."""

            def exchange(sent: RerankCheck | JevCheck | None) -> dict[str, object]:
                return {
                    "request": sent.request if sent else None, "attempts": sent.attempts if sent else 0,
                    "http_status": sent.http_status if sent else None, "response": sent.response if sent else None,
                    "error": sent.error if sent else None,
                }

            _keep_receipt(get_hermes_home(), {
                "session_id": session_id, "turn_id": turn_id, "time": time.time(), "ms": (time.monotonic() - started) * 1000,
                "message": message, "previous_assistant_message": previous, "carried_skills": carried,
                "path": choice.path if choice else None, "failure": failure,
                "retrieval": {
                    "status": choice.retrieval, "error": choice.error, "query": choice.query, "ms": choice.retrieval_ms,
                    "model": snapshot.generation.model if snapshot.generation else None, "min_score": min_score,
                    "top_k": top_k, "embedding_requests": embedding_requests,
                } if choice else None,
                # The sweep's questions are the library's own names and descriptions, so its scores
                # stand in the skill rows and the bodies are not stored.
                "sweep": {
                    "status": choice.sweep, "ms": choice.sweep_ms,
                    "requests": [
                        {"http_status": sent.http_status, "attempts": sent.attempts, "error": sent.error, "usage": sent.usage, "ms": sent.ms}
                        for sent in choice.swept
                    ],
                } if choice else None,
                "jev": {
                    **asdict(jev), "status": choice.jev, "ms": choice.jev_ms, "revision": JEV_REVISION,
                    **exchange(choice.check), "usage": choice.check.usage if choice.check else None,
                } if choice else None,
                "rerank": {
                    **asdict(rerank), "status": choice.rerank, "pool": choice.pool, "ms": choice.rerank_ms,
                    **exchange(choice.reranked),
                } if choice else None,
            }, choice.decisions.values() if choice else ())

        try:
            # A key added after startup ranks by text once the worker has indexed the library.
            key, retrieve = _retriever(snapshot, counted)
            anti = _anti_triggered(snapshot.anti_triggers, typed)
            loaded = (_loaded_skills(conversation_history, snapshot.descriptions) | set(carried)) & snapshot.descriptions.keys()
            excluded: dict[str, _Stage] = {**dict.fromkeys(loaded, "loaded"), **dict.fromkeys(anti, "anti")}
            choice = _choose(
                snapshot, retrieve, key, message, excluded, hits, min_score, top_k, rerank, jev,
                previous=previous, carried=carried,
            )
        except Exception as error:
            keep(None, {"stage": "selection", "error": type(error).__name__})
            logger.warning("skill recommendation failed: %s stage=selection", type(error).__name__)
            return None
        failed = choice.path == "exact" and "failed" in (choice.retrieval, choice.sweep)
        if failed:
            logger.warning("skill recommendation failed: no ranking stage answered")
        entries = _entries({name: why for name, why in hits.items() if name not in excluded and name not in choice.dropped}, choice)
        # The worker discovered the snapshot outside any session, so it cannot know this turn's
        # platform. Native eligibility, read here in the turn's context, drops what skill_view
        # would refuse on this platform.
        shown = [entry for entry in entries if not _is_skill_disabled(entry.name)]
        shown_names, entry_names = {entry.name for entry in shown}, {entry.name for entry in entries}
        for name, decision in choice.decisions.items():
            if name in shown_names:
                decision.stage = "recommended"
            elif name in entry_names:
                decision.stage = "disabled"
            elif name in choice.dropped:
                decision.stage = "name_dropped"
        logger.info(
            "skill_recommendation session=%s turn=%s path=%s exact=%d semantic=%d disabled=%d anti=%d loaded=%d "
            "embed_ms=%.1f sweep=%s sweep_ms=%.1f jev=%s jev_ms=%.1f rerank=%s rerank_ms=%.1f pool=%d passed=%d "
            "name_dropped=%d embedding_requests=%d snapshot_age_s=%.1f waited_ms=%.1f ms=%.1f",
            session_id, turn_id, choice.path, len(hits.keys() - excluded.keys() - choice.dropped), len(choice.rows),
            len(entries) - len(shown), len(anti), len(loaded), choice.retrieval_ms, choice.sweep, choice.sweep_ms,
            choice.jev, choice.jev_ms, choice.rerank, choice.rerank_ms, choice.pool, choice.passed, len(choice.dropped),
            embedding_requests, max(0.0, time.monotonic() - snapshot.published), waited_ms, (time.monotonic() - started) * 1000,
        )
        keep(choice, {"stage": "retrieval", "error": "no ranking stage answered"} if failed else None)
        if not shown:
            return None
        categories = {item.name: item.category for item in snapshot.candidates}
        lines = "\n".join(
            _line(entry, snapshot.descriptions[entry.name], categories.get(entry.name, "")) for entry in shown
        )
        return {"context": f"<relevant_skills>\n{lines}\n</relevant_skills>"}

    def query_snapshot() -> _Snapshot | None:
        """The published snapshot skill_query may serve, or None to validate inline. With refresh
        off the snapshot is frozen until restart, and the worker resolves no session-bound project
        skills, so either case keeps query-time discovery."""
        from agent.skill_utils import get_project_skills_dirs

        if _setting(ctx, "refresh.enabled", True) is False:
            return None
        snapshot = _SNAPSHOTS.get(hermes_home_key())
        if snapshot is None or get_project_skills_dirs():
            return None
        return snapshot

    def answer(
        query: str, snapshot: _Snapshot, retrieve: _Retrieve | None, voyage_key: str, source: str,
    ) -> dict[str, object]:
        """skill_query's reply, ranked exactly as a turn ranks. Providers get the query redacted
        like a turn's message; exact and anti-trigger matching keep the original text."""
        anti = _anti_triggered(snapshot.anti_triggers, query)
        min_score, top_k = _scoring(ctx)
        hits = _exact_hits(snapshot.triggers, query)
        choice = _choose(
            snapshot, retrieve, voyage_key, redact(query), dict.fromkeys(anti, "anti"), hits, min_score, top_k,
            _rerank_settings(ctx), _jev_settings(ctx),
        )
        # The worker discovered the snapshot outside this call's context; native eligibility, read
        # here, drops what skill_view would refuse to the caller, as turns do before injecting.
        exact = [name for name in hits if name not in anti and name not in choice.dropped]
        shown_exact = [name for name in exact if not _is_skill_disabled(name)]
        semantic = [row for row in choice.rows if not _is_skill_disabled(row[0])]
        logger.info(
            "skill_query source=%s path=%s semantic=%d anti=%d disabled=%d embed_ms=%.1f sweep=%s sweep_ms=%.1f jev=%s "
            "jev_ms=%.1f rerank=%s rerank_ms=%.1f pool=%d passed=%d name_dropped=%d%s",
            "inline" if source == "fresh" else source, choice.path, len(semantic), len(anti), len(exact) - len(shown_exact) + len(choice.rows) - len(semantic),
            choice.retrieval_ms, choice.sweep, choice.sweep_ms, choice.jev, choice.jev_ms, choice.rerank, choice.rerank_ms,
            choice.pool, choice.passed, len(choice.dropped),
            f" snapshot_age_s={max(0.0, time.monotonic() - snapshot.published):.1f}" if source == "snapshot" else "",
        )
        categories = {item.name: item.category for item in snapshot.candidates}

        def row(name: str, matched_by: str, score: float | None, document: str) -> dict[str, object]:
            scored = {} if score is None else {"score": _reported(score), "match": _match(document)}
            return {
                "name": name, "description": snapshot.descriptions[name], **scored,
                "category": categories[name], "matched_by": matched_by,
            }

        exact_rows = [row(name, hits[name], *choice.exact.get(name, (None, ""))) for name in shown_exact]
        exact_rows.sort(key=lambda item: ("score" in item, -float(cast(float, item.get("score", 0.0)))))
        unavailable = choice.path == "exact" and choice.error is not None
        return {
            "success": not unavailable,
            "exact": exact_rows,
            "semantic": [row(name, "semantic", score, document) for name, score, document in semantic],
            "semantic_status": "unavailable" if unavailable else "exact_only" if choice.path == "exact" else source,
            **({"error": choice.error} if unavailable else {}),
        }

    def refused(status: str, error: str) -> str:
        return json.dumps(
            {"success": False, "exact": [], "semantic": [], "semantic_status": status, "error": error}, ensure_ascii=False,
        )

    def skill_query(arguments: Mapping[str, object], **kwargs: object) -> str:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        snapshot = query_snapshot()
        if snapshot is not None:
            # No discovery, and only the query is embedded, so the answer may miss a skill edit
            # until the worker's next refresh. "snapshot" says so; "fresh" stays reserved for
            # answers validated at query time.
            failure = _DISCOVERY_ERRORS.get(hermes_home_key())
            if failure is not None:
                return refused("discovery_failed", failure)
            key, retrieve = _retriever(snapshot)
            return json.dumps(answer(query, snapshot, retrieve, key, "snapshot"), ensure_ascii=False)
        try:
            candidates = _candidates()
        except SkillDiscoveryFailed as exc:
            return refused("discovery_failed", str(exc))
        model, key = _setting(ctx, "semantic.model", "voyage-4-large"), _voyage_key()
        if not isinstance(model, str) or not model:
            raise ValueError("semantic.model must be a nonempty string")
        index = _index_path(get_hermes_home(), _library_state()[0][1], candidates)

        def retrieve_inline(queries: Sequence[str], client: httpx.Client) -> list[Scores]:
            return [
                recommendations(
                    text, candidates, index, _unfiltered(key, model),
                    still_current=lambda names: _candidates_current(candidates, names),
                ) for text in queries
            ]

        reply = answer(query, _snapshot(candidates, None), retrieve_inline if key else None, key, "fresh")
        try:
            refreshed = _candidates()
        except SkillDiscoveryFailed as exc:
            return refused("discovery_failed", str(exc))
        if candidates != refreshed:
            return refused("stale", "Skill eligibility changed during query; retry explicitly")
        return json.dumps(reply, ensure_ascii=False)

    ctx.register_tool(
        "skill_query",
        "hermes-skill-resolver",
        {
            "name": "skill_query",
            "description": "Recommend relevant skill names and descriptions by exact triggers and semantic intent; does not load instructions.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        skill_query,
    )
    worker = _start_refresher(ctx)

    async def hold_for_startup(*, event, gateway, **kwargs: object) -> dict[str, str] | None:
        import asyncio

        if worker.key != hermes_home_key() or worker.key in _SNAPSHOTS:
            return None
        if event.internal or event.get_command() is not None:
            return None
        if not gateway._is_user_authorized_for_source(event.source):
            return None
        if not worker.startup_done.is_set():
            await asyncio.to_thread(worker.startup_done.wait)
        if worker.key in _SNAPSHOTS:
            return None
        logger.warning("skill_startup_refused reason=skill_startup_failed")
        try:
            adapter = gateway._delivery_adapter_for(event.source)
            if adapter is None:
                logger.warning("skill_startup_notice failed: no_adapter")
            else:
                result = await adapter.send(
                    event.source.chat_id,
                    "Skill recommendations are not ready because startup preparation failed. No model request was sent. Please retry after the problem is fixed.",
                    metadata=gateway._thread_metadata_for_source(event.source),
                )
                if not result.success:
                    logger.warning("skill_startup_notice failed: unsuccessful_send")
        except Exception as error:
            # Native hook exceptions fail open; delivery failure must not admit the turn.
            logger.warning("skill_startup_notice failed: %s", type(error).__name__)
        return {"action": "skip", "reason": "skill_startup_failed"}

    ctx.register_hook("pre_llm_call", recommend_for_turn)
    ctx.register_hook("pre_gateway_dispatch", hold_for_startup)


# --- Background refresh ------------------------------------------------------------------------
# One worker per loaded profile is the only thing that rediscovers the library and refreshes its
# index for turns. It is woken by successful ``skill_manage`` writes and by a jittered safety poll
# (Syncthing, hand edits, other agents), and after each successful refresh publishes the
# (candidates, generation) snapshot that turns serve. Turns may therefore recommend from the
# previous library for the seconds a refresh takes, including when discovery fails.
# Provider work backs off on failure, reads the credential fresh per job from the profile's own
# scope, and stops publishing once the plugin unloads.

_BG_QUIET_SECONDS = 1.5    # coalesce a burst of writes into one job
_BG_BACKOFF_MAX = 300.0


def _profile_voyage_key(home: Path) -> str:
    """The profile's Voyage key, resolved through a scope built for *home* just for this job."""
    from agent.secret_scope import (
        build_profile_secret_scope, reset_secret_scope, set_secret_scope,
    )
    token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        key = get_secret("VOYAGE_AI_API_KEY", "")
    finally:
        reset_secret_scope(token)
    return key if isinstance(key, str) else ""


def _release_freed_memory() -> None:
    """Hand the memory that loading an index freed back to the system. Parsing the saved discovery
    and the vectors takes several times what stays, and glibc keeps the rest for the process."""
    try:
        from hermes_cli.mem_trim import trim_memory
        trim_memory(reason="skill index loaded", collect=False)
    except (ImportError, TypeError):
        return  # a Hermes version without it, or one that always runs a full collection with it


class _Refresher:
    def __init__(self, ctx: PluginContext) -> None:
        import random
        self.ctx = ctx
        self.home = get_hermes_home()
        self.key = hermes_home_key(self.home)
        interval = _setting(ctx, "refresh.interval_seconds", 30) or 30
        if not isinstance(interval, (int, float, str)):
            raise TypeError(f"refresh.interval_seconds must be a number, not {type(interval).__name__}")
        self.interval = float(interval)
        self.stop = threading.Event()
        self.publication_lock = threading.Lock()
        self.startup_done = threading.Event()
        self.wake = threading.Event()
        self.random = random.Random()
        self.backoff = 0.0
        self.retry_at = 0.0
        self.settle = 0.0

    def model(self) -> str:
        return str(_setting(self.ctx, "semantic.model", "voyage-4-large"))

    def on_tool(self, *, tool_name: str = "", result: object = None, **kwargs: object) -> None:
        """post_tool_call: wake the worker after a successful, applied skill write."""
        if tool_name != "skill_manage" or self.stop.is_set():
            return None
        try:
            payload = json.loads(result) if isinstance(result, str) else result
        except ValueError:
            return None
        if isinstance(payload, dict) and payload.get("success") is True and not payload.get("staged"):
            self.wake.set()
        return None

    def publish(self, candidates: tuple[SkillCandidate, ...], generation: _Generation | None) -> None:
        current = _SNAPSHOTS.get(self.key)
        if self.stop.is_set() or (
            current is not None and current.candidates is candidates and current.generation is generation
        ):
            return
        snapshot = _snapshot(candidates, generation)
        # Unload and publication serialize so a stopped worker cannot publish after refusal.
        with self.publication_lock:
            if self.stop.is_set():
                return
            _SNAPSHOTS[self.key] = snapshot
            self.startup_done.set()

    def warm(self) -> None:
        started = time.monotonic()
        try:
            candidates = _candidates()
            generation = warm_generation(
                candidates, _index_path(self.home, (), candidates), SemanticConfig(api_key="", model=self.model()),
                still_current=lambda names: not self.stop.is_set() and _candidates_current(candidates, names),
            )
            if generation is not None:
                self.publish(candidates, generation)
            elif not _profile_voyage_key(self.home):
                # Nothing can be embedded without the key, so publish exact triggers now: without a
                # snapshot the gateway refuses every message.
                _voyage_missing()
                self.publish(candidates, None)
            logger.info(
                "skill_warmup vectors=%d ms=%.1f",
                len(generation.names) if generation is not None else 0, (time.monotonic() - started) * 1000,
            )
            _release_freed_memory()
        except SkillLibraryChanging:
            self.wake.set()
        except Exception as error:
            logger.warning("skill_startup_failed reason=%s", type(error).__name__)
            self.startup_done.set()
        finally:
            if _setting(self.ctx, "refresh.enabled", True) is False:
                self.startup_done.set()

    def shutdown(self) -> None:
        with self.publication_lock:
            self.stop.set()
            self.startup_done.set()
        self.wake.set()

    def tick(self) -> str:
        """One refresh attempt. Returns a short status for logs and tests."""
        if self.stop.is_set():
            return "stopped"
        try:
            candidates = _candidates()
        except SkillLibraryChanging:
            # Writers are mid-burst: keep the snapshot and plan again after a pause that doubles
            # per consecutive attempt up to the poll interval, so a steady stream of writes cannot
            # keep full discovery (seconds of CPU) running back to back.
            self.settle = min(self.interval, self.settle * 2 or _BG_QUIET_SECONDS)
            self.wake.set()
            return "changing"
        except SkillDiscoveryFailed as error:
            self.settle = 0.0
            _DISCOVERY_ERRORS[self.key] = str(error)
            logger.warning("skill_refresh discovery_failed: %s", error)
            return "discovery_failed"
        _DISCOVERY_ERRORS.pop(self.key, None)
        self.settle = 0.0
        model = self.model()
        path = _index_path(self.home, (), candidates)
        generation = current_generation(candidates, path, model)
        if generation is not None:
            self.backoff = 0.0
            self.publish(candidates, generation)
            return "ready"
        if time.monotonic() < self.retry_at:
            return "backing_off"
        key = _profile_voyage_key(self.home)
        if not key:
            _voyage_missing()
            self.publish(candidates, None)
            return "no_credential"
        started = time.monotonic()
        requests = 0

        def counted() -> None:
            nonlocal requests
            requests += 1

        try:
            generation = refresh(
                candidates, path, SemanticConfig(api_key=key, model=model),
                still_current=lambda names: not self.stop.is_set() and _candidates_current(candidates, names),
                on_embedding_request=counted,
            )
        except _Obsolete:
            self.wake.set()  # the library moved: plan again right away
            return "obsolete"
        except SemanticUnavailable as error:
            self.backoff = min(_BG_BACKOFF_MAX, max(self.interval, self.backoff * 2 or self.interval))
            self.retry_at = time.monotonic() + self.backoff * (0.5 + self.random.random() / 2)
            logger.info("skill_refresh failed: %s backoff=%.0fs", type(error).__name__, self.backoff)
            return "failed"
        self.backoff = 0.0
        self.publish(candidates, generation)
        logger.info(
            "skill_refresh vectors=%d embedding_requests=%d ms=%.1f",
            len(generation.names), requests, (time.monotonic() - started) * 1000,
        )
        _release_freed_memory()
        return "refreshed"

    def run(self) -> None:
        self.warm()
        if self.key not in _SNAPSHOTS:
            self.wake.set()  # turns have nothing to serve yet: build now, not at the first poll
        while not self.stop.is_set():
            timeout = self.interval * (0.8 + 0.4 * self.random.random())
            if self.wake.wait(timeout):
                self.wake.clear()
                if self.stop.wait(self.settle or _BG_QUIET_SECONDS):
                    break
                self.wake.clear()
            if self.stop.is_set():
                break
            try:
                status = self.tick()
                if status in {"failed", "discovery_failed", "stopped"} and not self.startup_done.is_set():
                    logger.warning("skill_startup_failed reason=%s", status)
                    self.startup_done.set()
            except Exception as error:  # never let the worker die silently
                logger.warning("skill_refresh error: %s", type(error).__name__)
                self.startup_done.set()


_REFRESHERS: list[_Refresher] = []


def _in_job_process() -> bool:
    """Whether this is the process that Hermes starts for one run of a scheduled job. It runs a
    script or hands the job to the gateway, where every agent turn runs, so nothing in it reads
    the index. Hermes loads plugins before it sets any other sign of such a process."""
    return "--external-worker-file" in sys.argv


def _start_refresher(ctx: PluginContext) -> _Refresher:
    """Start this profile's background worker in a copy of the registering context (Hermes home
    is context-local). ``refresh.enabled: false`` keeps only the one-shot startup warm-up, so turn
    recommendations stay frozen at what it published (none when the stored index did not match the
    library) until the process restarts. In a scheduled job's process the worker never runs, and
    ``skill_query`` discovers inline."""
    worker = _Refresher(ctx)
    _REFRESHERS.append(worker)
    if _in_job_process():
        worker.startup_done.set()  # nothing is coming, so nothing may wait for it
        return worker
    enabled = _setting(ctx, "refresh.enabled", True) is not False
    ctx.on_unload(worker.shutdown)
    if enabled:
        ctx.register_hook("post_tool_call", worker.on_tool)
    snapshot = contextvars.copy_context()
    target = worker.run if enabled else worker.warm
    threading.Thread(
        target=snapshot.run, args=(target,), name="hermes-skill-resolver-refresh", daemon=True,
    ).start()
    return worker
