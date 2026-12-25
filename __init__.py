"""Explicit metadata recommendations; native skill_view owns all loading."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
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
from typing import Literal, cast
import uuid

from agent.secret_scope import get_secret
from hermes_constants import get_hermes_home, hermes_home_key
from hermes_cli.plugins import PluginContext
from tools.arg_coercion import coerce_tool_args
from tools.skills_tool import _is_skill_disabled, skills_list
import tools.skills_tool as _skills_tool
from .semantic import (
    JEV_REVISION,
    JevCheck,
    RerankCheck,
    Scores,
    SkillCandidate,
    SkillDocument,
    SemanticConfig,
    SemanticUnavailable,
    _Generation,
    _Obsolete,
    current_generation,
    jev_check,
    rank,
    recommendations,
    refresh,
    rerank_check,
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


def _still_valid(manifest: tuple[tuple, ...], recorded: tuple) -> bool:
    for (path, is_dir, full), (key, names) in zip(manifest, recorded):
        current = _stat_key(path)
        if current == key:
            continue
        if not is_dir:
            return False
        # Same directory, different metadata: fine only if no relevant entry was added, removed
        # or renamed (relevant files themselves are checked by their own manifest rows).
        if current[1:3] != key[1:3] or _relevant_entries(path, full) != names:
            return False
    return True


def _scan_change(manifest: tuple[tuple, ...], before: tuple, roots: Collection[str]) -> str | None:
    """The first dependency that moved since *before* was recorded, or None if a scan run in
    between saw a library that held still.

    Strict, with one exception: a search root may change its own metadata while its relevant
    entries stay the same. Hermes writes bookkeeping at the library root (``.usage.json`` on every
    skill_view, the curator ledger on every skill_manage), discovery never reads it, and a strict
    check let those writes discard scan after scan on a busy library. Deeper directories stay
    strict, so a skill folder that appears and vanishes mid-scan still discards the scan."""
    for (path, is_dir, full), (key, names) in zip(manifest, before):
        current = _stat_key(path)
        if current == key and (not is_dir or _relevant_entries(path, full) == names):
            continue
        if is_dir and path in roots and current[1:3] == key[1:3] and _relevant_entries(path, full) == names:
            continue
        return path
    return None


def _process_scan_lock() -> threading.Lock:
    """One discovery scan at a time in this process. Every profile in a gateway imports its own
    copy of this module, so a module global would give each profile its own lock. Profiles share
    one library, and parallel scans each took many times longer than a lone scan, which let
    library writes land inside nearly every scan."""
    import types

    shared = sys.modules.setdefault(
        "_hermes_skill_recommendations_process", types.ModuleType("_hermes_skill_recommendations_process"),
    )
    return shared.__dict__.setdefault("scan_lock", threading.Lock())


_CANDIDATE_CACHE: tuple[object, tuple[tuple, ...], tuple, tuple[SkillCandidate, ...]] | None = None
# Discovery for sessions inside trusted projects, keyed by the project skill dirs. Kept apart from
# the profile-wide cache above so a project query and the background worker never evict each other.
# Each entry holds full document text, so a long-lived gateway keeps only the most recently used
# few scopes; a scope used again after eviction runs one native discovery.
_PROJECT_CACHE_LIMIT = 4
_PROJECT_CANDIDATE_CACHE: dict[tuple[str, ...], tuple[object, tuple[tuple, ...], tuple, tuple[SkillCandidate, ...]]] = {}
_DISCOVERY_LOCK = threading.Lock()
_SCAN_LOCK = _process_scan_lock()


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
        if type(payload["version"]) is not int or payload["version"] != 1:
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
            if not isinstance(item, dict) or set(item) != {"name", "description", "triggers", "documents", "anti_triggers", "category"}:
                raise ValueError("Invalid discovery candidate")
            if not all(isinstance(item[field], str) for field in ("name", "description", "category")):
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
                                             tuple(documents), _saved_strings(item["anti_triggers"]), item["category"]))
        return key, tuple(manifest), tuple(recorded), tuple(candidates)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, RecursionError) as error:
        logger.warning("skill_discovery cache_rejected: %s", type(error).__name__)
        return None


def _scope_suffix(project: Sequence[object]) -> str:
    """File-name suffix for a project scope: "" for the profile-wide scope, else a digest of
    *project*. A session inside a trusted project discovers more skills than the background
    worker, so it keeps its own index instead of rewriting the profile index."""
    if not project:
        return ""
    digest = sha256("\n".join(map(str, project)).encode("utf-8")).hexdigest()[:16]
    return f"-project-{digest}"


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


def _index_path(home: Path, project: Sequence[object]) -> Path:
    """The semantic index for *project*'s scope under *home* (the profile index when empty).

    Every worktree of one repo shares that repo's index, keyed by the main checkout of the
    session's project root: a Kanban card gets a fresh worktree, and a per-worktree index would
    rebuild the whole library each time and leave one large file per card. The key ignores which
    skill directories a branch has or where they resolve. Rows are keyed by content identity, so
    worktrees with the same skills reuse them."""
    if not project:
        return home / "cache/skills/semantic_index.sqlite"
    from agent.skill_utils import find_project_root

    root = find_project_root()
    repo = [str(_main_checkout(root))] if root is not None else sorted(map(str, project))
    return home / f"cache/skills/semantic_index{_scope_suffix(repo)}.sqlite"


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


def _candidates() -> tuple[SkillCandidate, ...]:
    """Native fresh discovery, reused only while every dependency is provably unchanged.

    The dependency manifest is recorded around a full discovery; a later query re-stats those
    exact paths (no directory walk). Any difference -- a file edit, an added/removed/renamed
    entry (its directory's metadata changes), a permission change, a new root, config or platform
    rule -- runs full native discovery again before anything is served."""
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
        # A project scope keeps discovery in memory only: each Kanban card is a new process in a new
        # worktree, so a saved file would never be read again and would leave one per card.
        path = home / "cache/skills/discovery.json"
        saved = None if project else _read_discovery(path)
        if saved is not None:
            if saved[0] == key and _still_valid(saved[1], saved[2]):
                _store_discovery(project, saved)
                return saved[3]
            logger.info("skill_discovery cache_rejected: stale")
        full_roots = {str(p) for p in key[1]}
        root_set = set(roots)
        result: tuple[SkillCandidate, ...] = ()
        for attempt in (1, 2):
            failure: SkillDiscoveryFailed | None = None
            # Wait for any other profile's scan first, so this scan's window holds only itself.
            with _SCAN_LOCK:
                started = time.monotonic()
                manifest = _dependency_manifest(roots, full_roots)
                before = _record(manifest)
                try:
                    result = _discover_candidates()
                except SkillDiscoveryFailed as error:
                    failure = error
                changed = _scan_change(manifest, before, root_set)
            if changed is None and _library_state()[0] != key:
                changed = "<library roots or configuration>"
            if changed is not None:
                logger.info("skill_discovery scan_discarded attempt=%d ms=%.1f changed=%s",
                            attempt, (time.monotonic() - started) * 1000, changed)
                # A writer that moved files mid-scan (a skill_manage batch rollback renames the
                # skill aside and copies it back) can also make native discovery see an entry
                # vanish, so a failed scan of a moving library is retried, not reported.
                continue
            if failure is not None:
                raise failure  # the library held still: a real defect
            _store_discovery(project, (key, manifest, before, result))
            if project:
                return result
            try:
                from utils import atomic_json_write
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = {"version": 1, "key": key, "manifest": manifest,
                           "recorded": before, "candidates": [asdict(item) for item in result]}
                atomic_json_write(path, {**payload, "digest": _discovery_digest(payload)})
            except Exception as error:
                logger.warning("skill_discovery cache_write_failed: %s", type(error).__name__)
            return result
        # The library kept changing through every attempt: the last scan may mix old and new
        # files, and indexing it could delete rows that are still valid. Fail closed.
        raise SkillLibraryChanging("Skill library changed during discovery; retry shortly")


def _candidates_current(candidates: tuple[SkillCandidate, ...]) -> bool:
    """True when *candidates* is still exactly what discovery would return (no re-discovery)."""
    try:
        key, _roots = _library_state()
    except Exception:
        return False
    cached = _cached_discovery(tuple(key[1]))
    if cached is None or cached[3] is not candidates:
        return False
    return cached[0] == key and _still_valid(cached[1], cached[2])


_Triggers = tuple[tuple[SkillCandidate, tuple[re.Pattern[str], ...]], ...]


def _compiled_triggers(candidates: tuple[SkillCandidate, ...]) -> _Triggers:
    """The exact per-trigger patterns the matcher always used, compiled once per candidate set.
    Only skill_query reads this cache; turns use the patterns compiled into their snapshot."""
    cached = _TRIGGER_CACHE.get("value")
    if cached is not None and cached[0] is candidates:
        return cached[1]
    compiled = tuple(
        (item, tuple(re.compile(r"(?<![\w-])" + re.escape(trigger) + r"(?![\w-])", re.IGNORECASE)
                     for trigger in (item.name, *item.triggers)))
        for item in candidates
    )
    _TRIGGER_CACHE["value"] = (candidates, compiled)
    return compiled


_TRIGGER_CACHE: dict[str, tuple[tuple[SkillCandidate, ...], _Triggers]] = {}


def _exact_matches(triggers: _Triggers, text: str) -> list[dict[str, str]]:
    return [
        {"name": item.name, "description": item.description}
        for item, patterns in triggers
        if any(pattern.search(text) for pattern in patterns)
    ]


def _name_only_matches(triggers: _Triggers, text: str) -> set[str]:
    """Skills whose bare name occurs in *text* while none of their declared ``triggers`` do.
    Names like ``setup`` or ``quality`` are ordinary words, so a turn asks Jev about these
    instead of injecting them unconditionally; a declared trigger is a deliberate phrase."""
    return {
        item.name for item, (name, *declared) in triggers
        if name.search(text) and not any(pattern.search(text) for pattern in declared)
    }


def _matched_by(triggers: _Triggers, text: str) -> dict[str, str]:
    """Why each exact hit matched *text*: ``trigger "<phrase>"`` for its first declared trigger
    found, else ``name``. Shown on the injected line and returned by skill_query."""
    reasons: dict[str, str] = {}
    for item, (name, *declared) in triggers:
        phrase = next((trigger for trigger, pattern in zip(item.triggers, declared) if pattern.search(text)), None)
        if phrase is not None:
            reasons[item.name] = f"trigger {json.dumps(phrase, ensure_ascii=False)}"
        elif name.search(text):
            reasons[item.name] = "name"
    return reasons


def _skill_files(names: Sequence[str]) -> dict[str, Path]:
    """The SKILL.md native discovery read for each name, located exactly as
    ``_fresh_skill_metadata`` locates it: the plugin registry for qualified names, else the
    one-pass unambiguous resolver, else full native ``locate_skill`` resolution. The listing
    carries no path and no frontmatter beyond triggers, and anti-triggers live there."""
    from hermes_cli.plugins import get_plugin_manager
    from tools.skills_tool import _fresh_unambiguous_resolver

    from agent.skill_utils import TIER_PROJECT

    roots, _active = skill_search_dirs()
    directories = [directory for _tier, directory in roots]
    project_dirs = [directory for tier, directory in roots if tier == TIER_PROJECT]
    manager = get_plugin_manager()
    resolve = _fresh_unambiguous_resolver(project_dirs, directories)
    found: dict[str, Path] = {}
    for name in names:
        path = manager.find_plugin_skill(name) if ":" in name else None
        if path is None:
            hit = resolve(name)
            if hit is None:
                error, _directory, located = locate_skill(name, None, roots)
                hit = (None, located) if error is None and located is not None else None
            path = hit[1] if hit is not None else None
        if path is None:
            # Discovery listed this name moments ago; losing it now is a concurrent write.
            raise SkillLibraryChanging(f"Skill {name!r} moved during discovery; retry shortly")
        found[name] = Path(path)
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
            frontmatter, skill_body = _parse_frontmatter(_read_skill_text(files[name]))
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
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class _Snapshot:
    """What turns serve: one candidate set, its compiled trigger patterns and the generation built
    for exactly that set, published together by the background worker so a turn never pairs a
    skill with another set's vectors and never compiles a pattern. Without a Voyage key the worker
    publishes no generation, and turns serve exact triggers only."""

    candidates: tuple[SkillCandidate, ...]
    triggers: _Triggers
    generation: _Generation | None
    published: float  # time.monotonic()
    passages: _Passages
    descriptions: Mapping[str, str]
    anti_triggers: _AntiTriggers


@dataclass(frozen=True)
class _Passage:
    """One indexed document as the reranker and the Jev check read it. ``document.text`` is the
    string the candidate already holds, so a passage copies no text."""

    name: str
    description: str
    document: SkillDocument

    def body(self, limit: int) -> str:
        """The document's own text after YAML frontmatter, first *limit* characters."""
        start = self.document.start
        return self.document.text[start:start + limit]

    def rerank_text(self, limit: int) -> str:
        path = self.document.path
        where = f"Reference file: {path}\n\n" if path else "Main skill file\n\n"
        return f"Skill: {self.name}\nSkill description: {self.description}\n{where}{self.body(limit)}"


_Passages = Mapping[tuple[str, str], _Passage]  # (skill, document path) -> passage


def _passages(candidates: Sequence[SkillCandidate]) -> dict[tuple[str, str], _Passage]:
    return {
        (item.name, document.path): _Passage(item.name, item.description, document)
        for item in candidates for document in item.documents
    }


# Latest snapshot per profile, keyed by ``hermes_home_key``. Replaced by a single assignment, so a
# turn reads either the previous pair or the new one, never a mix.
_SNAPSHOTS: dict[str, _Snapshot] = {}
# The error of a profile's latest failed background discovery, cleared by its next successful one.
# skill_query reports it instead of serving the retained snapshot, so a broken library stays loud
# for explicit queries while turns keep serving.
_DISCOVERY_ERRORS: dict[str, str] = {}


def rerank_document(name: str, path: str = "", doc_chars: int = 20000) -> str | None:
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


def _redact(text: str) -> str:
    """*text* as it may leave the process or be stored: the native egress scrub (the full
    pattern list plus the bare ``Bearer <opaque>`` sweep no pattern can key on, failing closed),
    then the forced URL-userinfo scrub egress leaves to callers."""
    from agent.redact import redact_for_egress, redact_sensitive_text

    return redact_sensitive_text(redact_for_egress(text), force=True, redact_url_credentials=True)


# Assistant content parts that hold model reasoning rather than the answer the human saw.
_REASONING_PARTS = frozenset({"reasoning", "thinking", "redacted_thinking"})

# A message that approves or continues the action the previous answer proposed, so that answer
# is the retrieval query. Native TRIVIAL_PROMPT_RE names every bare acknowledgement, approving or
# not ("no", "thanks", "hi"), and omits the explicit approvals ("Approved"); this set decides
# retrieval only, never Jev, which reads the proposal for any message. Anchored like the native
# pattern: the whole message is the phrase plus punctuation, so "Do not send it" and "Remove the
# deadline and send it" keep their own text.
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


def _human_text(user_message: str) -> str:
    """The text the human typed this turn: the gateway channel backfill and sender tag removed."""
    return _SENDER_TAG_RE.sub("", _current_message(user_message), count=1)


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
    from agent.context_compressor import is_compaction_summary_message
    try:  # Hermes after upstream db4d50b9e7 keeps the shared message rules in session_rules.turns
        from session_rules.turns import flatten_message_text
    except ImportError:  # older Hermes cores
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
            return _redact(text)  # the answer as seen, whitespace included: only credentials change
    return ""


def _write_receipt(home: Path, record: Mapping[str, object]) -> None:
    """Store one turn's receipt as ``<home>/cache/scratch/skill-recommendation-<id>/receipt.json``.

    Each receipt is its own top-level scratch entry so native scratch retention (an entry goes
    24h after its last write) bounds storage; nothing here deletes. The record is redacted with
    its structure before it is serialized: a field the native classifier names as a credential
    (``password``, ``token``, ``*_api_key``...) is masked whole, since an opaque value under it has
    no shape a text scrub can key on; every other string, keys included, gets the text scrub.
    Every path component is opened without following links and the entry is created exclusively,
    so a planted symlink fails the write (OSError) instead of redirecting it or a chmod; the entry
    is 0700 and the file 0600 whatever the scratch directory's own mode."""
    from agent.redact import is_secret_field_name

    def redacted(value: object) -> object:
        if isinstance(value, str):
            return _redact(value)
        if isinstance(value, Mapping):
            return {
                _redact(str(key)): "***" if is_secret_field_name(key) else redacted(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [redacted(item) for item in value]
        return value

    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise OSError("receipts need no-follow directory descriptors, which this platform lacks")
    data = json.dumps(redacted(record), ensure_ascii=False).encode("utf-8")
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


def _anti_triggered(index: _AntiTriggers, text: str) -> set[str]:
    """Skills with an anti-trigger phrase inside *text*'s current message. Callers pass only what
    the human typed: the expanded retrieval query paraphrases the request and would drop skills on
    words the human never used."""
    lowered = _current_message(text).lower()
    return {name for name, phrases in index if any(phrase in lowered for phrase in phrases)}


def _loaded_skills(history: object) -> set[str]:
    """Skills whose complete instructions a native ``skill_view`` result already put in this
    conversation: the loader's JSON with ``success`` true, a nonempty ``content`` and ``name``, and
    no ``file`` key. A linked-file read carries ``file`` and a repeat-view dedup stub carries
    ``file`` and no content, so neither counts; persisted, pruned or otherwise non-JSON results are
    ignored, which leaves the skill recommendable."""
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
    _warn_missing_credential("VOYAGE_AI_API_KEY", "recommending exact-trigger matches only")


def _secret_unset(name: str) -> bool:
    """True when *name* resolves to no value. A credential that cannot be resolved at all (no
    profile scope while multiplexing) is not reported as unset: the provider call resolves it
    again inside its own failure boundary, which logs the error."""
    try:
        return not get_secret(name, "")
    except Exception:
        return False


def _exact_only(rerank: _Rerank, jev: _Jev) -> _Choice:
    """No semantic ranking, because no Voyage key is set or the snapshot has no index yet: only
    exact hits are recommended. Enabled stages report ``skipped``, as when nothing was left to
    rerank."""
    return _Choice([], "skipped" if rerank.enabled else "off", 0.0, 0, "skipped" if jev.enabled else "off", 0.0)


@dataclass(frozen=True)
class _Rerank:
    enabled: bool = True
    model: str = "rerank-2.5"
    pool_size: int = 40
    timeout: float = 4.0
    min_score: float = 0.5
    doc_chars: int = 20000


@dataclass(frozen=True)
class _Jev:
    enabled: bool = True
    model: str = "jev-1.13.0"  # pinned: the question wording was measured against this model
    candidates: int = 6
    doc_chars: int = 1000
    min_score: float = 0.4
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


_Ranked = list[tuple[str, float, str]]  # (skill, reported score, best document path)

# Where one skill's path through a recommendation ended. ``selected`` is a semantic row before a
# turn's eligibility check, which resolves it to ``recommended`` or ``disabled``.
_Stage = Literal[
    "selected", "recommended", "disabled", "anti", "loaded", "retrieval_floor", "pool",
    "rerank_floor", "jev_candidates", "jev_floor", "top_k", "name_dropped",
]


@dataclass
class _Decision:
    """One skill's scores at each stage it reached and the stage that decided it; a turn
    receipt's per-skill row."""

    skill: str
    retrieval_score: float
    retrieval_document: str
    stage: _Stage | None = None
    rerank_score: float | None = None
    rerank_document: str | None = None
    jev_noul: float | None = None


@dataclass(frozen=True)
class _Choice:
    rows: _Ranked
    rerank: str  # off | ok | failed | skipped
    rerank_ms: float
    pool: int
    jev: str  # off | ok | failed | skipped | no_credential
    jev_ms: float
    passed: int = 0  # semantic skills that cleared every floor, before top_k
    named: frozenset[str] | None = None  # name-only matches Jev confirmed; None = unchecked
    exact: Mapping[str, tuple[float, str]] | None = None  # exact hit -> (noul, document) Jev scored
    decisions: Mapping[str, _Decision] = field(default_factory=dict)
    reranked: RerankCheck | None = None  # the rerank exchange whenever one was attempted
    check: JevCheck | None = None  # the Jev exchange whenever one was attempted


def _choose(
    scores: Scores, excluded: Mapping[str, _Stage], min_score: float, top_k: int, rerank: _Rerank, jev: _Jev,
    passages: _Passages, query: str, message: str, voyage_key: str,
    *, previous_assistant_message: str, named: Collection[str] = (), exact: Collection[str] = (),
) -> _Choice:
    """Rerank off or failed is today's embedding ranking: floor, then top_k. On: the top
    ``pool_size`` eligible documents (a skill's main file or one reference file) by their best
    chunk, no floor, in one rerank call on their own text; each skill keeps its highest-relevance
    document (ties keep embedding order). Jev off: the rerank floor and top_k in relevance order.
    Jev on: one check of the top ``jev.candidates`` skills about *message* (what the human typed)
    with *query* as the topic and *previous_assistant_message* as the answer it replies to; skills
    clearing both floors, by the composite, then relevance, then name, up to top_k. A failed check
    serves the Jev-off result. Excluded skills reach neither service; *excluded* maps each to the
    stage that removed it.

    *named* are skills whose bare name occurred in the message (see `_name_only_matches`). With
    Jev answering, they join the same request (their best reranked document, else the main file)
    and ``named`` in the result holds those clearing ``jev.min_score``; no rerank floor applies,
    because the human typed the name. Whenever Jev does not answer, ``named`` is None and the
    caller keeps every name match, as before.

    *exact* are every exact hit (declared triggers and names; a superset of *named*). They join
    the same Jev request only to be scored: ``exact`` in the result maps each one Jev answered to
    (noul, the document it was shown), so the caller can sort exact and ranked skills by one
    score. Declared-trigger hits stay unconditional whatever their noul.

    Each row carries the one score that ordered it, so skill_query and the injected lines report
    the same number: the embedding score without a rerank, the rerank relevance without a Jev
    answer, else the geometric mean of relevance and noul (measured to pick the same skills as
    noul order at the default floors).

    ``decisions`` holds every indexed skill's scores at each stage it reached and the stage that
    decided it; ``reranked`` and ``check`` are the rerank and Jev exchanges whenever attempted."""
    decisions = {
        name: _Decision(name, score, document, excluded.get(name)) for name, score, document in scores.skills
    }
    eligible = [row for row in scores.skills if row[0] not in excluded]
    passing = [row for row in eligible if row[1] >= min_score]
    fallback = passing[:top_k]
    unused = "skipped" if jev.enabled else "off"  # Jev never runs without a rerank

    def staged(names: Collection[str], floor: _Stage, kept: Sequence[str]) -> None:
        """*names* stopped at *floor* unless they are among *kept*, the in-order survivors."""
        for name in names:
            decisions[name].stage = floor
        for index, name in enumerate(kept):
            decisions[name].stage = "selected" if index < top_k else "top_k"

    if not rerank.enabled:
        staged([row[0] for row in eligible], "retrieval_floor", [row[0] for row in passing])
        return _Choice(fallback, "off", 0.0, 0, unused, 0.0, len(passing), decisions=decisions)
    pool = [row for row in scores.documents if row[0] not in excluded][:rerank.pool_size]
    if not pool:
        return _Choice([], "skipped", 0.0, 0, unused, 0.0, decisions=decisions)
    started = time.monotonic()
    reranked = rerank_check(
        query, [passages[(name, path)].rerank_text(rerank.doc_chars) for name, path, _score in pool],
        api_key=voyage_key, model=rerank.model, timeout=rerank.timeout,
    )
    rerank_ms = (time.monotonic() - started) * 1000
    if reranked.relevance is None:
        staged([row[0] for row in eligible], "retrieval_floor", [row[0] for row in passing])
        return _Choice(
            fallback, "failed", rerank_ms, len(pool), unused, 0.0, len(passing), decisions=decisions, reranked=reranked,
        )
    best: dict[str, tuple[float, str, float]] = {}  # skill -> (relevance, document, embedding score)
    for (name, path, score), value in sorted(zip(pool, reranked.relevance), key=lambda item: -item[1]):
        best.setdefault(name, (value, path, score))
    ranked = list(best.items())
    for name, (value, path, _score) in ranked:
        decisions[name].rerank_score, decisions[name].rerank_document = value, path
    staged([row[0] for row in eligible if row[0] not in best], "pool", [])
    cleared = [(name, value, path) for name, (value, path, _score) in ranked if value >= rerank.min_score]
    relevant = cleared[:top_k]
    if not jev.enabled:
        staged(best.keys(), "rerank_floor", [row[0] for row in cleared])
        return _Choice(
            relevant, "ok", rerank_ms, len(pool), "off", 0.0, len(cleared), decisions=decisions, reranked=reranked,
        )
    if _secret_unset("TYPESAFE_AI_JEV_KEY"):
        _warn_missing_credential("TYPESAFE_AI_JEV_KEY", "skipping the Jev check and serving the rerank result")
        staged(best.keys(), "rerank_floor", [row[0] for row in cleared])
        return _Choice(
            relevant, "ok", rerank_ms, len(pool), "no_credential", 0.0, len(cleared),
            decisions=decisions, reranked=reranked,
        )
    candidates = ranked[:jev.candidates]
    checked_names = {name for name, _row in candidates}
    extra: list[tuple[str, tuple[float, str, float]]] = []
    for name in sorted((set(named) | set(exact)) - checked_names - excluded.keys()):
        path = best[name][1] if name in best else ""
        if (name, path) in passages:
            extra.append((name, (0.0, path, 0.0)))
    started = time.monotonic()
    check = jev_check(
        message, query,
        [
            {
                "name": name, "description": passages[(name, path)].description,
                "matched_file": path or "main skill file",
                "matched_text": passages[(name, path)].body(jev.doc_chars),
            }
            for name, (_value, path, _score) in candidates + extra
        ],
        previous_assistant_message=previous_assistant_message,
        credential=lambda: get_secret("TYPESAFE_AI_JEV_KEY", ""), model=jev.model, timeout=jev.timeout,
    )
    jev_ms = (time.monotonic() - started) * 1000
    if check.nouls is None:
        staged(best.keys(), "rerank_floor", [row[0] for row in cleared])
        return _Choice(
            relevant, "ok", rerank_ms, len(pool), "failed", jev_ms, len(cleared),
            decisions=decisions, reranked=reranked, check=check,
        )
    answered = list(zip(candidates + extra, check.nouls))
    for (name, _row), noul in answered:
        decisions[name].jev_noul = noul
    confirmed = frozenset(
        name for (name, _row), noul in answered if name in named and noul >= jev.min_score
    )
    wanted = set(named) | set(exact)
    exact_scores = {name: (noul, path) for (name, (_value, path, _score)), noul in answered if name in wanted}
    staged([name for name, _row in ranked[jev.candidates:]], "jev_candidates", [])
    for (name, (value, _path, _score)), noul in answered[:len(candidates)]:
        decisions[name].stage = "rerank_floor" if value < rerank.min_score else "jev_floor"
    checked = sorted(
        (
            (math.sqrt(value * noul), value, name, path)
            for (name, (value, path, _score)), noul in answered[:len(candidates)]
            if value >= rerank.min_score and noul >= jev.min_score
        ),
        key=lambda item: (-item[0], -item[1], item[2]),
    )
    rows = [(name, composite, path) for composite, _value, name, path in checked]
    staged([], "jev_floor", [row[0] for row in rows])
    return _Choice(
        rows[:top_k], "ok", rerank_ms, len(pool), "ok", jev_ms, len(rows), confirmed, exact_scores,
        decisions, reranked, check,
    )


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


def _entries(
    exact: Sequence[str], reasons: Mapping[str, str], choice: _Choice,
) -> list[_Entry]:
    """Exact and ranked skills in one list sorted by score, best first. A ranked skill keeps its
    ranked score; an exact hit Jev scored gets its noul; an exact hit nobody scored (Jev off or
    failed) has no score and leads, in library order, as before."""
    ranked = {name: (score, document) for name, score, document in choice.rows}
    scored = choice.exact or {}
    entries: list[_Entry] = []
    for name in [*exact, *(name for name in ranked if name not in exact)]:
        why = tuple(reason for reason in (reasons.get(name), "semantic" if name in ranked else None) if reason)
        if name in ranked:
            score, document = ranked[name]
        elif name in scored:
            score, document = scored[name]
        else:
            score, document = None, ""
        entries.append(_Entry(name, score, why, document))
    order = {entry.name: index for index, entry in enumerate(entries)}
    return sorted(entries, key=lambda entry: (entry.score is not None, -(entry.score or 0.0), order[entry.name]))


def _line(entry: _Entry, description: str, category: str) -> str:
    """``- name (score 0.82, semantic, category): description`` then the exact load call."""
    parts = ([] if entry.score is None else [f"score {_reported(entry.score):.2f}"]) + list(entry.matched_by) + (
        [category] if category else []
    )
    load = f"skill_view(name={json.dumps(entry.name)}" + (
        f", file_path={json.dumps(entry.document, ensure_ascii=False)})" if entry.document else ")"
    )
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
    from agent.skill_utils import get_all_skills_dirs
    from tools.skill_manager_tool import _iter_skill_dirs

    # Every copy counts: a profile's own copy must not leave the shared one open.
    folders = [folder for root in get_all_skills_dirs() if root.is_dir()
               for folder in _iter_skill_dirs(root) if folder.name in named]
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
            from tools.skill_lock import is_locked_skill

            # Also a skill whose folder is listed and whose displayed name differs.
            protected = sorted(name for name in targets if is_locked_skill(name, stable))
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
        *, user_message: object, is_user_turn: bool = False, retrieval_query: object = None,
        available_tools: frozenset[str] = frozenset(), parent_session_id: str = "",
        session_id: str = "", turn_id: str = "", conversation_history: object = None, **kwargs: object,
    ) -> dict[str, str] | None:
        started = time.monotonic()
        if (
            is_user_turn is not True or not isinstance(user_message, str) or not user_message.strip()
            or user_message.strip().startswith("/") or parent_session_id or "skill_view" not in available_tools
        ):
            return None
        from agent.memory_provider import is_trivial_prompt
        from agent.retrieval_query import RetrievalQuery

        previous = _previous_assistant_message(conversation_history, session_id)
        # Approval and its contextual query read what the human typed; the shared query below is
        # still validated against the message exactly as native expansion received it.
        human = _human_text(user_message)
        approval = bool(previous) and _approves(human)
        if is_trivial_prompt(user_message) and not approval:
            return None  # a bare acknowledgement, with no proposal before it or declining one, asks for nothing
        source, state = user_message, "absent"
        if isinstance(retrieval_query, RetrievalQuery):
            if retrieval_query.session_id != session_id:
                state = "rejected:session"
            elif retrieval_query.turn_id != turn_id:
                state = "rejected:turn"
            elif retrieval_query.original != user_message:
                state = "rejected:original"
            else:
                source, state = retrieval_query.query, "shared"
        elif retrieval_query is not None:
            state = "rejected:type"
        origin = "shared" if state == "shared" else "contextual" if approval else "message"
        if origin == "contextual":
            # An approval names no task: without shared expansion (which skips trivial prompts), the
            # answer it approves is the retrieval query. Any other message retrieves on its own
            # text, so a rejection or a change of topic never retrieves the task it leaves.
            source = f"{previous}\n{human}"
        # What the human typed is redacted like the previous answer before any provider sees it.
        source, message = _redact(source), _redact(_current_message(user_message))
        # Turns never discover the library or refresh the index: after a skill write either can
        # take seconds, and background review writes nearly every turn. They serve the worker's
        # last published snapshot, even if the library has changed since; the query embedding is
        # the only provider call.
        snapshot = _SNAPSHOTS.get(hermes_home_key())
        waited_ms = 0.0
        rerank, jev = _rerank_settings(ctx), _jev_settings(ctx)
        if snapshot is None and worker.key == hermes_home_key() and not worker.startup_done.is_set():
            from hermes_cli.plugins import _resolve_hook_callback_timeout

            timeout = _resolve_hook_callback_timeout()
            services = SemanticConfig.query_timeout
            if rerank.enabled:
                services += rerank.timeout + (jev.timeout if jev.enabled else 0)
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
        count = 0

        def counted() -> None:
            nonlocal count
            count += 1

        min_score, top_k = _scoring(ctx)
        # The receipt's retrieval stage, kept from the first attempt so a failed turn records what
        # was asked (the exact query and model) and what went wrong, never only a log line.
        retrieval: dict[str, object] = {
            "status": "pending", "error": None, "state": state, "source": origin, "query": source,
            "model": snapshot.generation.model if snapshot.generation else None, "min_score": min_score, "top_k": top_k,
            "embedding_requests": 0, "ms": 0.0,
        }

        def exchange(check: RerankCheck | JevCheck | None) -> dict[str, object]:
            """A service exchange as transmitted, or its absence (nothing sent)."""
            return {
                "request": check.request if check else None, "attempts": check.attempts if check else 0,
                "http_status": check.http_status if check else None, "response": check.response if check else None,
                "error": check.error if check else None,
            }

        def store(choice: _Choice | None, failure: Mapping[str, str] | None, skills: Sequence[_Decision]) -> str:
            """Write this turn's receipt; ``written`` or ``failed`` (warned, the turn goes on)."""
            retrieval["embedding_requests"] = count
            check = choice.check if choice else None
            record = {
                "session_id": session_id, "turn_id": turn_id, "time": time.time(),
                "message": message, "previous_assistant_message": previous,
                # The ranking that served the turn, and the failed stage it fell back from.
                "path": None if choice is None else "jev" if choice.jev == "ok" else "rerank" if choice.rerank == "ok"
                else "embedding" if retrieval["status"] == "ok" else "exact",
                "fallback": None if choice is None else "rerank_failed" if choice.rerank == "failed" else "jev_failed" if choice.jev == "failed" else None,
                "failure": failure,
                "retrieval": retrieval,
                "rerank": {
                    "status": choice.rerank if choice else "skipped" if rerank.enabled else "off",
                    **asdict(rerank), "pool": choice.pool if choice else 0, "ms": choice.rerank_ms if choice else 0.0,
                    **exchange(choice.reranked if choice else None),
                },
                "jev": {
                    "status": choice.jev if choice else "skipped" if jev.enabled else "off",
                    **asdict(jev), "ms": choice.jev_ms if choice else 0.0, "revision": JEV_REVISION,
                    **exchange(check), "usage": check.usage if check else None,
                    # No provider reply carries a charge and no price source is configured here, so
                    # the cost of a turn is recorded as unknown rather than estimated.
                    "cost": None,
                },
                "skills": [asdict(decision) for decision in skills],
                "ms": (time.monotonic() - started) * 1000,
            }
            try:
                _write_receipt(get_hermes_home(), record)
            except OSError as error:
                logger.warning("skill_recommendation receipt_failed: %s", type(error).__name__)
                return "failed"
            return "written"

        stage, scored = "retrieval", None
        retrieval_started = time.monotonic()
        try:
            key = get_secret("VOYAGE_AI_API_KEY", "")
            if not isinstance(key, str):
                raise ValueError("Voyage credential must be a string")
            if key and snapshot.generation is not None:
                scored = rank(
                    source, snapshot.generation, _unfiltered(key, snapshot.generation.model),
                    on_embedding_request=counted,
                )
                retrieval.update(status="ok", ms=(time.monotonic() - retrieval_started) * 1000)
            else:
                # No query embedding is possible: serve exact triggers rather than lose the turn's
                # recommendations. A key added after startup ranks again once the worker indexes.
                if not key:
                    _voyage_missing()
                retrieval.update(status="skipped", error="no_credential" if not key else "no_index")
            stage = "selection"
            # Anti-triggers and the Jev check read only what the human typed, never the expanded
            # retrieval query.
            anti = _anti_triggered(snapshot.anti_triggers, user_message)
            loaded = _loaded_skills(conversation_history) & snapshot.descriptions.keys()
            excluded: dict[str, _Stage] = {**dict.fromkeys(loaded, "loaded"), **dict.fromkeys(anti, "anti")}
            exact = [
                row["name"] for row in _exact_matches(snapshot.triggers, user_message)
                if row["name"] not in excluded
            ]
            named = _name_only_matches(snapshot.triggers, user_message) & set(exact)
            reasons = _matched_by(snapshot.triggers, user_message)
            choice = _exact_only(rerank, jev) if scored is None else _choose(
                scored, excluded, min_score, top_k, rerank, jev,
                snapshot.passages, source, message, key,
                previous_assistant_message=previous, named=named, exact=exact,
            )
        except Exception as error:
            if stage == "retrieval":
                retrieval.update(
                    status="failed", error=type(error).__name__, ms=(time.monotonic() - retrieval_started) * 1000,
                )
            receipt = store(
                None, {"stage": stage, "error": type(error).__name__},
                [] if scored is None else [_Decision(name, score, path) for name, score, path in scored.skills],
            )
            logger.warning("skill recommendation failed: %s stage=%s receipt=%s", type(error).__name__, stage, receipt)
            return None
        dropped = named - choice.named if choice.named is not None else set()
        exact = [name for name in exact if name not in dropped]
        ranked = _entries(exact, reasons, choice)
        # The worker discovered the snapshot outside any session, so it cannot know this turn's
        # platform. Native eligibility, read here in the turn's context, drops what skill_view
        # would refuse on this platform.
        shown = [entry for entry in ranked if not _is_skill_disabled(entry.name)]
        shown_names, ranked_names = {entry.name for entry in shown}, {entry.name for entry in ranked}
        for decision in choice.decisions.values():
            if decision.skill in shown_names:
                decision.stage = "recommended"
            elif decision.skill in ranked_names:
                decision.stage = "disabled"
            elif decision.skill in dropped:
                decision.stage = "name_dropped"
        receipt = store(choice, None, list(choice.decisions.values()))
        logger.info("skill_recommendation session=%s turn=%s retrieval_query=%s query_source=%s exact=%d semantic=%d disabled=%d anti=%d loaded=%d rerank=%s rerank_ms=%.1f pool=%d jev=%s jev_ms=%.1f passed=%d name_dropped=%d embedding_requests=%d snapshot_age_s=%.1f waited_ms=%.1f receipt=%s ms=%.1f", session_id, turn_id, state, origin, len(exact), len(choice.rows), len(ranked) - len(shown), len(anti), len(loaded), choice.rerank, choice.rerank_ms, choice.pool, choice.jev, choice.jev_ms, choice.passed, len(dropped), count, max(0.0, time.monotonic() - snapshot.published), waited_ms, receipt, (time.monotonic() - started) * 1000)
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
        skills, so either case keeps today's query-time discovery."""
        from agent.skill_utils import get_project_skills_dirs

        if _setting(ctx, "refresh.enabled", True) is False:
            return None
        snapshot = _SNAPSHOTS.get(hermes_home_key())
        if snapshot is None or get_project_skills_dirs():
            return None
        return snapshot

    def query_from_snapshot(query: str, outgoing: str, snapshot: _Snapshot) -> str:
        """skill_query ranked exactly as a turn ranks: no discovery, and the query embedding is the
        only embedding request (rerank and Jev still run per query when enabled), so it may miss a
        skill edit until the worker's next refresh. ``"snapshot"`` says so;
        ``"fresh"`` stays reserved for answers validated at query time. *outgoing* is the redacted
        *query* that every provider request carries."""
        failure = _DISCOVERY_ERRORS.get(hermes_home_key())
        if failure is not None:
            return json.dumps(
                {"success": False, "exact": [], "semantic": [], "semantic_status": "discovery_failed", "error": failure},
                ensure_ascii=False,
            )
        anti = _anti_triggered(snapshot.anti_triggers, query)
        exact = [row for row in _exact_matches(snapshot.triggers, query) if row["name"] not in anti]
        named = _name_only_matches(snapshot.triggers, query) & {row["name"] for row in exact}
        reasons = _matched_by(snapshot.triggers, query)
        key = get_secret("VOYAGE_AI_API_KEY", "")
        if not isinstance(key, str):
            raise ValueError("Voyage credential must be a string")
        min_score, top_k = _scoring(ctx)
        rerank, jev = _rerank_settings(ctx), _jev_settings(ctx)
        if not key or snapshot.generation is None:
            if not key:
                _voyage_missing()
            choice, status = _exact_only(rerank, jev), "exact_only"
        else:
            try:
                scored = rank(outgoing, snapshot.generation, _unfiltered(key, snapshot.generation.model))
            except SemanticUnavailable as exc:
                return json.dumps(
                    {
                        "success": False,
                        "exact": [row for row in exact if not _is_skill_disabled(row["name"])],
                        "semantic": [],
                        "semantic_status": "unavailable",
                        "error": str(exc),
                    },
                    ensure_ascii=False,
                )
            choice, status = _choose(
                scored, dict.fromkeys(anti, "anti"), min_score, top_k, rerank, jev,
                snapshot.passages, outgoing, outgoing, key, previous_assistant_message="", named=named,
                exact=[row["name"] for row in exact],
            ), "snapshot"
        exact_scores = choice.exact or {}
        dropped = named - choice.named if choice.named is not None else set()
        exact = [row for row in exact if row["name"] not in dropped]
        # The worker discovered the snapshot outside this call's context; native eligibility, read
        # here, drops what skill_view would refuse to the caller, as turns do before injecting.
        shown_exact = [row for row in exact if not _is_skill_disabled(row["name"])]
        semantic = [row for row in choice.rows if not _is_skill_disabled(row[0])]
        disabled = len(exact) - len(shown_exact) + len(choice.rows) - len(semantic)
        logger.info("skill_query source=snapshot semantic=%d anti=%d disabled=%d rerank=%s rerank_ms=%.1f pool=%d jev=%s jev_ms=%.1f passed=%d name_dropped=%d snapshot_age_s=%.1f", len(semantic), len(anti), disabled, choice.rerank, choice.rerank_ms, choice.pool, choice.jev, choice.jev_ms, choice.passed, len(dropped), max(0.0, time.monotonic() - snapshot.published))
        categories = {item.name: item.category for item in snapshot.candidates}
        exact_rows = []
        for row in shown_exact:
            name = row["name"]
            extra: dict[str, object] = {"category": categories[name], "matched_by": reasons[name]}
            if name in exact_scores:
                noul, document = exact_scores[name]
                extra.update(score=_reported(noul), match=_match(document))
            exact_rows.append({**row, **extra})
        exact_rows.sort(key=lambda row: ("score" in row, -float(row.get("score", 0.0))))
        return json.dumps(
            {
                "success": True,
                "exact": exact_rows,
                "semantic": [
                    {"name": name, "description": snapshot.descriptions[name], "score": _reported(score),
                     "match": _match(document), "category": categories[name], "matched_by": "semantic"}
                    for name, score, document in semantic
                ],
                "semantic_status": status,
            },
            ensure_ascii=False,
        )

    def skill_query(arguments: Mapping[str, object], **kwargs: object) -> str:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        # Providers get the query redacted like a turn's message; exact and anti-trigger matching
        # keep the original text.
        outgoing = _redact(query)
        snapshot = query_snapshot()
        if snapshot is not None:
            return query_from_snapshot(query, outgoing, snapshot)
        try:
            candidates = _candidates()
        except SkillDiscoveryFailed as exc:
            return json.dumps(
                {
                    "success": False,
                    "exact": [],
                    "semantic": [],
                    "semantic_status": "discovery_failed",
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        anti = _anti_triggered(_anti_index(candidates), query)
        exact = [row for row in _exact_matches(_compiled_triggers(candidates), query) if row["name"] not in anti]
        named = _name_only_matches(_compiled_triggers(candidates), query) & {row["name"] for row in exact}
        reasons = _matched_by(_compiled_triggers(candidates), query)
        exact_scores: Mapping[str, tuple[float, str]] = {}
        model = _setting(ctx, "semantic.model", "voyage-4-large")
        key = get_secret("VOYAGE_AI_API_KEY", "")
        if not isinstance(model, str) or not model:
            raise ValueError("semantic.model must be a nonempty string")
        if not isinstance(key, str):
            raise ValueError("Voyage credential must be a string")
        min_score, top_k = _scoring(ctx)
        error: str | None = None
        semantic: _Ranked = []
        status = "fresh" if key else "exact_only"
        scored: Scores | None = None
        if not key:
            _voyage_missing()
        else:
            try:
                scored = recommendations(
                    outgoing,
                    candidates,
                    _index_path(get_hermes_home(), _library_state()[0][1]),
                    _unfiltered(key, model),
                )
            except SemanticUnavailable as exc:
                error = str(exc)
        if scored is not None:
            # Reranking and the Jev check are semantic transport too, so they run before the
            # eligibility re-check below. The query argument is both the message and the topic.
            choice = _choose(
                scored, dict.fromkeys(anti, "anti"), min_score, top_k, _rerank_settings(ctx), _jev_settings(ctx),
                _passages(candidates), outgoing, outgoing, key, previous_assistant_message="", named=named,
                exact=[row["name"] for row in exact],
            )
            semantic = choice.rows
            exact_scores = choice.exact or {}
            dropped = named - choice.named if choice.named is not None else set()
            exact = [row for row in exact if row["name"] not in dropped]
            logger.info("skill_query source=inline semantic=%d anti=%d rerank=%s rerank_ms=%.1f pool=%d jev=%s jev_ms=%.1f passed=%d name_dropped=%d", len(semantic), len(anti), choice.rerank, choice.rerank_ms, choice.pool, choice.jev, choice.jev_ms, choice.passed, len(dropped))
        try:
            refreshed = _candidates()
        except SkillDiscoveryFailed as exc:
            return json.dumps(
                {
                    "success": False,
                    "exact": [],
                    "semantic": [],
                    "semantic_status": "discovery_failed",
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        if candidates != refreshed:
            return json.dumps({
                "success": False,
                "exact": [],
                "semantic": [],
                "semantic_status": "stale",
                "error": "Skill eligibility changed during query; retry explicitly",
            })
        if error is not None:
            return json.dumps(
                {
                    "success": False,
                    "exact": exact,
                    "semantic": [],
                    "semantic_status": "unavailable",
                    "error": error,
                },
                ensure_ascii=False,
            )
        descriptions = {item.name: item.description for item in refreshed}
        categories = {item.name: item.category for item in refreshed}
        exact_rows = []
        for row in exact:
            name = row["name"]
            extra: dict[str, object] = {"category": categories[name], "matched_by": reasons[name]}
            if name in exact_scores:
                noul, document = exact_scores[name]
                extra.update(score=_reported(noul), match=_match(document))
            exact_rows.append({**row, **extra})
        exact_rows.sort(key=lambda row: ("score" in row, -float(row.get("score", 0.0))))
        return json.dumps(
            {
                "success": True,
                "exact": exact_rows,
                "semantic": [
                    {"name": name, "description": descriptions[name], "score": _reported(score),
                     "match": _match(document), "category": categories[name], "matched_by": "semantic"}
                    for name, score, document in semantic
                ],
                "semantic_status": status,
            },
            ensure_ascii=False,
        )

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


class _Refresher:
    def __init__(self, ctx: PluginContext) -> None:
        import random
        self.ctx = ctx
        self.home = get_hermes_home()
        self.key = hermes_home_key(self.home)
        self.path = self.home / "cache/skills/semantic_index.sqlite"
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
        snapshot = _Snapshot(
            candidates, _compiled_triggers(candidates), generation, time.monotonic(),
            _passages(candidates), {item.name: item.description for item in candidates},
            _anti_index(candidates),
        )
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
            generation = warm_generation(candidates, self.path, SemanticConfig(api_key="", model=self.model()))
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
        generation = current_generation(candidates, self.path, model)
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
                candidates, self.path, SemanticConfig(api_key=key, model=model),
                still_current=lambda: not self.stop.is_set() and _candidates_current(candidates),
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


def _start_refresher(ctx: PluginContext) -> _Refresher:
    """Start this profile's background worker in a copy of the registering context (Hermes home
    is context-local). ``refresh.enabled: false`` keeps only the one-shot startup warm-up, so turn
    recommendations stay frozen at what it published (none when the stored index did not match the
    library) until the process restarts."""
    import contextvars

    worker = _Refresher(ctx)
    _REFRESHERS.append(worker)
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
