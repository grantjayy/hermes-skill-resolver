# hermes-skill-resolver reference

Maintainer detail for the plugin. The [README](../README.md) covers installation and settings.

## Plugin ID and stored state

The plugin ID is `hermes-skill-resolver`. It names the manifest, the install directory, the settings entry, the toolset and the background thread (`hermes-skill-resolver-refresh`).

Settings come from `plugins.entries.hermes-skill-resolver.settings`. When that entry has no `settings` mapping and the entry under the plugin's earlier ID has one, the plugin reads that one. The plugin logs one warning per profile and process that names both keys. The new entry wins whenever it has settings, even an empty mapping.

No stored path contains the plugin ID, so a renamed install reuses everything an earlier install wrote and embeds nothing again:

- `cache/skills/semantic_index-v2.sqlite`: the profile index.
- `cache/skills/semantic_index-v2-project-<digest>.sqlite`: one index per trusted project.
- `cache/skills/discovery-v2.json`: the saved discovery. A process that ends during a save leaves an unfinished `.discovery-v2_*.tmp` beside it. The next save of any process removes such files once they are an hour old.
- `<Hermes home>/cache/skills/shared_vectors.sqlite`: the vectors that every profile under one Hermes home shares.
- `cache/scratch/skill-recommendation-*`: the turn receipts.

When plugins register skills, the names of the index and of the saved discovery end in `-plugins-<digest>`, a digest of the names of those skills. Processes of one profile can differ in them: on a busy machine a plugin can miss its load timeout, and a process that started before a plugin update lacks the skills that the update added. In one file, each process would remove the rows of the other at every refresh. A new set of plugin skills fills its index from the shared vectors, so it embeds nothing again. The files of a set that no process has any more stay until you delete them.

`tests/test_resolver_settings.py` builds an index under the earlier ID, renames the install and checks that startup sends no embedding request.

The number in a file name is the layout of the file (`_LAYOUT`). A process keeps the plugin version that it started with, so after an update two versions run side by side until the older processes end. A version with another layout leaves the files of the other alone, and going back to the version before finds its files as they were. Both use the shared vectors, so an update embeds nothing again. Once no process runs the version that wrote them, you can delete the `semantic_index` and `discovery` files that have no number or a lower one. Keep `shared_vectors.sqlite`.

## Missing credentials

Both keys are read through the profile's secret scope on every use. The plugin logs one warning per profile, process and missing key.

Without `VOYAGE_AI_API_KEY`, the background worker publishes a snapshot with no index. The gateway then admits messages as usual. Jev alone judges the skills, and no reference file is named. Each turn receipt has a retrieval stage with `status: "skipped"`. After the key is added, the worker indexes on its next poll.

Without `TYPESAFE_AI_JEV_KEY`, the rerank result is served. The log line and the receipt report `sweep=no_credential` and `jev=no_credential`. A key that cannot be resolved at all, such as a read with no profile scope while multiplexing, is not treated as missing. It fails the sweep like an HTTP error.

Without both, only exact hits are recommended: declared triggers and bare skill names. The receipt has `path: "exact"`, and `skill_query` returns `success: true`, the exact rows and `semantic_status: "exact_only"`.

## Discovery

The plugin calls `tools.skills_tool.skills_list(fresh=True)`. That listing applies native project trust, quarantine, disabled, platform and environment rules, and name collision resolution. The fresh listing skips the normal listing cache.

Discovery fails closed. These cases return `semantic_status: "discovery_failed"` with the skill, its skill-relative path and the error class, never file contents:

- An unreadable skill or reference file.
- A malformed `description` or `triggers`.
- A reference that escapes its skill directory.
- An unreadable or dangling `references/` directory or entry, or a `references` path that is not a directory.
- A plugin metadata failure.

A skill with no `references/` directory contributes no reference documents. A `references/` tree that cannot be fully enumerated is a failure, not a short walk. A short walk would delete the missing documents' index rows while the query still reported success. No partial candidate set is indexed.

Supported reference formats are `.md` and `.json` under `references/`, walked recursively. `templates/`, `assets/` and `scripts/` hold code or payloads, so they are not indexed. Binary formats are not parsed. `skill_view` still serves those files. A FIFO, socket or device node with a supported suffix is skipped unread, because opening one could block. A dangling or unstatable entry fails the query, because it may be a real document. Directory symlinks are not followed, and every reference file is checked against its skill root. Indexing reads local files only.

## Index and embeddings

Each skill contributes one document for its record (name, description, triggers and full body) and one document per reference file. A document over the model's per-input token limit is split into ordered chunks that rejoin to the exact original text. A skill scores as its best chunk.

Every chunk has its own identity, the digest of its text on disk. A vector is stored and shared under that identity, so an edit renews exactly the chunks it touches. A removed document has its rows deleted.

Embedding requests respect the published Voyage limits for `voyage-4-large`: at most 1000 inputs and 120K tokens per request, and at most 32K tokens per input. Requests carry `truncation: false`, so an over-long input is an error, not a silently shortened prefix. The limits are applied before redaction. A mask can add a few bytes, far less than the distance between the byte bound and the real token count. A query over the per-input limit is embedded as its longest leading prefix within the limit.

Token counts come from the model's published tokenizer. `voyageai/voyage-4-large` at revision `bb931c2635a93efe400c24741363d8ff61d7bb32` is a Qwen2 ByteLevel BPE. It normalizes to NFC, covers all 256 byte symbols, has no unknown token and adds no BOS or EOS token. So it emits at most one token per NFC byte. The bound is the UTF-8 length of the NFC normalization. Raw UTF-8 length is not a bound, because NFC expands some code points. No `input_type` is sent, so Voyage adds no wrapper prompt.

A batch rejected mid-corpus rolls the whole transaction back and reports `semantic_status: "unavailable"`. The next attempt resumes from the last committed state.

Vectors are stored once per model and exact chunk text in the shared store. Each profile keeps its own index of the skills it may suggest. Provider calls never hold the index write lock. Publication is one short transaction that re-plans against the stored rows and refuses an obsolete plan: one whose skills were edited again since, or, when skills come or go, any change to the library. That holds for every writer: the worker, a start and an inline query. So a process that looked earlier never replaces the newer text of another one. A shared store that cannot be read fails the refresh before any provider call. A shared store that cannot be written still gets the paid vectors into the profile index, then fails the refresh. Parsed vectors are also cached as binary doubles, keyed by a digest of the stored JSON text. A process that already serves an index parses only the vectors that changed.

## skill_query

Normally `skill_query` serves the snapshot that the background worker last published, as turns do. It runs no discovery and embeds only the query. These answers report `semantic_status: "snapshot"`. They can miss an edit until the worker's next refresh. A successful `skill_manage` write wakes the worker at once, and the poll catches other edits.

`skill_query` discovers inline instead when `refresh.enabled` is false, when no snapshot exists yet, in a scheduled job's own process, or when the calling context has trusted project skill directories. The inline path checks the library and the index at query time and checks the metadata again after the provider calls. It reports `"fresh"`, or `"stale"` when the library changed during the query.

A query with trusted project skill directories keeps its own discovery in memory for the four most recently used project scopes. It never writes the saved discovery. It uses its own index, named by a digest of the main checkout of the project root, so every worktree of one repository shares it, apart from processes with other plugin skills.

Snapshot answers drop skills that native eligibility disables in the caller's context. While the worker's latest discovery has failed, they return `"discovery_failed"` with that error.

Each semantic row carries `match`: `"SKILL.md"`, or the skill-relative reference path that `skill_view(name, file_path=...)` accepts.

## Ranking

A lookup reads one task: the message as the person typed it. The channel backfill and any skill text that Hermes put in the message are removed first, whichever wraps the other. Skills that must not be recommended are removed before any request: those the conversation already holds and those with an anti-trigger in the message.

**Round 1** runs two searches at once.

- **Sweep.** Jev answers one yes-or-no question per skill of the library, in parallel requests to `POST https://api.typesafe.ai/v1/systemone` of at most 160 skills. A question holds the skill's name, description and first 8 triggers. The state holds `message`, `previous_assistant_message`, the `rules` for a yes and the skills that the message carries (`already_loaded`).
- **Index.** One Voyage request embeds the query, which is the last 1500 characters of the previous answer and the message. Every document is scored by its best chunk, with no floor.

**Round 2** starts when both are done.

- **Check.** Jev answers again about the sweep's best `jev.candidates` skills, the index's best 8 and every exact hit. The state now also holds, for each of them, the first `jev.doc_chars` characters of `SKILL.md` after its frontmatter and the first 400 of its best-matching reference file. The texts share a budget of 56,000 characters, so a long candidate list shortens each one.
- **Files.** `POST https://api.voyageai.com/v1/rerank` scores up to `rerank.pool_size` documents of the same skills, the best one of each skill first. Each skill names its highest-relevance document. Each document is sent as:

   ```
   Skill: <name>
   Skill description: <description>
   Reference file: <skill-relative path>        (or: Main skill file)

   <the document text after its YAML frontmatter, first rerank.doc_chars characters>
   ```

Skills with a check score at or over `jev.min_score` are kept, best first, up to `semantic.top_k`.

`message` is sent whole up to 6000 characters, and as its first 4000 and last 2000 beyond that. The reranker's query is cut the same way. `previous_assistant_message` is the last 3000 characters. The requests stay under Jev's limits of 64k tokens per request and 32k for the state with one question. The request shapes and the question wording live as constants in `semantic.py`. `JEV_REVISION` is a digest of the wording. Change any string, cap or state field only after a new offline evaluation.

### When a stage gives no answer

`path=` in the log and `path` in the receipt name the stage that decided. Each skill reports that stage's score.

| `path` | Decided by | When |
|---|---|---|
| `jev` | the check, at `jev.min_score` | normally |
| `sweep` | the sweep, at 0.9 or `jev.min_score` if that is higher | the check failed |
| `rerank` | rerank over the index's best documents, at `rerank.min_score` | Jev is off, has no key or failed |
| `embedding` | the index, at `semantic.min_score` | rerank is off or failed too |
| `exact` | declared triggers and bare names only | nothing else answered |

A failed part of the sweep loses only the sweep's opinion of its own skills (`sweep=partial`). A failed rerank or index leaves the check in charge.

Only Jev can tell a reply to the previous answer from a change of topic. So the last two rankings use the message alone, unless it is a bare approval: a task that the person left is never recommended.

When no connection can be opened at all, the log says `skill providers unavailable` and only exact hits remain. Failures log `skill jev sweep failed`, `skill jev check failed` or `skill rerank failed` with the exception type, or `skill embedding failed` with the reason. Jev retries one 429 or 529 once while `jev.timeout` has time left. All timeouts are httpx per-phase timeouts, not wall-clock caps. No warning includes a key or request content.

For offline tuning, `rerank_document(name, path="", doc_chars=2000)` returns the rerank text a turn would send, from the published snapshot. `semantic.rerank_scores(query, documents, *, api_key, model, timeout)` returns Voyage relevance scores in input order, or `None` after logging the failure.

## The injected block

A turn injects `<relevant_skills>`, one entry per skill sorted by score, then `</relevant_skills>`. Each entry is two lines:

```
- <name> (score 0.82, <matched by>, <category>): <full description>
  load: skill_view(name="<name>"), then skill_view(name="<name>", file_path="<best reference file>")
```

The second call is left out when the main skill file matched best. `<matched by>` is `semantic`, `name`, `trigger "<phrase>"`, or several of them. The category is left out when a skill has none. `skill_query` returns the same `score`, `matched_by`, `category` and `match`.

An exact hit is a skill whose declared trigger or bare name occurs in the message as a whole phrase, in any case. Exact hits join the check to be scored. A declared trigger stays in the list whatever its score. A bare name is often an ordinary word, so it stays only when its score reaches `jev.min_score`. When Jev is off or does not answer, every exact hit is kept without a score and leads in library order.

Anti-triggers are phrases in skill frontmatter: `metadata.hermes.anti_triggers` (or `anti-triggers`), else a top-level `anti_triggers` or `anti-triggers`, as a list or a single string. A skill is dropped when any phrase, lowercased and stripped, is a substring of the lowercased message. `skill_query` matches its `query` argument.

A skill counts as loaded when the history holds a `skill_view` result with `success: true`, a nonempty `content` and `name`, and no `file` key. Linked-file reads, dedup stubs, failed loads and unparseable results do not count. It also counts when this message or an earlier one carries its whole text: a preloaded skill, a slash invocation, a stacked invocation, a bundle, a channel's auto-loaded skill or the skills of a scheduled job.

## Previous answers and receipts

Turns send the latest visible assistant response before the current human message. The selector skips tool-call messages, reasoning, internal notices and messages from another session. An approval inherits the proposed action. A rejection or a change of topic does not. `skill_query` never reads conversation history. The plugin does not use the host's rewritten `retrieval_query`: the previous answer and the message found more of the right skills, so a lookup does not have to wait for the rewrite.

Credentials are redacted before any text leaves the process: the message, the previous answer, and the names, descriptions, triggers, paths and text of skills. Each input of the index is redacted on its own, so a long document is cut only where no credential lies across the cut. Matching and the index identities use the original text.

Each turn writes a receipt to a private directory under `cache/scratch/skill-recommendation-*`, on a thread beside the turn. It is redacted as a whole. It records each skill's scores and final stage, the check and rerank requests and responses, the status, timing and usage of each sweep request, model names and floors. The writer refuses unsafe symlink paths. Routine logs carry no message bodies or credentials.

## Turns and startup

The `pre_llm_call` hook runs only for marked human turns where `skill_view` is available. It never discovers the library, refreshes the index or embeds anything but the query. Turns serve the snapshot that the background worker last published. Until the next refresh, a new or edited skill is not recommended yet, and a deleted one may still be.

Gateway messages wait until the profile publishes its first snapshot. The `pre_gateway_dispatch` hook holds ordinary authorized messages outside the event loop. Internal events, gateway commands and unauthorized senders do not wait. If startup preparation fails, the gateway refuses the message before the model request and sends a startup failure notice. A missing Voyage key is not a failure: the worker publishes an exact-trigger snapshot.

CLI and other non-gateway calls wait for startup within the remaining `plugins.hook_callback_timeout`, minus the timeouts of both rounds. An expired wait logs `reason=warmup_pending`. A finished preparation without a snapshot logs `reason=no_snapshot`.

The worker discovers the library outside any session. Before injecting, a turn drops every skill that native eligibility disables in the turn's own context, including `skills.platform_disabled`. Turn recommendations never include a session's project skills. If the process working directory is itself a trusted project, its skills are recommended to every session of the profile.

## Background refresh

Each profile runs one background worker. It is the only part that rediscovers the library and refreshes the index. A successful `skill_manage` write wakes it through `post_tool_call`. A jittered poll every `refresh.interval_seconds` catches other edits. At startup it publishes from the stored index when the index matches the library. Otherwise it refreshes at once.

Most edits touch only the text of a skill: the body of its `SKILL.md` or a file under its `references/`. Such an edit does not rediscover the library. The worker checks the metadata of every watched file, reads the changed files again and replaces those documents. It logs `skill_discovery updated ms=<time>`. Everything else runs native discovery again and logs `skill_discovery scanned ms=<time>`: new frontmatter, an added, removed or renamed skill, a file outside `references/`, other permissions, a folder that was replaced, a link that leads elsewhere or to something new, a skill whose name another file claims too, a changed config or root, and any change in a trusted project.

Other edits can land while the worker reads. An edit to another skill does not hold up the new text; the next look finds it. When one of the skills that it reads is edited again, the worker starts over. After the third time it keeps the snapshot and retries after a pause.

Each profile saves validated discovery, after every scan and otherwise at most every 10 minutes. A restart reuses it when the library key matches, and brings its text up to date the same way. Saved data that needs a scan or is malformed logs `cache_rejected`. A failed cache write logs `cache_write_failed`.

A discovery failure keeps the last snapshot and logs the skill, path and error class. When only files under `references/` changed during a scan, the references of those skills are read again and the scan counts. What Hermes writes for its own bookkeeping, at a search root or in a folder such as `.locks`, does not matter. Any other change during a scan discards it, because the scan can hold something that was there for a moment only, or frontmatter that is half old and half new. A library that keeps changing keeps the snapshot, and the worker retries after a pause. The pause doubles per attempt, from 1.5 seconds up to the poll interval. Each discarded scan logs `skill_discovery scan_discarded attempt=<n> ms=<scan time> changed=<first path that moved>`. Profiles in one gateway process scan one at a time. While a scan runs, the interpreter's thread switch interval is 0.5 ms: a scan opens thousands of files and waits for the interpreter lock after each, so beside busy threads it would take minutes instead of seconds.

The process that Hermes starts for one run of a scheduled job has no background worker and loads no index. It runs a script or hands the job to the gateway, where every agent turn runs with the index. A `skill_query` call in such a process discovers inline.

`refresh.enabled: false` keeps only the one-time startup preparation. It reuses stored vectors but requests no new document embeddings. Recommendations stay frozen until the process restarts.

Provider work backs off on failure, up to 300 seconds. The worker resolves the Voyage key per job from the profile's own secret scope and stops publishing when the plugin unloads.

## Stable skills

By default every session may edit any skill, and a pin blocks only deletion. A `pre_tool_call` hook protects the skills in `stable_skills`. It blocks a `skill_manage` call that names one, including a batch that names one among others, and a `write_file` or `patch` call on a file inside one. This holds in every session: a chat, a worker, a subagent, a scheduled job and the background review.

The refusal sends the agent to `edit_policy` in the skill's frontmatter. State there who may order a change and how to apply it. The hook does not read that field.

The hook reads the arguments after the same coercion that the tool applies. When the background review sends a `skill_manage` call without a readable skill name, it refuses the call. A value that is not a list of names protects nothing and logs a warning. A skill that a trusted project keeps in its own repository is not protected, also when it has a listed name. The hook does not read shell commands, so it stops an agent's normal editing and is no security boundary.

On a busy machine the walk over the library can be slow. Hermes refuses every tool of every session for a minute after a hook that overran `plugins.hook_callback_timeout` (30 seconds by default). So the check ends after two thirds of that time, refuses its own call with a request to send it again, and logs a warning. Other tools go on.

## Log fields

A turn logs one `skill_recommendation` line. Its fields are `path=`, `exact=`, `semantic=`, `disabled=`, `anti=`, `loaded=`, `embed_ms=`, `sweep=`, `sweep_ms=`, `jev=`, `jev_ms=`, `rerank=`, `rerank_ms=`, `pool=`, `passed=`, `name_dropped=`, `embedding_requests=`, `snapshot_age_s=`, `waited_ms=` and `ms=`. `sweep=` is `off`, `no_credential`, `ok`, `partial` or `failed`. `jev=` is the check: `off`, `no_credential`, `ok`, `failed` or `skipped`. `rerank=` is `off`, `ok`, `failed` or `skipped`. A receipt that cannot be written logs `skill_recommendation receipt_failed`. `skill_query` logs a `skill_query` line with the same stage fields and `source=snapshot` or `source=inline`.

## Run the tests

The suites fake Voyage and TypeSafe and contact neither. Use a [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren) checkout at `2f4b211a8d8865353bce4f5e3d60f965a0e3fc69` to match the test-only pins. Use an installed Hermes tool store that contains Python and uv.

Set `HOST`, `PLUGIN` and `WORK` to absolute paths. `HOST` holds the host checkout and `PLUGIN` holds this repository. Choose a new `WORK` outside live Hermes storage. Set `TOOLS` to the Hermes tool store, such as `$HOME/.hermes/tools`. The recipe only reads that store.

Copy the Python and uv entries into the test directory. Read their entry names from `facts.json`.

```bash
mkdir -p "$WORK/home/tools" "$WORK/userhome" "$WORK/tmp" "$WORK/cache"
PM_PY=$(python3 - "$TOOLS" "$WORK/home/tools" <<'PY'
import json
from pathlib import Path
import shutil
import sys

source, target = map(Path, sys.argv[1:])
facts = json.loads((source / "facts.json").read_text())
picked = {name: facts["packages"][name] for name in ("python", "uv")}
for record in picked.values():
    shutil.copytree(source / record["entry"], target / record["entry"], symlinks=True)
(target / "facts.json").write_text(json.dumps({"schema": facts["schema"], "packages": picked}))
print(target / picked["python"]["entry"] / "bin" / "python3")
PY
)
env -i HOME="$WORK/userhome" PATH=/usr/bin:/bin "$PM_PY" -c 'import encodings, sys; print(sys.version)'
```

Build with the host package manager. The host export holds the locked runtime requirements but omits the host's `dev` and `test` groups. `tests/requirements-test.txt` supplies those groups and pins numpy to the host lock. None of them adds a runtime dependency.

```bash
cd "$HOST"
pm_build() {
  env -i HOME="$WORK/userhome" PATH=/usr/bin:/bin HERMES_HOME="$WORK/home" \
    HERMES_RUNTIME_DIR="$WORK/home/tools" TMPDIR="$WORK/tmp" PYTHONDONTWRITEBYTECODE=1 \
    "$PM_PY" -B -m pm.build_env "$@"
}
pm_build --source "$HOST" --export-requirements "$WORK/host-export.txt" --extra all --cache "$WORK/cache"
cat "$WORK/host-export.txt" "$PLUGIN/requirements.txt" "$PLUGIN/tests/requirements-test.txt" \
  > "$WORK/requirements.txt"
pm_build --requirements "$WORK/requirements.txt" --out "$WORK/test-venv" --python "$PM_PY" \
  --lock "$HOST/uv.lock" --cache "$WORK/cache"
```

Define the runner from the host checkout, then run the [test command](../README.md#tests). The runner starts each test file in a clean environment.

```bash
gate() {
  env -i HOME="$WORK/userhome" PATH=/usr/bin:/bin:/usr/sbin:/sbin HERMES_HOME="$WORK/home" \
    HERMES_RUNTIME_DIR="$WORK/home/tools" TMPDIR="$WORK/tmp" \
    HERMES_PYTHON="$WORK/test-venv/bin/python" PYTHONDONTWRITEBYTECODE=1 \
    /bin/bash scripts/run_tests.sh "$@"
}
```

Confirm that the runner reports `$WORK/test-venv/bin/python`. Read the exit status and the counts in each JUnit file. The gate runs one file at a time without retries and requires zero failures, errors and skips. `--file-timeout 900` is required, because `tests/test_skills.py` takes close to the runner's 300-second default. The runner leaves ignored `__pycache__` files in the plugin checkout, so run from a disposable clone.
