# hermes-skill-resolver

A Hermes plugin that picks the skills a turn needs. On each user turn it judges every skill in the library against the message, reads the text of the best candidates, and adds the names and descriptions of the few relevant skills to the turn. It also gives the model a `skill_query` tool to search the library. The model still loads a skill with the native `skill_view` tool.

## Why

- Stock Hermes lists every skill in the system prompt with a short description. The skills index builder clips each description to 60 characters by default. See `SKILL_PROMPT_DESC_LIMIT` in [`agent/skill_utils.py`](https://github.com/NousResearch/hermes-agent/blob/1b46f09601f39963c7963b93b2c226f767bf7c42/agent/skill_utils.py#L807), which `build_skills_system_prompt` in `agent/prompt_builder.py` uses. The `skills.index_desc_limit` setting raises the limit to at most 1024.
- With hundreds of skills, the model chooses from names and clipped descriptions. It often loads the wrong skill, or none.
- This plugin indexes each skill's complete `SKILL.md` body and its `.md` and `.json` reference files, not only the description.
- On each turn it asks Jev about every skill, by name, description and trigger phrases. Jev is a decision model from TypeSafe that answers many yes-or-no questions about one text at once. Voyage embeddings meanwhile search the full text, which finds a skill whose description never mentions the task.
- Jev then reads the text of the best candidates and decides. Voyage rerank picks the reference file that fits each one. Only the names and descriptions of the skills that pass reach the turn, or nothing.
- It adds the `skill_query` tool, so the model can search the library when it needs to.

## Requirements

- [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren). Upstream Hermes does not work. Its `pre_llm_call` hook does not pass the `is_user_turn`, `available_tools` and `retrieval_query` fields. Upstream also has no `agent.retrieval_query` module and no `skills_list(fresh=True)` listing.
- A TypeSafe key in `TYPESAFE_AI_JEV_KEY`. Without it the plugin ranks with Voyage alone, which finds far fewer of the right skills, and it logs one warning.
- A Voyage AI API key in `VOYAGE_AI_API_KEY`. Without it the plugin judges skills with Jev alone, names no reference files, and logs one warning. Without both keys it recommends only skills whose trigger phrases appear in the message.
- The Python packages `httpx` and `numpy`. `plugin.yaml` declares them.

## Install

1. Install the plugin into the profile and enable it:

   ```bash
   hermes plugins install grantjayy/hermes-skill-resolver --enable
   ```

2. Add `VOYAGE_AI_API_KEY=...` and `TYPESAFE_AI_JEV_KEY=...` to the profile's `.env` file.
3. Restart Hermes. The background worker indexes the library once. It does not embed unchanged text again.
4. If you saved a tool selection with `hermes tools`, turn on the `hermes-skill-resolver` toolset there. Without a saved selection, the toolset is on by default.

## Configuration

Settings live under `plugins.entries.hermes-skill-resolver.settings` in the profile's `config.yaml`. Every value below is the default. The polling worker starts with the `refresh.enabled` and `refresh.interval_seconds` values that it reads at startup, so restart Hermes to change polling. `skill_query` rereads `refresh.enabled` on each call. The plugin rereads every other setting each time it uses it, so an edit needs no restart.

```yaml
plugins:
  entries:
    hermes-skill-resolver:
      settings:
        semantic:
          model: voyage-4-large
          min_score: 0.45
          top_k: 5
        rerank:
          enabled: true
          model: rerank-2.5
          pool_size: 40
          timeout: 4
          min_score: 0.5
          doc_chars: 2000
        jev:
          enabled: true
          model: jev-1.16.0
          candidates: 16
          doc_chars: 2000
          min_score: 0.6
          timeout: 2
        refresh:
          enabled: true
          interval_seconds: 30
        stable_skills: []
```

- `semantic.model`: the Voyage embedding model. `voyage-4-large` is the only supported value.
- `semantic.min_score`: the lowest embedding score a skill needs when neither Jev nor rerank answers. A number from -1 to 1.
- `semantic.top_k`: the most ranked skills that a turn or a `skill_query` call returns.
- `rerank.enabled`: let Voyage rerank pick each skill's best file, and rank the skills when Jev gives no answer.
- `rerank.model`: the Voyage rerank model.
- `rerank.pool_size`: the most documents that go to the reranker.
- `rerank.timeout`: the seconds the rerank call may take.
- `rerank.min_score`: the lowest rerank relevance a skill needs when Jev gives no answer. A number from 0 to 1.
- `rerank.doc_chars`: how many characters of each document the reranker reads.
- `jev.enabled`: judge the skills with Jev.
- `jev.model`: the TypeSafe Jev model. The question wording was measured against `jev-1.16.0`.
- `jev.candidates`: how many of the best skills from the first round Jev reads in the second. The index adds up to 8 more.
- `jev.doc_chars`: how many characters of each candidate's `SKILL.md` Jev reads.
- `jev.min_score`: the lowest Jev score a skill needs. A number from 0 to 1.
- `jev.timeout`: the seconds each Jev call may take.
- `refresh.enabled`: keep the index current in the background. When it is false, the plugin prepares the index once at startup.
- `refresh.interval_seconds`: how often the background worker checks the library for changes.
- `stable_skills`: skill names that agents may not edit with `skill_manage`, `write_file` or `patch`, in any session. Name the way to change such a skill in its frontmatter, under `edit_policy`.

An invalid `semantic.min_score`, `semantic.top_k`, `rerank.*`, `jev.*` or `stable_skills` value keeps its default and logs a warning. It never fails a turn. The plugin does not check `semantic.model` or the `refresh` settings this way.

When the profile has no `plugins.entries.hermes-skill-resolver.settings`, the plugin reads the settings under the plugin's earlier ID. It then logs one warning that asks you to move them.

## How it works

A background worker in each profile reads the skill library through the Hermes skill listing. It splits each `SKILL.md` and each `.md` or `.json` file under `references/` into chunks. It embeds the chunks with Voyage and stores the vectors in SQLite under `cache/skills/`. Profiles under one Hermes home share the stored vectors, so the worker embeds an edit only once. The process of a scheduled job has no worker, because the job's agent turn runs in the gateway.

On each user turn, the `pre_llm_call` hook runs two rounds of parallel requests:

1. **Find.** Jev answers one question about every skill, from its name, description and trigger phrases. Voyage embeds the message, and the plugin scores every indexed document against it.
2. **Decide.** Jev reads the start of each candidate's `SKILL.md` and answers again. Its score orders the skills, and its floor cuts them. Voyage rerank picks each candidate's best file.

The skills that pass reach the turn in a `<relevant_skills>` block. Each entry shows the name, the score, the reason it matched, the description and the exact `skill_view` calls.

The plugin reads the task itself. When Hermes puts a skill's whole text in front of a message, because a card preloads it or someone invokes it, only the text after it counts, and that skill is not recommended again.

A skill whose declared trigger phrase appears in the message joins the list without ranking. The plugin leaves out a skill that the conversation already loaded, and a skill whose anti-trigger phrase appears in the message.

`skill_query(query)` ranks the library the same way for one query. It returns names, descriptions, scores and the best matching file. It never returns a skill body.

After startup, a failed call never blocks a turn. The next best answer decides: Jev's first round, then rerank, then the embedding. Startup works differently. Gateway messages wait for the first snapshot, and a failed startup refuses them. See [Turns and startup](docs/reference.md#turns-and-startup).

Each provider receives the data below. The query is what the person typed, or the `skill_query` argument. On a turn, the previous visible assistant reply goes with it, because a message like "yes, do it" names no task. The plugin redacts credentials in everything it sends, skill text included.

- Voyage embeddings get the full text of every indexed skill document at index time, plus each query.
- Voyage rerank gets the query and excerpts of the candidate skills.
- TypeSafe Jev gets the query, the name, description and trigger phrases of every skill, and excerpts of the candidate skills.

Each turn writes a private receipt of every ranking stage under the profile's `cache/scratch/`.

The [reference](docs/reference.md) describes discovery, the index, the injected block, the log fields and the test setup.

## Tests

Set up the test environment and the `gate` function in the [reference](docs/reference.md#run-the-tests). Then run each file:

```bash
for f in test_skills test_resolver_settings test_approval_context test_stage_receipts test_stable_skills test_discovery_race; do
  mkdir -p "$WORK/tmp/$f"
  gate "$PLUGIN/tests/$f.py" -j 1 --file-retries 0 --file-timeout 900 --scratch-directory "$WORK/tmp/$f" -- -p no:cacheprovider --junitxml="$WORK/$f.xml"
done
```

## License

MIT. See [LICENSE](LICENSE).
