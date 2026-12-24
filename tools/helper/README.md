# Helper agent: development tools

The helper answers questions about OpenMagFDM and prepares and runs analyses with a small language model on the user's
computer. The model is exchangeable: everything talks to it through the OpenAI-compatible chat API. The helper itself is in
`webui/helper`: `service.js` runs it in the server, `routes.js` is its API, `public/js/helper` its page.

| Path | Purpose |
|---|---|
| `../../webui/helper/catalog.json` | the llama.cpp build and the models, pinned by revision and SHA-256; those with a tier are offered to users |
| `fetch.cjs` | downloads them into a folder outside the repository |
| `eval/cases/` | the questions: `faq`, `absent` (not in the manuals), `yaml`, `tool` |
| `eval/score.cjs` | scores recorded answers, without a model |
| `eval/run.cjs` | asks a model and records its answers |
| `eval/agent.cjs` | puts a case to the helper's agent, in a made-up workspace |
| `eval/search.yaml`, `eval/search.cjs` | questions for tuning the search in the manuals, and its measurement |

```text
node tools/helper/fetch.cjs --to ../ai_models
node tools/helper/eval/run.cjs --files ../ai_models --out ../ai_models/results --model gemma-4-e2b --mode raw --solver3d PATH/MagFEM3D
node tools/helper/eval/run.cjs --score ../ai_models/results/FILE.json --solver3d PATH/MagFEM3D
```

`--mode raw` gives the question alone, `--mode oracle` also the section of the manual that answers it: the best that a search
in the manuals can do. `--mode search` gives what the search of the helper finds. `--mode agent` goes through the helper's
agent with its tools; with `--editor` a configuration is open, as on the page: the one that the case is about, or an unrelated
one. `--thinking 512` lets the model think before it answers, at most 512 tokens.

The agent (`webui/helper/agent.js`) runs on the AI SDK (`ai`), always against the given model server. Operations that change
something wait for the user; `webui/helper/policy.js` holds the approvals, one operation each, once. After an update of the
SDK run `webui/tests/helper-agent.test.js`: it plays broken and misled models.

The search (`webui/helper/retrieval.js`) compares the question with passages of `docs/` and with the FAQ
(`webui/helper/faq.yaml`, Japanese and English) by the vectors of an embedding model; without that model it compares words,
which finds little for Japanese questions, as the manuals are English.

```text
node tools/helper/eval/search.cjs --files ../ai_models --misses            # search.yaml, for tuning
node tools/helper/eval/search.cjs --files ../ai_models --cases             # the faq cases, only for measuring
```

Rules for the cases:

- Every `faq` and `yaml` case has a `reference`, a right answer that the tests score (3D edits are checked by MagFEM3D).
- `split: dev` cases may be used to tune prompts. `split: test` cases only measure.
- No case, and no rewording of one, goes into training data, into `faq.yaml` or into `search.yaml`.
- `faq.yaml` states what the manuals say: when a manual changes, its entries change with it.
