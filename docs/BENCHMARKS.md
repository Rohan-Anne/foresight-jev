# How each benchmark is run, and every deviation from upstream

Anything that differs from the benchmark authors' setup is listed here. Report these deviations alongside results.

## Online-Mind2Web (headline, live)

**Source:** `osunlp/Online-Mind2Web` (gated on Hugging Face; accept the terms). 300 tasks, 136 websites, with `level` ∈ easy/medium/hard and a human `reference_length`. Task definitions are cached in `.runtime/datasets/`, and their hash is recorded in every manifest.

**Frozen subset `v1-100`** (`jevbench/suites/data/online_mind2web_subset_v1.json`):
- 100 task IDs, stratified by `level` in proportion to the full set: 27 easy / 47 medium / 26 hard. Seed 0. 72 websites.
- Use `--subset all` for the full 300.
- If the maintainers replace a task in the subset, loading fails loudly. Create `v2`; never substitute silently.

**Episode protocol:**
- The agent is unmodified `jev-ultrafast` at the pinned commit, starting at the task's `website`.
- Each episode runs in a fresh, isolated browser context, in a **visible** dedicated Chrome (many sites block headless browsers), from one machine and network. Record which machine and network you used.
- Budgets: 30 actions, 60 decisions, 600 s. The budget is a team choice; the leaderboard doesn't fix one, so state it.
- **Safety guard:** clicks matching pay / order / book / checkout / send / submit-order / sign in / sign up / register / subscribe / donate / delete, and typing into card / CVV / password / account-number fields, are removed from the actions offered. This applies identically to every technique, and hidden controls are logged per step (`safety_hidden_actions`). The guard extends Jev's own `JEV_SAFE` filter. Upside: no real purchases or account actions. Downside: a task that genuinely needs one of these controls cannot be completed. Count such cases in failure analysis.
- **Answer step (Option B):** the text helper writes `agent_final_answer` from the task, the action list and the final page text.
- **Trajectory:** written in the official **`online-mind2web-v2`** schema. One step per executed action, with a screenshot of the page *before* the action, Grammar-A action strings, `thought: null` (Jev has no free-text reasoning), and a final `TASK_COMPLETE -> ANSWER:` step with the final screenshot. Validated against the schema's rules before judging.

**Judging:**
- Upstream `src/` at commit `1a8db93` (MIT) is used, in mode `WebJudge_Online_Mind2Web_eval`, threshold 3, with the maintainers' recommended model `gpt-6-luna`.
- It runs in its own virtualenv with upstream's pinned requirements.

Deviations, all infrastructure only:
1. `gpt-6-luna` rejects `max_tokens` and `temperature=0`. For reasoning models we send `max_completion_tokens` = 512 + 4096 reasoning headroom and the default temperature. **Prompts, key-point extraction, image scoring and selection, the final prompt and label parsing are unchanged.** Consequence: the judge is not deterministic (temperature 1). Re-judging can flip borderline cases, so treat judge noise as part of the uncertainty, and human-validate.
2. Upstream's multiprocessing orchestration is replaced by a thread pool calling the same per-task `auto_eval`. Upstream's version breaks when there are fewer tasks than workers.
3. An empty judge response, or a judge API error such as a rate limit, is marked **UNVERIFIED** and retried by the next `./jb judge` (upstream would count it as failure). UNVERIFIED still counts as a failure in success rates, and is listed separately.

**Judge validation (required for claims):**
- `./jb label <campaign>` shows ~50 episodes **blind** (technique and verdict hidden), stratified half judged-success and half judged-failure.
- `./jb judge-agreement` gives agreement with a CI, plus false-positive and false-negative rates.
- The maintainers report ~87% agreement for `gpt-6-luna` on other agents. Check that it holds for Jev.

**Not comparable to the leaderboard unless** you submit trajectories through their process. The `v2` folders under `episodes/*/om2w/` are already in submission format, and they offer free auto-eval review. Our subset, step budget, safety guard and answer step all differ from what other agents ran with.

## Mind2Web (step-level, offline): the externally comparable setup

**Dataset (default `--dataset original`):**
- The paper's own test splits from `osunlp/Mind2Web` `test.zip`. The password is published in the official README; the authors ask that the unzipped files are **not redistributed**, so they live only in `.runtime/` (git-ignored).
- Split sizes, verified identical to the paper:

| Split | Tasks | Steps |
|---|---|---|
| Cross-Task | 252 | 2,094 |
| Cross-Website | 177 | 1,373 |
| Cross-Domain | 912 | 5,911 |

- `--dataset multimodal` (the SeeAct-era filtered version) is still available but is **not** what the paper reports on.

**Candidates:**
- MindAct protocol: the official ranker's top 50 (`scores_all_data.pkl`).
- Measured recall@50: 88.9% / 85.3% / 85.7%, which matches the paper's candidate generator. Steps whose target is not in the top 50 score 0, for every system.

**Scoring (headline = official):**
- Re-implements `OSU-NLP-Group/Mind2Web src/action_prediction/metric.py @ 33bd95c` exactly, unit-tested against a verbatim copy of `calculate_f1`:
  - token-**set** F1 on `"OP value"` (case-sensitive)
  - value only for TYPE/SELECT
  - element correct only if the target is in the top 50
  - step success = element correct and F1 = 1
  - **macro average over tasks**, which is what the paper reports
  - task success = all steps correct
- A lenient score (micro, case- and punctuation-insensitive) is shown only as a secondary table.

**Calibration (proves the pipeline matches the paper):**
- `jevbench/calibrate_mindact.py` runs the authors' released **MindAct** model through the authors' **own evaluation code** (vendored at the same commit) on **our** data pipeline: our step cache, our candidate ranks, our history construction.
- The only change to the vendored code is the device name, so it runs on Apple MPS instead of CUDA (see `.runtime/mindact/vendor/PATCH.md`).
- Reproducing the paper's Table 2 numbers for that model shows that data loading, candidates and scoring are faithful.
- Results go to `results/calibration/`.

Result for MindAct Flan-T5-L (`osunlp/MindAct_ActionPrediction_flan-t5-large`), full original test splits, top-50 candidates, macro averages, run on Apple MPS (Dec 3 to 4, 2026). Folder: `results/calibration/mindact-flan-t5-large/`.

| Split | Tasks / steps | Element Acc (ours / paper) | Op F1 (ours / paper) | Step SR (ours / paper) | Task SR (ours / paper) |
|---|---|---|---|---|---|
| test_task | 252 / 2,094 | 53.2 / 53.4 | 75.1 / 75.7 | 49.4 / 50.3 | 6.3 / 7.1 |
| test_website | 177 / 1,373 | 40.4 / 39.2 | 66.6 / 67.1 | 35.1 / 35.3 | 1.1 / 1.1 |
| test_domain | 912 / 5,911 | 39.2 / 39.7 | 65.9 / 67.2 | 35.9 / 37.3 | 2.5 / 2.7 |

Every metric is within 1.4 points of the paper's Table 2, so data loading, candidates and scoring reproduce the published protocol. Our numbers are slightly lower on most metrics. The cause is not established. The MPS device is one candidate.

**Jev's input (the agent's own observation format):**
- Candidates become Jev observed actions: inputs and textareas (and labels or wrappers containing exactly one) become TYPE_TEXT + CLICK; selects (or wrappers containing exactly one) become one SELECT per non-selected option; everything else becomes CLICK.
- Labels come from visible text, else `aria_label` / `title` / `alt` / `placeholder` / `value` / `name`. Unnamed dropdowns are named from nearby text.
- Page text is the cleaned page text (first 6,000 characters, Jev's cap).
- **Document order, capped at 250 actions**, exactly like Jev's live page reader. The Jev API rejects more than 255 choices per question.
- History is the human's previous actions (teacher forcing, as in the paper).
- TYPE values come from the text helper (upstream jev-ultrafast `field_text`). The text helper is part of the evaluated system and is stated in every report.
- Ceiling: 86.6% / 83.7% / 84.4% of steps are expressible in Jev's action space (target in the top 50 and a matching action under the 250 cap).

**Run the externally comparable evaluation:**
```bash
./jb compare --full --split test_task test_website test_domain --out results/m2w-official-baseline
./jb compare my_idea --full --split test_task test_website test_domain --out results/m2w-official-my_idea
```
- ~9,400 Jev calls per system.
- `--resume` continues an interrupted run (only fully completed tasks are kept).
- `report.md` prints our numbers next to the paper's Table 2.

**How to describe results externally:** "Zero-shot Jev (`jev-1.14.0`) with text helper X, MindAct top-50 candidate protocol, official Mind2Web metrics (macro), full original test splits." MindAct was fine-tuned on Mind2Web and the paper's GPT-4 row used 50 tasks with top-10 candidates; say so when comparing.

## WebArena (when hosting exists)

See [WEBARENA.md](WEBARENA.md). `string_match` answer tasks are now supported via the answer step: `exact_match` and `must_include`. `fuzzy_match` needs WebArena's LLM grader and is excluded.

## Built-in `core` suite

Five self-hosted toy apps with programmatic checks, self-validated by `./jb validate`. Use it only for free plumbing tests and CI (`--suite core --backend mock`). Never report its numbers.
