# Experiment card: prune_llm

Owner: Rohan
Group: B (cheaper Jev calls)
Technique: `jevbench/techniques/prune_llm.py` (version 1). Shipped result: `jevbench/techniques/prune_rules.py` (version 1)
Source: team tech spec, "From the action space, have a smaller LLM prune which actions aren't possible - Rohan".

## Idea

Before each Jev call, a small local LLM (Gemma 3 4B) drops page elements that cannot be the next step toward the goal. Jev then chooses from a shorter list.

Why the action list is the target: on `results/baseline-test_task-100`, each listed action costs Jev about 106 billed input tokens, while all of the page text costs about 1,500. At the median of 52 actions, the actions are about 5,500 of 7,700 tokens per call.

Working definition of "not possible": cannot be the next step toward this goal. Every offline candidate is technically clickable, so the literal "disabled or hidden" reading would prune almost nothing.

## Phase 1: pruner alone, no Jev calls (train split)

`./jb prune-eval` runs the technique's `decide` on exported train steps. It intercepts the Jev request instead of sending it and reports:
- **Gold action kept:** how often the human's action survives pruning, over steps where it is expressible at all.
- **Estimated Jev tokens saved:** measured from the exact Jev request body (upstream `choose`), with a fit to billed usage (median error 5.8%).

Data, already exported:
- `resources/mind2web/train.jsonl`: top-50 candidates, the benchmark protocol.
- `resources/mind2web/train-k250.jsonl`: top-250 candidates, closer to a live page.

Each has 7,775 steps. Runs use a 500-step sample, drawn by task, with seed 0.

### Where Jev's tokens go (500 train steps, estimated billed tokens)

| | k=50 | k=250 |
|---|---|---|
| Tokens per step | ~9,000 | ~28,500 |
| From dropdown options | 18% | 12% |
| From page text | 29% | 9% |
| Steps with dropdowns | 33% | 47% |
| Steps where the human picks a dropdown option | 4% | 4% |

### Reference: word-matching pruner (`prune_actions`, no LLM)

| Data | Gold action kept | Actions kept | Est. Jev tokens saved |
|---|---|---|---|
| k=50 | 70.7% | 38.7% | 62.9% |
| k=250 | 44.5% | 10.5% | 87.5% |

Folders: `results/prune-eval/lexical-k50`, `results/prune-eval/lexical-k250`. The 71% gold-kept figure matches the 71% agreement this pruner got with real Jev in the 5-task pilot. That is a sign that gold-kept tracks agreement.

**Why word matching fails (k=50, 461 expressible steps).** About half of the human's clicks share no words with the goal (201 of 394). They are navigation: "My flights", "Baggage info", "Cruises", "Sort by", date ranges. Word matching drops 58% of them but only 4% of clicks that do share words. Almost all of its losses come from that group, and an LLM pruner has to keep it. `prompt: "guided"` says so explicitly.

### Rule stage: keep each dropdown's best-matching options (no model)

`options_kept: N` keeps each dropdown's N options whose words best match the goal. It runs before any LLM.

| Data | Config | Gold action kept | Est. Jev tokens saved |
|---|---|---|---|
| k=50, all 7,775 train steps | `options_kept: 3` | 99.6% | 17.1% |
| k=50, all 7,775 train steps | `options_kept: 5` | 99.7% | 15.9% |
| k=250, 500 steps | `options_kept: 3` | 99.8% | 7.5% |

This rule alone is a free, model-free saving. It loses the human's action on about 0.4% of steps. Folders: `results/prune-eval/options*`.

### Gemma runs (k=50, stacked on `options_kept: 3`)

| Variant | Steps | Gold action kept | Est. Jev tokens saved | Pruner failures | Median time per step |
|---|---|---|---|---|---|
| `drop`, `basic` | 221 (stopped early) | 49.0% | 55.4% | 0% | 7.6 s |
| `drop`, `guided` | 100 | 43.2% | 54.8% | 0% | 8.0 s |
| `keep`, `guided` | 100 | 84.2% | 38.2% | 4% | 6.6 s |
| Rule stage alone, same 100 steps | 100 | 98.9% | 12.5% | 0% | <1 ms |

Folders: `results/prune-eval/gemma-*`. No variant reaches the Phase 1 bar of ≥97% gold kept. The guided prompt did not help drop mode. The `keep basic` variant was not run.

**Gemma also costs more than it can save.** Jev bills $0.042 per million input tokens and answered in a median 155 ms on `results/baseline-test_task-100`. Hosted Gemma 3 4B costs $0.05 per million input and $0.10 per million output tokens (OpenRouter, December 2026), and its prompt is about 880 tokens per step. Gemma's extra saving over the free rule stage is worth about the same as its own hosted cost, and locally it adds 6 to 8 seconds to a 0.15-second Jev call.

### Text cut (from PR #1, `draft_then_jev`)

Cutting page text to 1,500 characters keeps every action, so gold kept is 100% by construction. It saves 20.1% of estimated Jev tokens on its own, and 32.6% combined with `options_kept: 3` (99.6% gold kept). Folders: `results/prune-eval/pr1-*`. The same PR's word-matching drafter (top 15 elements) keeps the gold action on only 57.0% of steps.

## Phase 2: Jev check (`prune_rules`)

The free rules went to Jev as `jevbench/techniques/prune_rules.py`: `options_kept: 3`, with the text cut as an option (`text_chars`). These hypotheses were written after Phase 1, but before any Jev run of `prune_rules`:
- Cost: billed Jev input tokens per step fall by ≥10% (rule alone) and ≥25% (with the text cut).
- Accuracy: official step SR non-inferior to baseline within 5 percentage points.
- Agreement with baseline: close to Jev's own run-to-run agreement (about 91%).

## Results

All runs on Mind2Web `test_task` (original dataset, top-50 candidates), Jev 1.14, official macro scoring, paired over tasks with 2,000 bootstrap draws.

| Run | Tasks / steps | Δ billed Jev tokens [95% CI] | Δ step SR [95% CI] | Agree w/ baseline | Plain Jev's own agreement | Verdict |
|---|---|---|---|---|---|---|
| Rules + text cut (`text_chars: 1500`) | 30 / 327 | −27.5% [−36.5, −18.5] | −1.0 [−3.1, +1.1] | 82.6% | 93.6% | SUPPORTED |
| Rule only | 30 / 327 | −17.4% [−27.5, −7.1] | +1.4 [−0.2, +3.5] | 88.4% | not run | SUPPORTED |
| **Rule only, final** | **100 / 884** | **−19.0% [−25.5, −12.4]** | **+0.1 [−1.2, +1.5]** | **90.4%** | **91.5%** | **SUPPORTED** |
| Rule only, `test_website` (unseen websites) | 100 / 769 | −12.8% [−18.7, −7.0] | −1.1 [−2.6, +0.4] | 90.2% | 90.2% | SUPPORTED |
| Rule only, `test_domain` (unseen domains) | 100 / 665 | −3.6% [−6.6, −1.2] | +0.7 [−0.3, +1.7] | 92.2% | 91.9% | SUPPORTED |

Folders: `results/prune-rules-test_task-30`, `results/prune-rules-options-only-30`, `results/prune-rules-options-only-100`. The final run's step SR was 39.0% for `prune_rules` and 38.9% for plain Jev. 44 of 2,652 steps failed because the text helper returned no field value (15, 15 and 14 per technique). The 4,287 Jev calls across the three runs cost about $1.70.

The `test_website` and `test_domain` rows are one run (`results/prune-rules-web-domain-100`) on splits that no decision used. They needed 4,302 Jev calls, about $1.45. Text-helper failures were 7 to 13 steps per technique and split, spread evenly. `test_website` was scored under the previous `harness_hash`, before a fix that releases the socket guard between splits; the fix does not touch measured steps.

## Interpretation / failure analysis

- **The text cut is what changes Jev's choices.** On the 221 steps of the first run where only the text was cut, Jev chose differently from plain Jev on 18.6% of steps, against 5.9% for two plain runs. The rate barely depends on how much text was cut (16.7% for 1,500 to 3,000 characters, 17.2% above 5,000). Jev reads page text beyond the first 1,500 characters. In PR #1's stand-in run, the same cut changed 0.3% of Laya's decisions, so Laya is not a good proxy for Jev here.
- **The dropdown rule barely does.** In the final run, the rule changed the request on 261 of 884 steps. There, it chose differently from plain Jev on 13.0% of steps, against 7.7% for the second plain run. On the 623 unchanged steps, the rates were 8.2% and 8.8%. Step SR on the trimmed steps was 31.4% against 33.3%, within noise at this sample size.
- **Billed savings exceed the offline estimate** (19.0% against 12.4%), because Jev bills dropdown options more heavily than the offline token estimate assumes.
- **The saving depends on how many dropdowns a site has.** The rule changed Jev's request on 30% of `test_task` steps, 25% of `test_website` steps and 17% of `test_domain` steps, and the billed saving fell with it (−19.0%, −12.8%, −3.6%). On every split, step SR stayed within the 5-point margin and agreement with plain Jev matched plain Jev's own agreement. On the trimmed steps, the rule's choice differed from plain Jev's on 12.4% (`test_website`) and 10.3% (`test_domain`) of steps, against 9.3% and 7.8% for the second plain run.
- **The money is small.** The rule saves about 2,075 billed tokens per step, about $0.09 per 1,000 steps at $0.042 per million.
- **Not measured:** offline scoring gives Jev the human's history at every step, so the cost of a changed choice on a live site (extra steps or a failed task) is unknown. Check with `./jb run --suite online_mind2web` before claiming a saving per task.

## Decision: SUPPORTED for the dropdown rule; per-step LLM pruning REJECTED

- Ship `prune_rules` with its defaults (`options_kept: 3`, no text cut) as the Group B pruning result: −19% (`test_task`), −13% (`test_website`) and −4% (`test_domain`) billed Jev tokens at the same step SR, with no model call and under 1 ms per step.
- Stop the per-step Gemma pruner. It loses the gold action on 16% to 57% of steps, and costs about as much as it saves.
- Hold the text cut until a live check, or until a text reduction that keeps what Jev reads is found. It saves about 10 more points but changes Jev's choice on about 13 more steps in 100.
- Any future pruner must beat `prune_rules` on the same `prune-eval` sample and on a Jev run.
