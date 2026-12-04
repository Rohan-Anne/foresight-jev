# draft_then_jev (v1) — one cheap draft call to prune Jev's input and skip Jev when confident

**Owner:** Arya · **Group:** A (skip) + B (prune) · **Status:** card written before any run
Code: `jevbench/techniques/draft.py`, variants in `draft_variants.py`, tests in `tests/test_draft.py`.

## Method
At every step, one call to a cheap **drafter** returns a score for every element and a proposed action:
1. **Skip (A):** if the proposal is a click, type or select (never DONE or BLOCKED), and P(op)·P(target) ≥ `accept`,
   execute it with no Jev call.
2. **Prune (B):** otherwise Jev sees only the top-`keep` elements by draft score. Every action of a kept element
   stays (select options travel together), and controls are always kept.
3. **Rescue:** if Jev answers BLOCKED or with confidence < `rescue` on the pruned page, ask Jev again on the full
   page. That costs an extra call, but only on uncertain steps.

Drafters:
- **Laya** (0.3B, local, same /v1/systemone protocol as Jev): the intended setting.
- **qwen2.5:0.5b** (chat): for stand-in runs where Laya plays Jev, because drafting with the policy itself is
  circular, and the code refuses it.
- **lexical** (no model): a floor; it ranks only and never proposes.

This is the Foresight speculation gate made cost-only. Jev runs only when the cheap guess is not trusted. The
latency version, which guesses the next page and drafts ahead, needs a new harness capability; see step 3 in
README.

## Variants (thresholds fixed now, not tuned on test)
| variant | drafter | keep | accept | rescue |
|---|---|---|---|---|
| `laya_prune15` | Laya | 15 | – | 0.5 |
| `laya_prune25` | Laya | 25 | – | 0.5 |
| `laya_skip90` | Laya | – | 0.9 | – |
| `laya_skip90_prune15` | Laya | 15 | 0.9 | 0.5 |
| `lex_prune15` | lexical | 15 | – | 0.5 |
| `chat_prune15` | qwen 0.5B | 15 | – | 0.5 |
| `chat_skip90_prune15` | qwen 0.5B | 15 | 0.9 | 0.5 |
| `laya_prune15_text1500` | Laya | 15 + text cut to 1500 | – | 0.5 |
| `laya_skip90_prune15_text1500` | Laya | 15 + text cut to 1500 | 0.9 | 0.5 |
| `lex_prune15_text1500` | lexical | 15 + text cut to 1500 | – | 0.5 |
The `text1500` rows were added after the prune_probe stand-in run showed that cutting text is nearly free (−15%
tokens, 99.7% same decision). They were added before any draft_then_jev run.
| `laya_prune_mass95` | Laya | adaptive: fewest elements holding 95% of Laya's probability (5–20); **full page if more than 20 are needed** | – | 0.5 |
| `laya_skip90_prune_mass95` | Laya | same adaptive rule | 0.9 | 0.5 |
The adaptive rows answer a design question raised in review: **if Laya prunes the right element, does Jev re-run
on the full page?** Only when Jev is unsure (rescue), because Jev cannot tell that an element was removed. If it
confidently picks a wrong element from the shortlist, nothing fires. The adaptive rule moves the guard to the draft
side: prune only when Laya's probability is concentrated, and send the full page when it is spread out. Every
pruned step now logs `kept_nodes` and `pruned_mass`, so the rate at which the human's target was pruned away can be
measured offline against the gold node ids.
`prune_actions` (the existing lexical top-25 + 1500-char text) is run alongside as the reference pruner.

## Hypotheses (Mind2Web test_task, official macro step SR, 5-point non-inferiority margin)
- **H1:** `laya_prune15` cuts Jev input tokens by ≥ 40% at ≤ 1.15 Jev calls/step, and is non-inferior.
  Reason: on 50-candidate pages, Laya's top-15 should contain Jev's choice on ≥ 90% of steps.
- **H2:** `laya_prune15` keeps Jev's choice more often than `lex_prune15` and `prune_actions`: higher agreement
  with baseline at the same or lower token count.
- **H3:** `laya_skip90` skips Jev on 15–35% of steps. Accepted steps agree with baseline on ≥ 90%, and the
  variant is non-inferior. This is the main risk: Laya's confidence may be over-confident on Mind2Web.
- **H4b:** the `text1500` variants save about 15 more points of tokens than their uncut versions, with the same agreement.
- **H4:** `laya_skip90_prune15` gives the lowest Jev tokens per step: ≥ 50% below baseline.
- **H6:** `laya_prune_mass95` removes the human's target on ≤ 3% of steps, versus `laya_prune15`. It prunes on ≥ 60% of steps and keeps ≥ 70% of `laya_prune15`'s token saving.
- **H5 (stand-in), resolved before the run:** qwen2.5:0.5b is not a usable drafter. Its ranking is a numeric
  pattern (1, 11, 21, 23, 25…), and it always reports confidence 1, so the skip gate would accept wrong actions.
  The `chat_*` variants are kept in code but dropped from runs. Stand-in runs use the lexical drafter.
- Draft cost (aux tokens and ms) is reported separately. On Jev it must be compared with Jev's price; the local Laya
  call costs about 1–2 s on a laptop with Apple-silicon GPU (MPS), and less on a GPU.

## Running it (with a Jev key)

**1. Serve Laya, the drafter, on port 8791.** This is a separate process, like the text helper. It runs on CPU, a
Mac's GPU (MPS) or CUDA, and about 1–2 s per call on an Apple-silicon laptop.
```
python -m venv ~/laya-env && ~/laya-env/bin/pip install laya huggingface_hub
~/laya-env/bin/hf download cklxx/laya-browser --revision 645cf366a2ae35f1086e8c20eff48f909bb49206 --local-dir ~/laya-browser
cd ~/laya-browser && ~/laya-env/bin/python laya_browser.py serve --port 8791     # wait for "laya-browser on http://127.0.0.1:8791"
curl -s http://127.0.0.1:8791/health                                           # {"ok": true, "model": "cklxx/laya-browser"}
```
If Laya runs elsewhere, set `JEVBENCH_LAYA_URL=http://host:port` in `.env` (the same setting `--backend laya`
uses). If it is not reachable, every step fails with "Laya drafter not reachable…": the run never silently falls
back to plain Jev.

About the model: `cklxx/laya-browser` is a community fine-tune (Apache-2.0, one author, about 300 downloads), not a
TypeSafe release. Its server runs Python code from the downloaded repo, so the download above is pinned to the
revision that was reviewed (September 29, 2026). Its model card lists `osunlp/Mind2Web` among its training data
without naming the split, so Laya's own Mind2Web scores may be inflated. This does not affect Jev runs, where Laya
only drafts.

**2. Set `TYPESAFE_API_KEY` in `.env`** as usual (`./jb doctor` shows it).

**3. Run** (the baseline is always included; `prune_actions` is the existing pruner, for reference):
```
V=jevbench.techniques.draft_variants
./jb compare prune_actions $V:LayaPrune15Text $V:LayaPruneAdaptive $V:LayaSkip $V:LayaSkipPruneAdaptive \
  $V:LexPrune15Text --tasks 100 --split test_task --out results/draft-v1
```
Cheaper first look: `--tasks 30 --max-jev-requests 2500`. All 12 variants are listed in the table above; any
subset can be compared.

**4. Read the result.** `results/draft-v1/report.md`. In it:
- "Jev-free steps" is the skip rate.
- "Jev calls/step" above 1.0 is the rescue rate.
- "Aux tokens/step" is the Laya draft. It runs locally, so it is not in the Jev cost verdict, but it is reported
  next to it.
- The verdict does not include time. Compare the Laya draft (median 515 ms on MPS in the pre-run check) with a Jev
  call (median 155 ms in `results/baseline-test_task-100`): a draft on every step makes each step several times
  slower unless it often skips Jev.

Every draft logs a `draft` event in `events.jsonl`: whether it was accepted, the proposal and its confidence, the
kept elements, the pruned probability mass, and whether a rescue happened. Paste the report under "Results" below.

**Plumbing only (no key, free):** `./jb compare <variants> --backend mock --tasks 3 --out results/mock-draft`. With
`JEVBENCH_LAYA_URL=http://127.0.0.1:8791` set, the mock plays Jev while the real Laya drafts.

**Stand-in (no key; Laya plays Jev, so the drafter must be smaller):** `./jb compare prune_actions $V:LexPrune15
$V:LexPrune15Text --backend laya --tasks 30`. The
`laya_*` variants refuse to run here, because drafting with the policy itself is circular. Never report these
numbers as Jev.

**After v1:** calibrate `accept` and `keep_mass` on the **train** split (`./jb mind2web download --split train`),
using the precision of accepted steps and the recall of Jev's choice in the kept set. That becomes v2.

## Results

### Pre-run check: mock Jev + real Laya drafter (plumbing, 3 tasks, 20 steps; not evidence)
`results/mock-jev-laya-draft`, with `JEVBENCH_DRAFT_URL=http://127.0.0.1:8791 --backend mock` (that setting is now `JEVBENCH_LAYA_URL`).
- 80/80 draft calls reached Laya (median 515 ms on MPS), were metered as `aux` and parsed. 0 step errors.
- **Laya is rarely confident on Mind2Web pages.** P(op)·P(target) had a median of 0.018 and a maximum of 0.852, so
  `accept=0.9` never fired (0 skips).
- `laya_prune_mass95` found Laya unsure, and pruned nothing, on 14 of 20 steps.
- Laya's top-15 left out a median of 41% of its own probability.
- Expectation for the Jev run: the `skip` variants will behave close to `prune`/baseline on Mind2Web, and the adaptive
  variants will prune rarely. Mind2Web's 50 candidates per page are raw-HTML labels, unlike the live pages Laya
  was trained on. Thresholds are unchanged; this note is recorded before any Jev run.

### Stand-in run (Laya plays Jev; NOT a Jev result)
`results/laya-standin-draft` · 30 test_task tasks, 327 steps, seed 0. Tokens are the harness's per-step estimates,
because Laya reports none, which is also why the report's verdicts read "no demonstrated cost reduction".

| technique | Jev tokens/step | Δ tokens | Jev calls/step | agree w/ baseline | step SR (macro) | Δ step SR [95% CI] | report verdict |
|---|---|---|---|---|---|---|---|
| baseline | 5,755 | – | 1.00 | 100% | 16.7% | – | – |
| prune_actions | 2,862 | −50.3% | 1.00 | 50.5% | 15.9% | −0.8 [−5.3, +3.8] | inconclusive |
| lex_prune15 | 3,764 | −34.6% | 1.04 | 45.3% | 17.8% | +1.1 [−3.7, +6.0] | not supported (tokens unreported; calls +4.5%) |
| lex_prune15_text1500 | 2,893 | −49.7% | 1.04 | 45.6% | 17.1% | +0.4 [−4.1, +5.1] | not supported (tokens unreported; calls +4.5%) |
Each technique had 5–6 error steps (invalid Laya responses).

## Interpretation (so far)
- Lexical pruning to 15 elements plus a 1500-character text cut halves the policy's input. Accuracy does not move
  measurably, and the rescue fires on 4% of steps.
- The policy's decision changes on about 55% of steps. Laya's 17% baseline (a floor effect) hides what that costs.
  **Only the Jev run can show whether pruning is safe.**
- Laya's low confidence on Mind2Web means its value as a drafter is best tested on replay or live runs (`./jb
  replay` / `./jb run`), where pages look like its training data. Mind2Web may understate it.

## Evidence from Jev runs of related pruners (December 4, 2026)

These come from `experiments/prune_llm.md`, not from a `draft_then_jev` run, but they bear on its variants:
- **The 1,500-character text cut changes Jev's choices.** On real Jev (30 test_task tasks), steps where only the
  text was cut got a different choice from plain Jev on 18.6% of steps, against 5.9% between two plain Jev runs.
  Step SR held (−1.0 points, CI −3.1 to +1.1). Laya changed 0.3% of its decisions under the same cut, so Laya
  stand-in results do not predict Jev's sensitivity to text. Treat the `text1500` variants as risky until a Jev run.
- **The lexical drafter loses the human's action often.** In `./jb prune-eval` (500 train steps, k=50), keeping its
  top 15 elements kept the human's action on 57.0% of expressible steps. Run any new drafter through `prune-eval`
  before spending Jev calls on it. The bar is `prune_rules` (99.6% kept, −19% billed Jev tokens on 100 tasks).
