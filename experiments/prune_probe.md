# prune_probe (v1) — which parts of the observation does the policy need?

**Owner:** Arya · **Group:** B (cheaper calls) · **Status:** card written before any run

## What it is
A family of *probes*, not a technique to ship. Each variant removes or coarsens exactly ONE part of the page and
then calls the policy normally (`jevbench/techniques/prune_probe.py`, variants in `prune_probe_variants.py`):

| variant | change | question it answers |
|---|---|---|
| `probe_drop30` / `probe_drop60` | randomly drop 30% / 60% of click/fill/select elements (target NOT protected) | how fast does accuracy fall when a pruner is blind? |
| `probe_text_empty` | page text removed | does the policy read page text at all? |
| `probe_text1500` | page text cut to 1500 chars | is the head of the text enough? |
| `probe_labels20` | element labels cut to 20 chars | how much of the label is needed? |
| `probe_shuffle` | element order shuffled (token-neutral control) | does it rely on document order? |

It ports Foresight E3 (UI-prediction sensitivity). There the Laya target was protected. Here it is not, because a
real pruner cannot know the target. The results set two things: a budget for a future pruner, and the parts a
UI predictor has to get right.

## Hypotheses (fixed before running)
On Mind2Web `test_task`, scored with step SR as the official macro score:
- **H1 (text):** `probe_text_empty` loses ≤ 2 points of step SR and saves ≥ 30% of input tokens. The policies are
  mostly element-driven, so it should be non-inferior.
- **H2 (blind drop):** step SR falls about in proportion to `drop`, because the target survives with probability
  1 − drop: −30% relative at drop30 and −60% at drop60. Neither is non-inferior. This is a **calibration**, not a
  candidate.
- **H3 (labels):** `probe_labels20` loses ≤ 3 points. Most of the discriminating content is in the first words.
- **H4 (order):** `probe_shuffle` changes step SR by < 2 points and saves ~0 tokens. If it loses more, the policy
  uses position, which makes predictors that only get the order wrong unsafe.
- Agreement with the baseline's choice is expected to rank text1500 > labels20 > text_empty > drop30 > drop60.

## Commands
Plumbing check (free; not evidence):
```
./jb compare jevbench.techniques.prune_probe_variants:Drop30 ... --backend mock --tasks 3 --out results/mock-prune-probe
```
Stand-in run on local Laya. This is not Jev: it is labelled "laya" in the run folder name and never reported as a
Jev result.
```
./jb compare <all 6 variants> --backend laya --tasks 30 --split test_task --out results/laya-prune-probe
```
Jev run: the same command without `--backend laya`, with `--tasks 100` and `--out results/prune-probe`.

## Results — stand-in run 1 (Laya plays Jev; NOT a Jev result)
`results/laya-prune-probe` · 30 test_task tasks, 327 steps, seed 0 · Laya 0.3B on MPS (Apple-silicon GPU) at 127.0.0.1:8791.
Laya returns no token usage, so the harness's token deltas are blank and its verdicts read "no demonstrated cost
reduction". Tokens below are the harness's own per-step estimates (`jev_input_tokens_est`, characters/4 of the
bytes sent).

| variant | Jev tokens/step (est) | Δ tokens | agree w/ baseline | step SR (macro) | Δ step SR [95% CI] | report verdict |
|---|---|---|---|---|---|---|
| baseline | 5,755 | – | 100% | 17.1% | – | – |
| probe_text1500 | 4,884 | **−15.1%** | **99.7%** | 17.1% | +0.0 [+0.0, +0.0] | not supported (tokens unreported) |
| probe_text_empty | 4,512 | −21.6% | 55.4% | 20.4% | +3.3 [−0.7, +8.2] | not supported (tokens unreported) |
| probe_drop30 | 4,808 | −16.5% | 55.4% | 17.0% | −0.2 [−4.1, +4.7] | not supported (tokens unreported) |
| probe_drop60 | 3,855 | −33.0% | 32.1% | 13.9% | −3.2 [−8.6, +3.2] | inconclusive |
| probe_labels20 | 5,518 | −4.1% | 75.5% | 16.6% | −0.5 [−4.3, +4.3] | not supported (tokens unreported) |
| probe_shuffle | 5,747 | −0.1% | 59.0% | 16.6% | −0.5 [−3.8, +2.8] | not supported (tokens unreported) |
Each technique had 3–6 error steps (invalid Laya responses); the baseline had 5.

## Interpretation (stand-in)
- **Cutting text to 1500 characters is free for Laya:** −15% tokens, the same decision on 99.7% of steps. **It is not
  free for Jev.** On real Jev (`experiments/prune_llm.md`, 30 test_task tasks), the same cut changed Jev's choice on
  18.6% of the steps where only the text was cut, against 5.9% between two plain Jev runs. Step SR held within
  noise. Do not add it to a pruner without a Jev check.
- **Removing all text** saves more (−22%), but changes the decision on 45% of steps. Accuracy did not drop
  (+3.3 points, CI crosses 0), but the policy clearly reads the text, so this must be re-tested on Jev before use.
- **Blind dropping** changes decisions about in proportion to `drop` (agreement 55% at 30%, 32% at 60%).
  H2 holds for agreement. Accuracy barely moves, but only because Laya's baseline is low (17% step SR, about
  GPT-3.5 level): when the policy is usually wrong, losing its choice costs little. **On Jev the cost of blind
  dropping will be larger, which is why the method ranks elements instead.**
- **Label truncation** saves too little (−4%) to be worth the 25% change in decisions.
- **Order:** shuffling changes the choice on 41% of steps at about the same accuracy. Laya is position-sensitive,
  so a pruner should keep document order. The draft pruner does.
- **Against the hypotheses:** H1 partly (no loss, but −22% rather than ≥30%); H2 yes for agreement, no for step SR
  (a floor effect); H3 yes (−0.5); H4 yes for accuracy, but order changes choices.
- **Caveat:** 30 tasks and a weak stand-in policy. The Jev run (`--tasks 100`) is the real test.
