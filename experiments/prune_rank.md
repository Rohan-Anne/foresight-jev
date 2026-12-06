# prune_rank

Owner: Rohan. Group B (cheaper calls). Code: `jevbench/techniques/prune_rank.py`.

## Idea

Mind2Web gives Jev the top 50 elements of the official MindAct ranker (DeBERTa-v3-base cross-encoder). Send only the ranker's top `k`. Actions are 55 to 60% of a Jev request (rebuilt with Jev's own request builder on 500 train steps), and labels are short (median 16 characters), so the number of actions is what drives cost.

Offline, without Jev, on 7,288 Mind2Web train steps whose gold element is among the 50 candidates:

| k | gold element kept | candidate actions kept |
|---|---|---|
| 20 | 97.3% | 46% |
| 25 | 98.3% | 55% |
| 30 | 98.8% | 64% |

## Hypothesis (written before any Jev run)

`k = 25`. On Mind2Web test_task (100 tasks, original dataset):
- Jev input tokens drop by at least 15%, CI excluding 0.
- Step success is non-inferior: the CI of Δ step SR stays above −5 points.

Jev picks the right element about 40% of the time when it is present, so losing it on 1.7% of steps predicts under 1 point of loss. Fewer distractors could also help.

Limit: live sites have no ranker score, so the technique passes pages through unchanged there. A live version needs a ranker run per step (published: about 0.2 s for a MiniLM bi-encoder, about 0.9 s for DeBERTa).

Final command:

```bash
./jb compare prune_rank --tasks 100 --split test_task --noise-floor --out results/prune-rank-test_task-100
```

## Development log

- v1, train 30 tasks (`results/prune-rank-train-30`): Jev tokens/step 9,867 → 7,222 (−27.3%, CI −30.4% to −24.5%), Δ step SR −1.1 pts (CI −3.6 to +1.0). SUPPORTED. Agreement with baseline 73.8%: Jev changes its choice often with fewer candidates, about as often for the better as for the worse. Frozen for test.

## Test result, v1 (`results/prune-rank-test_task-100`, Mind2Web test_task, 100 tasks, original dataset, k = 25)

| Technique | Agree w/ baseline | Jev input tokens/step | Element Acc | Op F1 | Step SR |
|---|---|---|---|---|---|
| baseline | 100.0% | 9,794.7 | 42.1% | 78.0% | 35.6% |
| prune_rank | 71.4% | 7,079.4 | 41.5% | 77.9% | 34.8% |
| jev_repeat | 90.2% | 9,794.7 | 41.6% | 78.5% | 35.2% |

| Technique | Δ step SR [95% CI] | Δ Jev tokens [95% CI] | Verdict |
|---|---|---|---|
| prune_rank | −0.7% [−3.3%, +1.9%] | −27.8% [−30.0%, −25.6%] | SUPPORTED: cheaper and non-inferior |
| jev_repeat | −0.3% [−2.1%, +1.5%] | +0.0% | NOT SUPPORTED: no demonstrated cost reduction |

The hypothesis held: tokens −27.8% (target ≥15%), and the step SR CI stays above −5 points. Jev's choice differs from baseline on 29% of steps (noise floor 10%), but the changed choices are right about as often as wrong, so accuracy is unchanged. Not yet run: test_website, test_domain, the combination with `prune_rules`, and a live version (needs a ranker per step).

## Generalization splits, v1 (`results/prune-rank-web-domain-100`, 100 tasks each, no noise-floor arm)

| Split | Jev tokens/step baseline → prune_rank | Δ Jev tokens [95% CI] | Step SR baseline → prune_rank | Δ step SR [95% CI] | Agree w/ baseline | Verdict |
|---|---|---|---|---|---|---|
| test_website | 8,811 → 6,215 | −30.3% [−32.2%, −28.2%] | 34.5% → 34.2% | +0.7% [−1.5%, +2.8%] | 72.6% | SUPPORTED: cheaper and non-inferior |
| test_domain | 7,728 → 5,350 | −30.9% [−31.9%, −29.8%] | 35.6% → 35.8% | +0.7% [−1.4%, +3.0%] | 76.8% | SUPPORTED: cheaper and non-inferior |

SUPPORTED on all three test splits. The saving holds on websites and domains never seen (the ranker was trained on Mind2Web train, like `prune_rules`' evaluation setting).
