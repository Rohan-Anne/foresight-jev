# Methodology

How jevbench measures things, and why. If you think a rule should change, propose it to the team. Changing measurement code changes the benchmark version, and baselines must then be re-run.

## 1. What is measured

**Accuracy (two levels, as agreed):**

| Metric | Benchmark | Definition |
|---|---|---|
| **Task success** | Online-Mind2Web | The official WebJudge rules the trajectory successful. The agent's own DONE is never evidence. |
| pass^k | Online-Mind2Web | Probability that *all* k trials of a task succeed (τ-bench estimator). Measures reliability. |
| **Step success rate** | Mind2Web | The element is correct *and* the operation and value match (Op F1 = 1), compared with the human's action. |
| Element accuracy, Op F1, task success rate | Mind2Web | Standard MindAct metrics. |
| Agreement with baseline | Mind2Web | Same element and operation as plain Jev on the same step. This is Arya's "before vs after" metric. |

**Cost (both, as agreed):**

| Metric | Definition |
|---|---|
| **Jev requests** | Every HTTP attempt to `/v1/systemone`, including retries, errors and discarded answers. |
| **Jev input tokens** | `usage.input_tokens` from Jev when present (authoritative). A chars/4 estimate on the exact request bytes is always recorded too. |
| Technique overhead | Text-helper, auxiliary-model and local-model calls and tokens that the technique adds. "Δ all input tokens" includes them. |
| Cost per success | Total cost ÷ successes. Failures are charged. |
| Evaluation cost | Judge calls and tokens. Reported separately and **not** charged to techniques. |

## 2. Industry practices implemented

| Practice | Origin | Here |
|---|---|---|
| Live-web evaluation on popular sites | Online-Mind2Web, WebVoyager | Online-Mind2Web subset `v1-100` |
| A validated LLM judge instead of the agent's claim | Online-Mind2Web (WebJudge, ~85–87% human agreement reported) | Official WebJudge code, pinned; **our own** human validation on Jev's trajectories (`./jb label`) |
| Standard submission format | Online-Mind2Web v2 schema | Every live episode is saved in it and validated |
| Step-level offline evaluation with generalization splits | Mind2Web (cross-task / website / domain) | MindAct protocol, the official ranker's top 50, the standard metrics |
| Repeated trials, reliability | τ-bench pass^k | 3 trials by default |
| Uncertainty clustered by task | Standard | Bootstrap over tasks, never over episodes or steps |
| Paired, pre-registered comparison | A/B testing; non-inferiority trials | Same tasks, same time, shuffled order; fixed verdict rule; experiment cards written before test runs |
| Cost reported next to accuracy | *AI Agents That Matter*; HAL | Cost-vs-success charts, cost per success, all model overhead charged |
| Full traces and evidence | HAL / Inspect | Every request, decision, screenshot, answer and judge rationale is kept |
| Reproducibility manifest | Standard | Runner commit, harness hash, dataset hash, subset ID, judge model and commit, technique source and resource hashes, observed Jev model IDs |
| No silent failure handling | — | Crashes, timeouts, judge errors → UNVERIFIED (counted as failures, listed separately); never re-run to get a better outcome |
| Leakage control | — | Techniques see only the goal and pages. Online-Mind2Web is never used for development. Predictors learn only from the Mind2Web train split. |

## 3. Decision rule (fixed before running)

With margin m (default 5 points), applied to Online-Mind2Web task success, or to Mind2Web per-task step SR:

- **SUPPORTED:** the lower 95% CI bound of Δ success ≥ −m **and** the upper CI bound of relative Δ Jev requests *or* relative Δ Jev input tokens < 0
- **REJECTED:** the upper CI bound of Δ success < −m
- **NOT SUPPORTED:** non-inferior, but the cost reduction is not demonstrated
- **INCONCLUSIVE:** otherwise
- **PRELIMINARY** is prefixed when fewer than 20 tasks are shared

A claim needs **both** benchmarks to agree in direction:
- Online-Mind2Web shows the task-level outcome.
- Mind2Web shows the step-level decision quality at scale.

A Group B technique must also report "Δ all input tokens", which includes its own model's tokens.

## 4. Threats to validity, and mitigations

| Threat | Mitigation |
|---|---|
| Live sites change, go down or block bots | Same-day paired runs in shuffled order; `./jb probe` before campaigns; dataset hash and subset frozen; failures kept (never re-run) |
| Judge error and nondeterminism (temperature 1 is forced by the model) | Human validation on each campaign; FPR/FNR reported; the same judge for all techniques; Mind2Web (no judge) as a second, judge-free signal |
| Jev nondeterminism and server drift (`jev-latest`) | 3 trials; Jev model IDs recorded and warned on; only same-campaign comparisons |
| Safety guard blocks a needed control | Hidden controls logged per step; identical for all techniques; listed in failure analysis |
| Answer step quality depends on the text helper | Same model and prompt for all techniques; techniques that change it must report it |
| Overfitting to the test set | Develop on Mind2Web train/dev; Online-Mind2Web is used for frozen test runs only; hypotheses written first |
| Small samples | Task-clustered CIs; PRELIMINARY label; full splits for claims |
| Mind2Web conversion artefacts | An oracle check reaches 99.2% on expressible steps; the ceiling is printed in every report |

## 5. What NOT to claim

- **Leaderboard numbers.** Our subset, step budget, safety guard and answer step differ from other submissions. Submit through the maintainers' process if you want leaderboard comparability.
- **Dollar savings**, unless Jev reports usage and prices are set. Token estimates are not billing.
- **Results on the built-in `core` suite or the mock backend.** Those are plumbing tests only.
