# workflow_programs

Owner: Rohan. Group A (fewer calls). Code: `jevbench/techniques/workflow_programs.py`.

## Idea

ActionEngine (arXiv 2602.20502) plans once per task and executes a program deterministically, falling back to the LLM when the program breaks. Here the programs are learned, not hand-written. Each successful train trajectory of plain Jev becomes a goal skeleton plus a program. Task values the trajectory used that also appear in the goal (typed text, select options, link text) become slots. At run time the goal is matched against the skeletons, slots are bound, and program steps run as action plans with no Jev call. Fill values come from the slots instead of the text helper. A step that cannot be re-found on the page, or that differed between demos, goes to Jev. A finished program ends the episode without asking Jev for DONE. Two consecutive Jev fallbacks that don't match the program abandon it.

Two flaws seen in agupt0318/jev-wikipedia-benchmark are handled explicitly. The program ends itself (no separate "done" choice to loop on), and an instance-specific step ("choose among results") defers to Jev instead of failing the plan.

Programs: `./jb programs build results/core-baseline-train` (baseline, core train, 2 trials, 45 successful episodes, 19 skeletons).

## Hypothesis (written before any test run)

On the core test split (76 tasks, of which 16 use templates absent from train and get plain Jev):
- Jev calls per episode drop by at least 30% vs baseline, CI excluding 0.
- Success is non-inferior: the CI of Δ success stays above −5 points.

Core is the harness's own local suite, so this is a tracer bullet, not external evidence. Online-Mind2Web has no train tasks per site, so there the technique reduces to plain Jev. A 20-task pilot only checks that it does no harm.

Final command:

```bash
./jb run --suite core --split test --techniques baseline workflow_programs --trials 3 --out results/core-test-workflow_programs-v1
```

## Development log (train programs, dev split)

- v1 (`results/core-dev-workflow_programs-v1`, 28 tasks × 2 trials): Jev calls/ep 5.1 → 2.0 (−61%, CI −80% to −41%), Jev input tokens −36%, success 85.7% vs 85.7%, median episode 1.7 s → 0.4 s. SUPPORTED. 10 of 28 tasks needed no Jev call. Misses: goals with words the single train demo never used (cabin, passenger count, sender name) match no skeleton. Tracker close/assign programs were abandoned after Jev's 2-action search detour, one step before the program step became visible.
- v2: `max_misses` 2 → 3 so the program survives a search-then-choose detour. `results/core-dev-workflow_programs-v2`: Jev calls/ep 5.1 → 1.7 (−66%, CI −83% to −49%), Jev input tokens −43%, success 85.7% vs 85.7%. SUPPORTED. Tracker close/assign now take 0 to 2 Jev calls instead of 3 to 6. Frozen for the test run.

## Test result, v2 (`results/core-test-workflow_programs-v1`, commit 727843f, 76 tasks × 3 trials)

| Technique | Success [95% CI] | pass^k | Jev calls / ep | Jev input tokens / ep | Text-helper calls / ep | Jev-free decisions | Median s |
|---|---|---|---|---|---|---|---|
| baseline | 80.7% [71.5%, 88.6%] | 77.6% | 5.5 | 15,070 | 1.7 | 0.0% | 2.2 |
| workflow_programs | 78.9% [69.3%, 87.3%] | 76.3% | 2.9 | 5,414 | 0.8 | 46.4% | 0.7 |

| Δ success [95% CI] | Δ Jev calls [95% CI] | Δ Jev input tokens [95% CI] | Δ all input tokens | p (success) | Verdict |
|---|---|---|---|---|---|
| −1.8% [−6.6%, +3.9%] | −47.1% [−59.2%, −35.1%] | −23.3% [−35.6%, −12.5%] | −44.5% | 0.632 | INCONCLUSIVE: success could be worse than the margin (add tasks/trials) |

The cost hypothesis held: the whole CI of Δ Jev calls is past −30%. Non-inferiority was not shown.

Where it lost: `wiki.capital` (unseen template), 0/12 vs baseline 8/12. Its goal "Open the OpenAtlas article about the capital city of Veloria." matched the skeleton `Open the OpenAtlas article about {0}.` with {0} = "the capital city of Veloria". The program typed that phrase into search, found nothing, and Jev returned BLOCKED. Slots accept any text, so an unseen task can pass as a learned one. Where it won: `wiki.section.05`/`.06`, 6/6 vs 1/6, because the program typed the article title from the goal where the text helper typed something else.

## v3 (after the v2 test result, so post hoc)

Each slot keeps the shapes of the values it was learned from (first character uppercase, lowercase or digit), and a binding with another shape does not match. Offline check on goals only, with no Jev calls: train 24/28 and dev 20/28 goals match a program, the same as v2, so dev behaviour is unchanged. On test, the only goals whose match changes are the 4 `wiki.capital` goals, which now get plain Jev. No other unseen-template goal matches a program in either version.

### Test result, v3 post hoc (`results/core-test-workflow_programs-v3-posthoc`, commit e3405f6, 76 tasks × 3 trials, baseline rerun)

| Technique | Success [95% CI] | pass^k | Jev calls / ep | Jev input tokens / ep | Text-helper calls / ep | Jev-free decisions | Median s |
|---|---|---|---|---|---|---|---|
| baseline | 80.7% [71.5%, 88.6%] | 77.6% | 5.5 | 15,033 | 1.7 | 0.0% | 2.3 |
| workflow_programs | 80.7% [71.5%, 88.2%] | 76.3% | 3.0 | 5,450 | 0.9 | 44.0% | 0.8 |

| Δ success [95% CI] | Δ Jev calls [95% CI] | Δ Jev input tokens [95% CI] | Δ all input tokens | p (success) | Verdict |
|---|---|---|---|---|---|
| −0.0% [−4.4%, +4.4%] | −44.4% [−56.4%, −32.5%] | −20.6% [−32.9%, −9.7%] | −42.4% | 1.000 | SUPPORTED: cheaper and non-inferior |

This verdict comes from a fix made after seeing test results, so it is weaker evidence than a pre-registered run. `wiki.capital` now runs plain Jev (3/12 vs baseline 5/12 this run). The largest remaining gap, `tracker.comment.03` (0/3 vs 3/3), is not the technique: no program matched, so both arms were plain Jev. The text helper typed the comment into the issue search in both arms, and each arm then repeated one branch in all three trials ("Next page" and success vs "Filter" and BLOCKED). In the v2 run the same task was 1/3 vs 1/3.

Interpretation: on goals that match a learned program, the program replaces about 5 Jev calls with 0 to 2, and typing values from the goal instead of the text helper helped (`wiki.section.05`/`.06`: 6/6 vs 2/6). Token savings (−21%) are smaller than call savings (−44%) because the calls that remain are on the larger pages programs cannot cover. Coverage is the limit: one third of test goals match no program, mostly because a train demo used a goal value only once (cabin class, "1 passenger", the email sender).
