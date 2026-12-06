# unstick

Owner: Rohan. Group B. Code: `jevbench/techniques/unstick.py`.

## Idea

On live sites plain Jev spends most decisions re-choosing actions that never execute. The executor refuses a click whose target is covered (for example by a cookie banner's full-page overlay) and retries silently, and Jev picks the same element again. `unstick` hides an element from Jev's request after its chosen action did not execute, or after the same action repeated twice in a row, until the URL changes.

## Result (`results/live-unstick-30`, Online-Mind2Web, same 30 tasks, 1 trial, paired, NOT judged)

| | baseline | unstick |
|---|---|---|
| Ended with DONE | 4 | 1 |
| BLOCKED | 14 | 21 |
| Decision or action budget exhausted | 8 | 3 |
| Errors or timeouts | 4 | 5 |
| Decisions that executed nothing | 63% (382/611) | 41% (199/480) |
| Jev calls per task, mean / median | 20.4 / 10 | 16.0 / 7.5 |

Loops break, but they mostly turn into BLOCKED, and three tasks plain Jev finished ended blocked or timed out. Jev does not find the alternative route (it never chooses the banner's "Reject All" / "Allow All", although both are in its action list and clickable). Not pursued. WebJudge could not run (OpenAI organization without credit), so task success is unmeasured.
