# Writing a technique

A **technique** is a Python class that sits between the Jev agent and the Jev API. On every step it sees what Jev is about to be asked and may change the question, skip it, or replace the agent loop. The harness measures whether it makes Jev cheaper without making it less accurate.

```bash
./jb new my_idea --group B                        # scaffold jevbench/techniques/my_idea.py + experiments/my_idea.md
./jb compare my_idea --backend mock --tasks 3     # free plumbing check
./jb compare my_idea --split train                # real Jev, 30 Mind2Web train tasks
./jb compare my_idea --tasks 100 --noise-floor    # final numbers on test_task
```

This guide has four parts:
1. [Choose what to build](#1-choose-what-to-build): the four kinds of technique, and where Jev's cost actually goes.
2. [Tutorial](#2-tutorial-build-a-technique-end-to-end): build, test and measure a small technique, step by step.
3. [Reference](#3-reference): every hook, field and service.
4. [Pitfalls](#4-pitfalls-and-debugging) and [rules](#5-rules).

---

## 1. Choose what to build

### The four kinds

| Group | Saves by | What `decide` does | Example | Scaffold |
|---|---|---|---|---|
| **A: fewer calls** | skipping Jev calls | returns an action itself when confident, otherwise calls Jev | `techniques/memory_replay.py` | `--group A` |
| **B: cheaper calls** | sending Jev less | shrinks the page (actions, text, history), then calls Jev once | `techniques/prune_rules.py`, `techniques/prune_actions.py`, `techniques/prune_llm.py` | `--group B` |
| **Planner** | better or fewer decisions overall | rewrites the goal Jev sees into sub-goals | `techniques/subgoal_planner.py` | `--group planner` |
| **Loop** | changing the loop itself | owns the whole episode: retries, stopping, verification | `techniques/loop_baseline.py` | `--group loop` |

Groups A and B change one decision at a time, so `./jb compare` measures them cheaply on Mind2Web. Planner and loop techniques change what happens across steps, so their real effect only shows on a live suite (`./jb run`). See [Which runner supports what](#which-runner-supports-what).

### Where Jev's cost goes

Numbers from `results/baseline-test_task-100` (Jev `jev-1.14.0`, Mind2Web test_task, 100 tasks, top-50 candidates):

- **One Jev call per step**, billed at about **10,600 input tokens**.
- **Each listed action costs about 106 billed tokens.** The action list is most of the request. The page text is capped at 6,000 characters.
- **Dropdowns inflate the list.** Each `<select>` option is its own action, so one country picker can add 200 actions.
- **Jev is not deterministic.** Plain Jev run twice agrees with itself on about **92% of steps**, and step success moves by about a point. No technique can be expected to agree with baseline more often than that.
- **Step success is 38%** (official metric), compared with 36% for GPT-4 and 50% for fine-tuned MindAct in the paper.

So a Group B technique saves money mostly by removing actions, and a Group A technique saves a whole 10k-token call each time it skips Jev. Either way, the accuracy cost shows up as lower agreement with baseline and lower step success.

### Write the hypothesis first

`./jb new` creates `experiments/<name>.md`. Before you run on a test split, write down the cost reduction you expect, the accuracy you'll accept, and the exact final command. The order matters because it stops us tuning on test results. See [experiments/README.md](../experiments/README.md).

---

## 2. Tutorial: build a technique end to end

This walkthrough builds `trim_dropdowns`, a Group B technique that removes dropdown options unrelated to the goal. It is small enough to read in a minute and exercises every step you'll use for a real idea. On 200 train steps it keeps the human's action 97.8% of the time and cuts about 15% of Jev's input tokens.

### Step 0: Set up once

```bash
bash scripts/setup.sh                              # Python env, pinned Jev agent, creates .env
brew install ollama && ollama pull gemma3:4b       # local helper model
# put TYPESAFE_API_KEY in .env
./jb doctor                                        # checks key, helper model, data
```

You only need the Jev key for real runs. Everything up to Step 5 is free.

### Step 1: Scaffold

```bash
./jb new trim_dropdowns --group B
```

This creates two files:
- `jevbench/techniques/trim_dropdowns.py`: a class whose `decide` just calls Jev, so it behaves exactly like plain Jev.
- `experiments/trim_dropdowns.md`: the experiment card.

The technique's name on the command line is the file name. A module must define exactly one `Technique` subclass.

### Step 2: Look at what you will receive

Before writing logic, look at real inputs. Export some Mind2Web training steps in exactly the format your technique receives:

```bash
./jb mind2web download --split train               # one-time download
./jb mind2web export --split train --out resources/mind2web/train.jsonl
head -1 resources/mind2web/train.jsonl | jq '{goal, history, n_actions: (.page.actions | length), first: .page.actions[:3], gold}'
```

Each line has `page`, `goal`, `history` and `gold` (the human's action). A dropdown appears as one `select` action per option, all with the same `node`:

```json
{"id": "e14", "kind": "select", "node": 2231, "label": "Country → France", "value": "France", "current_value": "United States", "role": "combobox"}
```

### Step 3: Write `decide`

```python
import re

from ..technique import Technique


def words(text):
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


class TrimDropdowns(Technique):
    name = "trim_dropdowns"
    version = "1"
    group = "B"

    def decide(self, request, call_jev):
        goal = words(request.task_goal or request.goal)
        max_options = int(self.ctx.config.get("max_options", 3))
        by_node = {}
        for action in request.page["actions"]:
            if action["kind"] == "select":
                by_node.setdefault(action["node"], []).append(action)
        dropped = set()
        for options in by_node.values():
            if len(options) <= max_options:
                continue
            matching = [a for a in options if words(a["value"]) & goal]
            keep = matching or options[:max_options]
            dropped |= {a["id"] for a in options if a not in keep}
        smaller = request.replace()
        smaller.page["actions"] = [a for a in request.page["actions"] if a["id"] not in dropped]
        self.ctx.log("trimmed", before=len(request.page["actions"]), after=len(smaller.page["actions"]))
        return call_jev(smaller)
```

What each part does:
- `request.replace()` returns a deep copy. Edit the copy and pass it to `call_jev`. The real page is never affected.
- `self.ctx.config` holds settings passed with `--config trim_dropdowns='{"max_options": 5}'`, so you can try variants without editing code.
- `self.ctx.log(...)` writes an event to the run's `events.jsonl`. Log enough to explain a bad step later.
- `call_jev(smaller)` checks that you only removed or relabelled actions, then asks Jev. Its decision refers to action IDs on the real page, so you return it unchanged.

### Step 4: Unit-test it

Test the logic on a hand-written page with a fake `call_jev`. The pattern from `tests/test_prune_llm.py`:

```python
from jevbench import metering
from jevbench.technique import Context, DecisionRequest
from jevbench.techniques.trim_dropdowns import TrimDropdowns

PAGE = {"url": "https://x", "title": "x", "text": "", "actions": [
    {"id": "e1", "kind": "click", "node": 1, "label": "Search", "value": ""},
    *[{"id": f"e{i}", "kind": "select", "node": 2, "label": f"Country → {c}", "value": c}
      for i, c in enumerate(["Canada", "France", "Germany", "Japan", "Spain"], start=2)]]}


def test_keeps_only_goal_options(tmp_path):
    ctx = Context(config={}, recorder=metering.Recorder(tmp_path / "e.jsonl"), llm_impl=None,
                  resources=tmp_path, seed=0)
    sent = {}
    request = DecisionRequest(page=PAGE, goal="ship to France", history=[], step=0)
    TrimDropdowns(ctx).decide(request, lambda req: sent.setdefault("ids", [a["id"] for a in req.page["actions"]]))
    assert sent["ids"] == ["e1", "e3"]
```

If your technique calls a helper model, pass a fake `llm_impl` that returns `{"choices": [{"message": {"content": "..."}}]}`, as `tests/test_prune_llm.py` does.

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q
.venv/bin/ruff check jevbench tests
```

### Step 5: Check the plumbing for free

```bash
./jb compare trim_dropdowns --backend mock --tasks 3
```

`--backend mock` replaces Jev and the helper model with a local fake that picks actions by word overlap. The numbers mean nothing. You are checking that every step has `status: ok`, that your events appear, and that the report renders.

**Group B only: check the pruner without Jev.** `prune-eval` runs your `decide` on exported train steps, captures the request it would send to Jev, and measures it. No Jev calls are made.

```bash
./jb prune-eval --technique trim_dropdowns --steps 500 --out results/prune-eval/trim_dropdowns
```

```
| Gold action kept | Actions kept | Est. Jev tokens/step before → after | Jev tokens saved | Pruner tokens/step | Pruner failures |
| 97.8%            | 78.6%        | 9,168 → 7,744                       | 15.5%            | 0                  | 0.0%            |
```

- **Gold action kept** is the share of steps where the human's action survived pruning. If it's gone, Jev cannot choose it, so this is a ceiling on your accuracy. Aim for 97% or more.
- **Jev tokens saved** is estimated from the exact request body. `./jb compare` measures the billed number.
- **Pruner failures** counts steps where your technique logged an event named `pruner_failed`. Log that name whenever your pruner gives up.

Iterate here while it's free. Try configs with `--config '{"max_options": 5}'`. To test on more candidates per step (closer to a live page), export with `--k 250` and pass `--data`.

**Group A: check the predictor without Jev.** There is no built-in command yet. Read `resources/mind2web/train.jsonl`, run your predictor on each step, and count how often a confident prediction matches `gold` (same `backend_node_id` and operation). That is your accuracy on the steps you would skip Jev for.

### Step 6: Run it against real Jev on train

```bash
./jb compare trim_dropdowns --split train --tasks 30 --out results/dev-trim_dropdowns-v1
```

This runs plain Jev and your technique on the same 30 tasks (about 220 steps, about 450 Jev calls) and writes `report.md`. Develop on `train` so the test splits stay unseen. Add `--max-jev-requests N` as a hard spending cap.

### Step 7: Read the result

The report's **Cost and consistency** and **Paired vs baseline** tables answer the question:

| Look at | Good sign |
|---|---|
| Δ Jev tokens (Group B) or Δ Jev calls (Group A) | negative, with a CI that excludes 0 |
| Δ step SR | close to 0; the verdict fails if the CI goes below −5 points |
| Agree w/ baseline | near the ~92% noise floor; far below means Jev is choosing differently |
| Aux tokens/step | small next to the Jev tokens you saved, since helper tokens count against you |

**Verdicts.** All four use the 95% confidence interval (CI) of the paired difference from baseline.
- SUPPORTED: calls or tokens dropped (the whole CI is below 0), and the CI of Δ step SR stays above −5 points.
- REJECTED: the whole CI of Δ step SR is below −5 points.
- NOT SUPPORTED: accuracy held, but no saving was demonstrated.
- INCONCLUSIVE: step SR might be more than 5 points worse. Run more tasks. Below 20 tasks every verdict is marked PRELIMINARY.

**When a number looks wrong, open the steps.** Each run folder has:
- `steps.jsonl`: one row per technique per step, with `choice`, `step_success`, `jev_input_tokens_reported`, `aux_requests`, `status` and `error`.
- `events.jsonl`: every model request and your `ctx.log` events.
- `manifest.json`: the exact tasks, configs and code hash.

```bash
# steps where baseline was right and your technique was wrong
jq -s 'group_by(.task_id + (.step|tostring)) | map(select(length > 1))
       | map({b: (.[] | select(.technique=="baseline")), t: (.[] | select(.technique=="trim_dropdowns"))})
       | map(select(.b.step_success and (.t.step_success | not))) | map({task_id: .b.task_id, step: .b.step})' \
   results/dev-trim_dropdowns-v1/steps.jsonl

# steps where your technique raised an error
jq 'select(.status == "error") | {task_id, step, error}' results/dev-trim_dropdowns-v1/steps.jsonl

# your own events
jq 'select(.event == "technique")' results/dev-trim_dropdowns-v1/events.jsonl | head
```

`./jb report <folder>` rebuilds the report without any model calls.

### Step 8: Iterate

Change the code or the config and run again into a new `--out`. Bump `version` every time behaviour changes. The report shows it, and the manifest records a hash of your code, so old and new results can't be mixed up.

### Step 9: Freeze and run the final comparison

1. Fill in the hypothesis in `experiments/trim_dropdowns.md`: expected token saving, accepted accuracy loss, the exact command.
2. Commit the technique and set its final `version`.
3. Run on test once:
   ```bash
   ./jb compare trim_dropdowns --tasks 100 --noise-floor --out results/trim_dropdowns-test_task-v1
   ```
   `--noise-floor` also runs plain Jev a second time, so the report shows how much two identical systems differ by chance. Budget about 2,250 Jev calls.
4. Paste the report into the card with the verdict exactly as printed. If you change the technique after seeing these numbers, that's a new version with its own card section.

For stronger claims, add `--split test_task test_website test_domain`. The last two test generalisation to unseen websites and domains.

### Step 10 (optional): Live websites

`./jb compare` replays recorded pages, so it can't show effects across steps: whether a skipped call led somewhere wrong, or whether the agent finished the task. For that, run on Online-Mind2Web:

```bash
./jb run --suite online_mind2web --techniques baseline trim_dropdowns --split test --trials 3 --out results/live-trim_dropdowns-v1
```

This needs `HF_TOKEN` and OpenAI billing for the judge. See [BENCHMARKS.md](BENCHMARKS.md).

---

## 3. Reference

### Where your code sits

```
real page ──▶ DecisionRequest (copy) ──▶ your decide(request, call_jev) ──▶ decision ──▶ harness validates ──▶ executor
                                               │
                                               └─ call_jev(request')  (metered; request' may be pruned/rewritten)
```

The executor always acts on the **real** page, and decisions are validated against it. You can't click something that isn't there, and you can't change what an action targets.

### Hooks

Subclass `jevbench.technique.Technique`. Every hook's default behaves exactly like plain Jev, so override only what you change.

```python
class MyIdea(Technique):
    name = "my_idea"; version = "1"; group = "A"

    def on_episode_start(self, info):          # info.goal, info.start_url, info.first_page
    def decide(self, request, call_jev):       # MUST return a decision
    def fill_text(self, context, call_text):   # value for a text field; default = text helper
    def final_answer(self, context, call_answer):  # answer at the end of live tasks; default = text helper
    def continue_plan(self, step, action, request):  # veto a queued plan step (needs "action_plans")
    def on_step_result(self, step):            # executed action: page_changed, url, ...
    def on_episode_end(self, outcome):         # agent status only (never the checker's verdict)
```

**Lifetime.** The harness creates a new instance for every task (Mind2Web) or episode (live runs). State on `self` lasts for one task. To keep memory across tasks, use the `episode_store` capability.

**`fill_text`.** When Jev chooses a text field, the text helper writes the value. Override `fill_text` to supply it yourself. Return `(value, info)`, for example `return "Paris", {"model": "my_idea", "latency_ms": 0, "usage": {}}`. `context` holds the goal, the field and the page.

### `DecisionRequest`

| Field | Contents |
|---|---|
| `page["actions"]` | list of actions; see below |
| `page["text"]` | visible page text (Mind2Web: up to 6,000 characters) |
| `page["url"]`, `page["title"]` | on Mind2Web, both are the site name, for example `https://airbnb` |
| `goal` | what Jev will be asked; a planner may replace it |
| `task_goal` | the user's original goal; never changes |
| `history` | steps executed so far: `{"action", "kind", "text", "page_changed", ...}`; `action` is a readable label such as `"Search"` or `"Country → France"` |
| `step` | decision index, starting at 0 |
| `screenshot` | base64 JPEG, only with the `screenshot` capability |

Methods: `request.action(id)` finds an action by ID. `request.replace(**changes)` returns an editable deep copy, for example `request.replace(goal="Open the search page")`.

Each action is a dict:

| Key | Meaning |
|---|---|
| `id` | `e1`, `e2`, ... on this page; also `scroll_down` and similar controls on live pages |
| `kind` | `click`, `fill`, `select`, `scroll`, `wait` |
| `label` | readable text; select options look like `"Country → France"` |
| `role` | ARIA role or tag, for example `button`, `link`, `textbox`, `combobox` |
| `node` | the page element; all actions on one element share it |
| `value` | current text for `fill`, option text for `select` |
| `current_value` | the dropdown's selected option (`select` only) |
| `backend_node_id` | Mind2Web element ID, used for scoring |

On Mind2Web, a text field appears twice: as a `fill` action and as a `click` action labelled `"Open <label>"`.

### Decisions

Return one of these from `decide`:

| Call | Effect |
|---|---|
| `call_jev(request)` | Jev's decision; return it as is |
| `act(action, source="my_idea", confidence=0.9)` | execute an observed action without calling Jev (Group A) |
| `done(source=...)` / `blocked(source=...)` | end the episode as finished or stuck |
| `plan([a1, a2, ...], source=...)` | execute `a1` now and queue the rest (needs `action_plans`) |

Import them with `from ..technique import act, done, blocked, plan`.

Jev's decision dict includes `choice`, `confidence` (0 to 1), `probabilities` over actions, `operation_probabilities` and `target_probabilities`. Group A techniques often use `confidence` to decide when to trust themselves.

### Services on `self.ctx`

| Service | Use |
|---|---|
| `ctx.config` | dict from `--config my_idea='{"k": 3}'` or `--config my_idea=path.json` |
| `ctx.llm(messages, model=None, tag="aux:pruner", json_mode=True, max_tokens=512, temperature=0)` | metered OpenAI-compatible call to the helper model; returns the raw response dict, so read `["choices"][0]["message"]["content"]` |
| `with ctx.local("my_model", input_tokens=n):` | wrap in-process model inference so its time and calls are reported |
| `ctx.resources` | the `resources/` folder; load frozen artifacts (memories, weights) from here |
| `ctx.log(event, **data)` | your own events, kept in `events.jsonl` |
| `ctx.rng` | a seeded `random.Random`; use it instead of `random` so runs repeat |

The helper model is `JEVBENCH_AUX_*` in `.env`, or the local Gemma text helper by default. Its tokens are reported as "Aux tokens/step" and count against your saving.

### Recipes by group

**Group A: fewer calls** (retrieval, action chunks, learned next-action prediction). See `techniques/memory_replay.py`.
```python
def decide(self, request, call_jev):
    guess = self.predict(request)                      # your model
    if guess and guess.confidence >= self.ctx.config.get("tau", 0.9):
        return act(request.action(guess.action_id), source="predictor", confidence=guess.confidence)
    return call_jev(request)
```
- Every skipped call saves a whole Jev call, but a wrong guess costs a step. Tune the threshold on train so you skip only when you're usually right.
- For action chunks, return `plan([...])` and declare `requires = frozenset({"action_plans"})`. See `techniques/fill_and_submit.py`.
- Training data: `./jb mind2web export --split train` writes about 7k human steps in Jev's format, including the gold action. Recorded Jev decisions from your own **train** runs (`results/<run>/steps.jsonl`) let you imitate Jev rather than humans.
- Never train on Mind2Web test splits or on Online-Mind2Web episodes.

**Group B: cheaper calls** (context compression, action-space pruning). See `techniques/prune_rules.py` (model-free rules, tested on Jev: −19% billed tokens at the same step SR, see `experiments/prune_llm.md`), `techniques/prune_actions.py` (word matching) and `techniques/prune_llm.py` (a small LLM).
```python
def decide(self, request, call_jev):
    smaller = request.replace()
    smaller.page["actions"] = [a for a in smaller.page["actions"] if self.keep(a, request.task_goal)]
    smaller.page["text"] = self.compress(smaller.page["text"])   # via ctx.llm(...) or ctx.local(...)
    return call_jev(smaller)
```
- You may drop or relabel actions and rewrite text and history. You may **not** invent actions or change an action's `kind`, `node` or select `value`.
- Call `call_jev` exactly once per step. `prune-eval` measures the request you pass to it.
- Prune by element, not by action. Keep or drop every action on a `node` together, or the text field's `fill` and `click` will disagree.
- Keep `scroll` and `wait` controls unless you mean to remove them.
- If the pruner fails, fall back to the full request and log `pruner_failed` (see `prune_llm.py`).
- Your cost is Δ Jev tokens **plus** your pruner's own tokens.

**Planner** (a foundation model on top, Jev below). See `techniques/subgoal_planner.py`. Plan in `on_episode_start` with `ctx.llm`, set `request.replace(goal=sub_goal)` per step, and intercept Jev's DONE to advance the plan. The planner's tokens count as aux cost, so a planner wins only if total cost drops.

### Optional capabilities

The basic contract (`decide` and the hooks above) runs everywhere. Bigger changes to the loop are opt-in: declare them in `requires`. A runner that can't provide a capability **refuses to start** the technique with a clear error, so nothing is silently ignored.

```python
class MyIdea(Technique):
    requires = frozenset({"action_plans", "jev_options"})
```

| Capability | What you get | Typical use |
|---|---|---|
| `jev_options` | `call_jev(req, model="...")` asks another Jev model tier (metered, recorded as `model_option` / `model_requested`). `JEVBENCH_JEV_MODELS=a,b` in `.env` restricts the names. | cascades, cheaper tier for easy steps |
| `action_plans` | `plan([a1, a2, ...], source=...)` executes `a1` now and queues the rest, or you can attach `"plan": [...]` to a Jev decision. Before each queued step, the harness re-finds it on the current page by kind + label + role (+ value for selects). It runs only on a unique match, otherwise the rest of the plan is dropped and `decide` is called. Override `continue_plan(step, action, request)` to veto steps. Max 10 queued. | action chunks, macro actions, fill-then-submit |
| `screenshot` | `request.screenshot` (base64 JPEG of the current page). | vision predictors (wrap local inference in `ctx.local`; send images via `ctx.llm`) |
| `episode_store` | `ctx.store`: a folder kept across the episodes of **one technique in one trial** of a campaign, filled in the campaign's seeded order. Warm-up episodes get their own folder. You never see evaluator verdicts, only the agent outcome. | test-time memory: "what worked on this site", caches |
| `closed_loop` | A promise that `on_step_result` / `on_episode_end` receive the technique's **own** executed results. Declare it if your method relies on them. | anything that reacts to what actually happened |
| `loop` | Own the whole loop: see below. | stopping rules, retries, verification, replanning |

### Which runner supports what

| Runner | Capabilities | Notes |
|---|---|---|
| `./jb run` (live campaigns: core sites, Online-Mind2Web, WebArena) | all | the only place multi-step effects (plans, stopping, error compounding) are measured |
| `./jb replay` (teacher-forced, on recorded episodes) | `jev_options`, `episode_store` | the store is shared across the replay's episodes |
| `./jb compare` / `./jb mind2web` (offline Mind2Web) | none yet | teacher-forced step-level scoring; capability support is pending a change to `jevbench/mind2web.py` |
| `./jb prune-eval` (offline, no Jev) | none | Group B only: gold kept and estimated tokens saved |

On Mind2Web every step starts from the human's recorded page and history, not from your previous choice ("teacher-forced"). That makes steps comparable, but it means one idea may need two runs. Use `compare` for cheap step-level accuracy and cost, if the idea has a step-level form. Use `run` on a live suite for the full effect.

### Owning the loop (`LoopTechnique`)

When your idea changes the *loop* rather than a single decision, subclass `LoopTechnique` and write `run_episode(env)`. Examples: stop early once confident, verify after acting, retry differently after a no-op, re-plan, re-use one decision for several steps. Create one with `./jb new my_loop --group loop`. Reference: `techniques/loop_baseline.py`, which is plain Jev written as a loop. Run it next to `baseline` once; their numbers should match within noise.

```python
class MyLoop(LoopTechnique):
    name = "my_loop"; version = "1"; group = "loop"
    requires = LoopTechnique.requires | {"jev_options"}     # add what you need

    def run_episode(self, env):
        while not env.done:
            request = env.observe()                  # current page (safety-filtered), goal, history, step
            decision = env.jev(request)              # metered; you may pass a pruned request.replace()
            result = env.execute(decision)           # {"executed", "stale", "status", "action", "page_changed", "url", ...}
            if result["executed"] and result.get("page_changed") is False:
                ...                                  # e.g. try something else next time
```

`env` offers:
- **Observing and asking Jev:** `observe()`, `jev(request=None, model=None)`.
- **Acting:** `execute(decision, text=None)`. Pass `text=` to type your own value into a fill field instead of calling the text helper. `finish("done" | "blocked")` ends the episode.
- **Helper model:** `llm(...)`, the same as `ctx.llm`.
- **State:** `done`, `status`, `steps_left`, `decisions_left`, `goal`, `start_url`.

What the harness still owns, so loop techniques stay comparable:
- Every decision is validated against the real page and executed by **Jev's own executor**.
- A stale page executes nothing and returns `stale: True`.
- The safety filter, metering and step/decision budgets apply. `execute` raises `BudgetExhausted`, which ends the episode with that stop reason.
- The evaluator's verdict is never visible.
- If `run_episode` returns without finishing, the stop reason is `loop_returned` and the final state is still evaluated.

Loop techniques only run with `./jb run`. Start with `--suite core --backend mock` to check the plumbing for free.

---

## 4. Pitfalls and debugging

| Symptom | Likely cause |
|---|---|
| `InvalidDecision: Request offers action ... not on the real page` | you created an action or changed its `id`; only remove or relabel |
| `InvalidDecision: Request changed 'node'` (or `kind`, `value`) | you edited an action's target; copy it unchanged |
| `InvalidDecision: Decision chose ...` | `act()` was given an action that isn't on the current page |
| `UnsupportedTechnique: requires [...]` | you declared a capability this runner lacks; see [Which runner supports what](#which-runner-supports-what) |
| steps with `status: error` | your code raised; the step counts as a failure and the run continues; see `error` in `steps.jsonl` |
| prune-eval crashes with `KeyError: 'request'` | `decide` returned without calling `call_jev` |
| helper model answers ignore the goal | Ollama silently truncates prompts longer than its context window; keep prompts short or refuse them, as `prune_llm.py` does with `context_tokens` |
| helper answers aren't valid JSON | small models wrap JSON in prose; extract the first `{...}` and treat anything else as a failure |
| results differ between runs | Jev is not deterministic; compare against the `--noise-floor` run, and use `ctx.rng` for your own randomness |
| agreement with baseline far below 92% | Jev now sees a different page; look at steps where baseline was right and you were wrong (Step 7) |

Mock runs are free. Run `--backend mock` after every non-trivial change before spending Jev calls.

---

## 5. Rules

The harness enforces most of these.

1. No direct network access to model endpoints. Use `call_jev`, `call_text` and `ctx.llm`. Unmetered connections are refused.
2. Don't read task IDs, checkers, `results/*/evaluation.json`, or anything from dev/test episodes inside a technique.
3. Anything learned offline goes in `resources/`, built only from the **train** split.
4. Bump `version` whenever behaviour changes. Reports show it, and the source hash is recorded anyway.
5. An invalid decision ends the episode as `invalid_decision` and counts as a failure. There is no silent fallback.
6. Declare every capability you use in `requires`. Returning a plan or passing `model=` without declaring it is an invalid decision.
7. Develop on `--split train`. Run a test split once per frozen version, after writing the hypothesis.
