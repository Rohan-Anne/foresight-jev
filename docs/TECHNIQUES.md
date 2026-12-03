# Writing a technique

```bash
./jb new my_idea --group A        # or B, planner, loop
# edit jevbench/techniques/my_idea.py and experiments/my_idea.md
./jb compare my_idea --backend mock --tasks 3     # free plumbing check
./jb compare my_idea                              # real Jev, 30 Mind2Web tasks
```

Your class subclasses `jevbench.technique.Technique`. The default implementation of every hook is exactly plain Jev, so you only override what you change.

## Where your code sits

```
real page ──▶ DecisionRequest (copy) ──▶ your decide(request, call_jev) ──▶ decision ──▶ harness validates ──▶ executor
                                               │
                                               └─ call_jev(request')  (metered; request' may be pruned/rewritten)
```

The executor always acts on the **real** page, and decisions are validated against it. You can't click something that isn't there, and you can't change what an action targets.

## The interface

```python
class MyIdea(Technique):
    name = "my_idea"; version = "1"; group = "A"

    def on_episode_start(self, info):          # info.goal, info.start_url, info.first_page
    def decide(self, request, call_jev):       # MUST return a decision
    def fill_text(self, context, call_text):   # value for TYPE_TEXT; default = text helper
    def final_answer(self, context, call_answer):  # Option-B answer at the end (live suites); default = text helper
    def on_step_result(self, step):            # executed action: page_changed, url, ...
    def on_episode_end(self, outcome):         # agent status only (never the checker's verdict)
```

`request` (a `DecisionRequest`) contains:
- `page`: `{"url", "title", "text", "actions": [...]}`. Each action is `{"id", "kind": click|fill|select|scroll|wait, "label", "role", "value", "node", ...}`.
- `goal`: what Jev is asked about.
- `task_goal`: the user's original goal.
- `history`: executed steps so far.
- `step`: the decision index.

To build decisions:
- `act(action, source="my_idea", confidence=0.9)` executes an observed action **without** calling Jev.
- `done(source=...)` and `blocked(source=...)` end the episode.
- `call_jev(req)` returns Jev's decision dict. Its `confidence`, `probabilities`, `operation_probabilities` and `target_probabilities` are useful for gating.

Services available on `self.ctx`:
- `ctx.llm(messages, model=None, tag="aux:pruner", json_mode=True)`: metered OpenAI-compatible call to the auxiliary model (`JEVBENCH_AUX_*`, or by default the text model).
- `with ctx.local("my_model", input_tokens=n):`: wrap in-process model inference so its time and calls are reported.
- `ctx.config`: dict from `--config my_idea='{"k": 3}'` or a JSON file.
- `ctx.resources`: the `resources/` folder. Load frozen artifacts (memories, weights) from here; they are hashed into the manifest.
- `ctx.log(event, **data)`: your own events, kept in the episode's `events.jsonl`.
- `ctx.rng`: a seeded `random.Random`.

## Recipes by group

**Group A: fewer calls** (retrieval, action chunks, learned next-action prediction). See `techniques/memory_replay.py`.
```python
def decide(self, request, call_jev):
    guess = self.predict(request)                      # your model
    if guess and guess.confidence >= self.ctx.config.get("tau", 0.9):
        return act(request.action(guess.action_id), source="predictor", confidence=guess.confidence)
    return call_jev(request)
```
For action chunks, return `plan([a1, a2, ...], source=...)` and declare `requires = frozenset({"action_plans"})` (see [Optional capabilities](#optional-capabilities) and `techniques/fill_and_submit.py`). The harness runs each queued action only if it still resolves on the new page.
Training data:
- `./jb mind2web export --split train --out resources/mind2web/train.jsonl` writes about 7k **human** steps in Jev's exact page format: page, goal, history, gold action IDs and value.
- Recorded Jev decisions from your own Mind2Web eval runs (`results/<run>/steps.jsonl`) let you imitate Jev rather than humans. Use runs on `train` only.
- Never train on Mind2Web test splits or on Online-Mind2Web episodes.

**Group B: cheaper calls** (context compression, action-space pruning). See `techniques/prune_actions.py`.
```python
def decide(self, request, call_jev):
    smaller = request.replace()
    smaller.page["actions"] = [a for a in smaller.page["actions"] if self.keep(a, request.task_goal)]
    smaller.page["text"] = self.compress(smaller.page["text"])   # via ctx.llm(...) or ctx.local(...)
    return call_jev(smaller)
```
You may drop or relabel actions and rewrite text and history. You may **not** invent actions or change an action's `kind`, `node` or select `value`.
- **Measure first on Mind2Web.** Real pages run about 8k Jev input tokens per step. `agree w/ baseline` is exactly "does Jev still choose the same thing after compression", and step SR shows whether accuracy held.
- **Then measure on Online-Mind2Web** for task success.
- Your cost is Δ Jev tokens **plus** your pruner's own tokens (`Δ all input tokens`).

**Planner** (Rohit: foundation model on top, Jev below). See `techniques/subgoal_planner.py`. Plan in `on_episode_start` with `ctx.llm`, rewrite `request.goal` per sub-goal, and intercept Jev's DONE to advance the plan. The planner model's calls and tokens are charged as auxiliary cost, so a planner wins only if total cost drops.

## Optional capabilities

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

This is why one idea may need two runs. Use `compare` for cheap step-level accuracy and cost on Mind2Web, if the idea has a step-level form. Use `run` on a live suite for the full effect.

## Owning the loop (`LoopTechnique`)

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

## Rules (the harness enforces most of them)

1. No direct network access to model endpoints. Use `call_jev`, `call_text` and `ctx.llm`. Unmetered connections are refused.
2. Don't read task IDs, checkers, `results/*/evaluation.json`, or anything from dev/test episodes inside a technique.
3. Anything learned offline goes in `resources/`, built only from the **train** split.
4. Bump `version` whenever behaviour changes. Reports show it, and the source hash is recorded anyway.
5. An invalid decision ends the episode as `invalid_decision` and counts as a failure. There is no silent fallback.
6. Declare every capability you use in `requires`. Returning a plan or passing `model=` without declaring it is an invalid decision.
