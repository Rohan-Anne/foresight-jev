"""Harness-side machinery for the extended technique contract.

* `PlanQueue` - follow-up actions from `plan(...)` decisions ("action_plans").
* `Env`       - what a `LoopTechnique.run_episode(env)` drives ("loop").

Both keep the harness invariants of the `decide` path: decisions are validated against the REAL page and executed by
Jev's own (unmodified) executor, every model call is metered, safety filtering and budgets apply, and techniques never
see evaluator data.
"""

import copy
import time

from .technique import (
    TERMINAL,
    DecisionRequest,
    InvalidDecision,
    act,
    choose_with_options,
    normalize_decision,
    resolve_plan_step,
    validate_plan,
    validate_request,
)


class BudgetExhausted(RuntimeError):
    """Raised by `Env` once the episode's action or decision budget is used up. `reason` is the stop reason."""

    def __init__(self, reason: str):
        super().__init__(f"episode {reason.replace('_', ' ')} exhausted")
        self.reason = reason


class PlanQueue:
    """Queued follow-up actions of the most recent `plan(...)` decision."""

    def __init__(self, technique, recorder):
        self.technique, self.recorder = technique, recorder
        self.steps, self.source = [], None

    def take(self, decision: dict) -> None:
        """Called with every normalized decision that came from `decide`. Starts a new plan or clears the old one."""
        steps = decision.pop("plan", None)
        self.steps, self.source = [], None
        if not steps:
            return
        if "action_plans" not in self.technique.requires:
            raise InvalidDecision("Decision carries a plan; declare requires = {'action_plans'} on the technique")
        if decision["choice"] in TERMINAL:
            raise InvalidDecision("A DONE/BLOCKED decision cannot carry a plan")
        self.steps, self.source = list(validate_plan(steps)), decision["source"]
        self.recorder.emit("plan", source=self.source, steps=len(self.steps))

    def next(self, request: DecisionRequest, real_page: dict) -> dict | None:
        """Decision for the next queued step if it still applies on this page, else None (and the plan is dropped)."""
        if not self.steps:
            return None
        step = self.steps.pop(0)
        action = resolve_plan_step(step, request.page)
        reason = None
        if action is None:
            reason = "unresolved"
        elif not self.technique.continue_plan(copy.deepcopy(step), copy.deepcopy(action), request):
            reason = "vetoed"
        if reason:
            self.recorder.emit("plan_dropped", reason=reason, step=step, remaining=len(self.steps))
            self.steps, self.source = [], None
            return None
        decision = normalize_decision(act(action, source=f"{self.source}:plan"), real_page)
        decision["planned"] = True
        return decision

    def clear(self):
        self.steps, self.source = [], None


class Env:
    """The episode as seen by a `LoopTechnique`.

        request = env.observe()                      # current page (safety-filtered), goal, history, step
        decision = env.jev(request, model=None)      # metered Jev call; request may be pruned/rewritten (Group B)
        result = env.execute(decision, text=None)    # validated + executed by Jev's executor; returns what happened
        env.finish("done")                           # or "blocked"; ends the episode

    Also: env.goal, env.start_url, env.llm (= ctx.llm), env.done, env.status, env.steps_left, env.decisions_left.
    `execute` raises `BudgetExhausted` when the episode budget is used up (the harness records the stop reason).
    """

    def __init__(self, *, agent, goal, start_url, guard, choose, record, after_step, text_override, stale_error,
                 max_steps, max_decisions, technique, screenshots=False):
        self._agent, self.goal, self.start_url = agent, goal, start_url
        self._guard, self._choose, self._record, self._after_step = guard, choose, record, after_step
        self._text_override, self._stale_error = text_override, stale_error
        self._max_steps, self._max_decisions = max_steps, max_decisions
        self._technique, self._screenshots = technique, screenshots
        self.llm = technique.ctx.llm
        self.decisions = 0
        self.budget_stop = None
        self._real = None
        self._request = None
        self._jev_calls = []
        if agent.state.get("started_at") is None:
            agent.state["started_at"] = time.perf_counter()

    # ---------------------------------------------------------------- state
    @property
    def status(self) -> str:
        return self._agent.state["status"]

    @property
    def done(self) -> bool:
        return self.status in {"done", "blocked"} or self.budget_stop is not None

    @property
    def steps_left(self) -> int:
        return max(0, self._max_steps - len(self._agent.state["history"]))

    @property
    def decisions_left(self) -> int:
        return max(0, self._max_decisions - self.decisions)

    def observe(self) -> DecisionRequest:
        """Fresh observation of the real page (re-read if it changed since the last observation)."""
        state = self._agent.state
        if not state["browser"].fresh(state["page"]):
            state["page"] = state["browser"].observe(screenshot=self._agent.screenshots)
        page = state["page"]
        self._real = self._guard(page)
        lite = {k: v for k, v in self._real.items() if k not in ("screenshot", "marker", "page_key", "guards")}
        self._request = DecisionRequest(page=copy.deepcopy(lite), goal=self.goal,
                                        history=copy.deepcopy(state["history"]), step=self.decisions,
                                        task_goal=self.goal,
                                        screenshot=page.get("screenshot") if self._screenshots else None)
        return self._request

    # ---------------------------------------------------------------- models
    def jev(self, request: DecisionRequest | None = None, *, model: str | None = None) -> dict:
        """Ask Jev about `request` (default: the last observation). Metered; counts as a Jev call."""
        if self._request is None:
            raise InvalidDecision("Call env.observe() before env.jev()")
        if model is not None and "jev_options" not in self._technique.requires:
            raise InvalidDecision("call env.jev(model=...) only with requires including 'jev_options'")
        request = request or self._request
        validate_request(request, self._real)
        decision = choose_with_options(self._choose, request, model=model)
        self._jev_calls.append({k: decision.get(k) for k in ("choice", "operation", "target", "confidence", "model")}
                               | {"modified_request": request.page != self._request.page
                                  or request.goal != self._request.goal or request.history != self._request.history,
                                  "model_option": model})
        decision.pop("request", None)
        return {**decision, "source": "jev"}

    # ---------------------------------------------------------------- acting
    def execute(self, decision: dict, *, text: str | None = None) -> dict:
        """Validate `decision` against the current real page and execute it with Jev's executor.

        `text` (fill actions only) supplies the value instead of calling `fill_text`. Returns
        {"executed": bool, "stale": bool, "status": ..., and for actions the history entry: action, kind, text,
        page_changed, url, ...}. A stale page (it changed between observe and execute) executes nothing.
        """
        if self.done:
            raise InvalidDecision(f"Episode already ended ({self.budget_stop or self.status})")
        if self.decisions >= self._max_decisions:
            self.budget_stop = "decision_budget"
            raise BudgetExhausted(self.budget_stop)
        if self._request is None:
            self.observe()
        state = self._agent.state
        page = state["page"]
        real = self._guard(page)
        out = normalize_decision(decision, real)
        out.pop("plan", None)
        terminal = out["choice"] in TERMINAL
        if not terminal and len(state["history"]) >= self._max_steps:
            self.budget_stop = "action_budget"
            raise BudgetExhausted(self.budget_stop)
        action = next((a for a in real["actions"] if a["id"] == out["choice"]), None)
        if text is not None:
            if not (action and action["kind"] == "fill" and isinstance(text, str) and text.strip()):
                raise InvalidDecision("text= is only valid for a fill action, as a non-empty string")
            self._text_override["value"] = text
        request = self._request
        self._record(request, out, self._jev_calls)
        self.decisions += 1
        self._jev_calls = []
        before = len(state["history"])
        state["decision"], state["status"] = out, "predicted"
        try:
            self._agent.command("act", {"fingerprint": page["fingerprint"]})
        except self._stale_error:
            state["decision"], state["status"] = None, "ready"
            state["page"] = state["browser"].observe(screenshot=self._agent.screenshots)
            self._request = None
            return {"executed": False, "stale": True, "status": self.status}
        finally:
            self._text_override.pop("value", None)
        self._request = None
        self._after_step()
        result = {"executed": True, "stale": False, "status": self.status}
        if len(state["history"]) > before:
            entry = state["history"][-1]
            result.update({k: entry.get(k) for k in ("action", "kind", "choice", "text", "page_changed", "url")})
        return result

    def finish(self, status: str = "done") -> dict:
        if status not in ("done", "blocked"):
            raise ValueError("status must be 'done' or 'blocked'")
        source = self._technique.name
        return self.execute({"choice": status.upper(), "operation": status.upper(), "source": source})
