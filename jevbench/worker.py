"""Run ONE episode (task x technique x trial) in a fresh process, then evaluate it.

    python -m jevbench.worker path/to/spec.json

Process isolation guarantees that technique state, monkeypatches and caches cannot cross episode boundaries
(anything a technique learns offline must be loaded explicitly from `resources/`, and is hashed in the manifest).
The one deliberate exception is `ctx.store` ("episode_store"): a folder the campaign keeps per technique and trial,
so test-time memory is explicit, ordered by the campaign's seeded schedule, and inspectable afterwards.
"""

import copy
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

LITE_DROP = ("screenshot", "marker", "page_key", "guards")
# Live episodes support every optional capability ("episode_store" only when the campaign provides a store).
CAPABILITIES = frozenset({"jev_options", "action_plans", "screenshot", "episode_store", "closed_loop", "loop"})


def lite(page):
    return {k: v for k, v in page.items() if k not in LITE_DROP}


def write(path: Path, data):
    path.write_text(json.dumps(data, indent=1, default=str))


def run(spec_path: str) -> dict:
    spec = json.loads(Path(spec_path).read_text())
    out = Path(spec["output"])
    out.mkdir(parents=True, exist_ok=True)

    from . import config

    # Environment must be final before jev_ultrafast / browser_harness are imported.
    for key in [k for k in os.environ if k.startswith("JEV_")]:
        del os.environ[key]
    config.apply_browser_env()
    os.environ.update(config.backend_env(spec["backend"]))

    from jev_ultrafast import agent as agent_module
    from jev_ultrafast import model
    from jev_ultrafast.browser import StalePage

    from . import browser as jbrowser
    from . import metering, safety, sites
    from .answer import answer_context, call_answer
    from .evaluate import evaluate
    from .loop import BudgetExhausted, Env, PlanQueue
    from .technique import (
        Context,
        DecisionRequest,
        EpisodeInfo,
        InvalidDecision,
        LoopTechnique,
        choose_with_options,
        load_technique,
        normalize_decision,
        validate_request,
    )
    from .trajectory import TrajectoryRecorder

    task = spec["task"]
    live = bool(task.get("live"))
    guard_on = bool(spec.get("safety", live))
    answer_on = bool(spec.get("answer_step", task.get("answer_step", False)))
    # The evaluator's admin token is held here and removed from the environment before technique code loads.
    admin_token = os.environ.pop("JEVBENCH_ADMIN_TOKEN", (spec.get("site") or {}).get("token", ""))
    recorder = metering.Recorder(out / "events.jsonl")
    jev_url = os.environ.get("JEVBENCH_JEV_URL", config.JEV_DEFAULT_URL)
    text_url = os.environ.get("TEXT_MODEL_BASE_URL")
    aux_url = config.setting("JEVBENCH_AUX_BASE_URL", text_url)
    endpoints = metering.Endpoints(config.JEV_DEFAULT_URL, text_url, aux_url,
                                   jev_rewrite=jev_url if jev_url.rstrip("/") != config.JEV_DEFAULT_URL else None)
    budget = metering.JevBudget(Path(spec["budget_file"]) if spec.get("budget_file") else None,
                                spec.get("max_jev_requests"))
    client = metering.metered_client(recorder, endpoints, budget)
    model.CLIENT = client
    metering.guard_sockets(endpoints)

    def llm_impl(messages, *, model=None, json_mode=True, max_tokens=512, temperature=0, **extra):
        base = (config.setting("JEVBENCH_AUX_BASE_URL") or text_url or "").rstrip("/")
        key = config.setting("JEVBENCH_AUX_API_KEY") or os.environ.get("TEXT_MODEL_API_KEY", "")
        body = {"model": model or config.setting("JEVBENCH_AUX_MODEL") or os.environ.get("TEXT_MODEL"),
                "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **extra}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        response = client.post(base + "/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
        response.raise_for_status()
        return response.json()

    technique_cls = load_technique(spec["technique"]["spec"])
    store = Path(spec["store"]) if spec.get("store") else None
    if store is not None:
        store.mkdir(parents=True, exist_ok=True)
    capabilities = CAPABILITIES if store is not None else CAPABILITIES - {"episode_store"}
    ctx = Context(config=spec["technique"].get("config", {}), recorder=recorder, llm_impl=llm_impl,
                  resources=config.ROOT / "resources", seed=spec["seed"], capabilities=capabilities, store=store)
    technique = technique_cls(ctx)
    wants_screenshot = "screenshot" in technique_cls.requires

    steps_log = (out / "steps.jsonl").open("a")
    counters = {"decisions": 0, "by_source": {}, "last_page": None, "hidden": 0, "planned": 0}
    original_choose, original_text = model.choose, model.field_text
    plans = PlanQueue(technique, recorder)
    text_override = {}

    def guarded(page):
        # Live sites: irreversible controls are never offered to any technique or to Jev.
        real, hidden = safety.guard(page) if guard_on else (page, [])
        if hidden:
            counters["hidden"] += len(hidden)
            recorder.emit("safety_hidden", step=counters["decisions"], count=len(hidden), labels=hidden[:20])
        return real

    def record_decision(request, decision, jev_calls):
        counters["decisions"] += 1
        counters["by_source"][decision["source"]] = counters["by_source"].get(decision["source"], 0) + 1
        counters["planned"] += bool(decision.get("planned"))
        steps_log.write(json.dumps({
            "step": request.step, "goal": request.goal, "task_goal": task["goal"], "page": request.page,
            "history": request.history,
            "decision": {k: decision.get(k) for k in ("choice", "operation", "target", "confidence", "source",
                                                      "planned")},
            "jev_calls": jev_calls}, default=str) + "\n")
        steps_log.flush()
        recorder.emit("decision", step=request.step, source=decision["source"], choice=decision["choice"],
                      jev_calls=len(jev_calls), planned=bool(decision.get("planned")))

    def harness_choose(page, goal, history):
        counters["last_page"] = page
        real = guarded(page)
        request = DecisionRequest(page=copy.deepcopy(lite(real)), goal=goal, history=copy.deepcopy(history),
                                  step=counters["decisions"], task_goal=task["goal"],
                                  screenshot=page.get("screenshot") if wants_screenshot else None)
        jev_calls = []

        def call_jev(req=None, *, model=None):
            req = req or request
            if model is not None and "jev_options" not in technique_cls.requires:
                raise InvalidDecision("call_jev(model=...) needs requires including 'jev_options'")
            validate_request(req, real)
            with metering.purpose("jev_decision"):
                decision = choose_with_options(original_choose, req, model=model)
            jev_calls.append({k: decision.get(k) for k in ("choice", "operation", "target", "confidence", "model")}
                             | {"modified_request": req.page != lite(real) or req.goal != goal
                                or req.history != history, "model_option": model,
                                "input_tokens_est": metering.estimate_tokens(json.dumps(decision.get("request")))})
            return {**decision, "source": "jev"}

        decision = plans.next(request, real)          # queued plan step (no technique or Jev call), if any
        if decision is None:
            decision = normalize_decision(technique.decide(request, call_jev), real)
            plans.take(decision)
        record_decision(request, decision, jev_calls)
        decision.pop("request", None)
        return decision

    def harness_text(context):
        if "value" in text_override:                  # LoopTechnique supplied the value via env.execute(text=...)
            return text_override.pop("value"), {"model": technique_cls.name, "latency_ms": 0, "usage": {}}

        def call_text(ctx_dict=None):
            with metering.purpose("text_value"):
                return original_text(ctx_dict or context)

        value = technique.fill_text(copy.deepcopy(context), call_text)
        if not (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str)):
            raise InvalidDecision("fill_text must return (value, helper_info)")
        return value

    agent_module.choose = harness_choose
    agent_module.field_text = harness_text
    agent_module.MAX_STEPS = 10_000          # the harness enforces its own, recorded budgets
    agent_module.Browser = jbrowser.isolated_browser_class(task.get("cookies"))

    result = {
        "episode_id": spec["episode_id"], "task_id": task["id"], "suite": task["suite"], "app": task["app"],
        "template": task["template"], "split": task["split"], "generalization": task["generalization"],
        "difficulty": task.get("difficulty"), "oracle_steps": task.get("oracle_steps"),
        "technique": spec["technique"]["name"], "technique_version": technique_cls.version,
        "technique_group": technique_cls.group, "trial": spec["trial"], "warmup": spec.get("warmup", False),
        "backend": spec["backend"], "success": False, "eval_status": "error", "agent_status": None,
        "stop_reason": "error", "actions": 0, "decisions": 0, "error": None,
    }
    agent = None
    trajectory = None
    final_answer = None
    started = time.perf_counter()

    def on_timeout(*_):
        raise TimeoutError(f"episode exceeded {spec['timeout']}s")

    signal.signal(signal.SIGALRM, on_timeout)
    signal.setitimer(signal.ITIMER_REAL, spec["timeout"])
    try:
        if spec.get("site"):
            sites.reset_episode(spec["site"]["base_url"], admin_token, spec["episode_id"], task["app"],
                                task.get("variant"))
            start_url = f"{spec['site']['base_url']}/__start?ep={spec['episode_id']}&to={task['start_path']}"
        else:
            start_url = task["start_url"]
        frames = out / "frames" if spec.get("screenshots") else None
        agent = agent_module.Agent(start_url, task["goal"], record_dir=frames,
                                   screenshots=bool(frames) or live or wants_screenshot)
        trajectory = (TrajectoryRecorder(out / "om2w", task["source_id"], task["goal"], task["reference_length"])
                      if live else None)
        write(out / "initial.json", {"page": lite(agent.state["page"])})
        technique.on_episode_start(EpisodeInfo(goal=task["goal"], start_url=start_url,
                                               first_page=copy.deepcopy(lite(agent.state["page"]))))
        reported = [0]

        def report_new_steps(notify=True):
            while reported[0] < len(agent.state["history"]):
                entry = agent.state["history"][reported[0]]
                if trajectory is not None and counters["last_page"] is not None:
                    before = counters["last_page"]
                    executed = next((a for a in before["actions"] if a["id"] == entry["choice"]), None)
                    if executed is not None:
                        trajectory.add_action(before, executed, entry.get("text"), entry.get("page_changed"))
                if notify:
                    technique.on_step_result(copy.deepcopy(entry))
                reported[0] += 1

        if isinstance(technique, LoopTechnique):
            def env_guard(page):
                counters["last_page"] = page
                return guarded(page)

            def metered_choose(page, goal, history):
                with metering.purpose("jev_decision"):
                    return original_choose(page, goal, history)

            env = Env(agent=agent, goal=task["goal"], start_url=start_url, guard=env_guard, choose=metered_choose,
                      record=record_decision, after_step=lambda: report_new_steps(notify=False),
                      text_override=text_override, stale_error=StalePage, max_steps=spec["max_steps"],
                      max_decisions=spec["max_decisions"], technique=technique, screenshots=wants_screenshot)
            try:
                technique.run_episode(env)
                status = agent.state["status"]
                result["stop_reason"] = (status if status in {"done", "blocked"}
                                         else env.budget_stop or "loop_returned")
            except BudgetExhausted as error:
                result["stop_reason"] = error.reason
        else:
            while True:
                state = agent.state
                if state["status"] in {"done", "blocked"}:
                    result["stop_reason"] = state["status"]
                    break
                if len(state["history"]) >= spec["max_steps"]:
                    result["stop_reason"] = "action_budget"
                    break
                if counters["decisions"] >= spec["max_decisions"]:
                    result["stop_reason"] = "decision_budget"
                    break
                agent.command("tick")
                report_new_steps()
    except TimeoutError as error:
        result.update(stop_reason="timeout", error=str(error))
    except InvalidDecision as error:
        result.update(stop_reason="invalid_decision", error=str(error))
    except Exception as error:  # noqa: BLE001 - every failure is a recorded, charged outcome
        reason = "model_error" if "Model" in str(error) or "TypeSafe" in str(error) else "agent_error"
        if "budget" in str(error) and "exhausted" in str(error):
            reason = "campaign_budget_exhausted"
        result.update(stop_reason=reason, error=f"{type(error).__name__}: {error}")
        (out / "traceback.txt").write_text(traceback.format_exc())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        result["episode_ms"] = (time.perf_counter() - started) * 1000
        steps_log.close()
    if agent is not None:
        result["agent_status"] = agent.state["status"] if agent.state["status"] in {"done", "blocked"} else None
        result["actions"] = len(agent.state["history"])
        result["stale"] = getattr(agent.state["browser"], "stale", {})
        write(out / "final.json", {"page": lite(agent.state["page"]), "status": agent.state["status"],
                                   "history": agent.state["history"]})
        try:
            technique.on_episode_end({"status": result["agent_status"], "stop_reason": result["stop_reason"],
                                      "actions": result["actions"]})
        except Exception as error:  # noqa: BLE001
            recorder.emit("technique_error", where="on_episode_end", error=str(error))
        if answer_on:
            context = answer_context(task["goal"], agent.state["page"], agent.state["history"])

            def call_ans(ctx_dict=None):
                with metering.purpose("answer"):
                    return call_answer(ctx_dict or context, client)

            try:
                final_answer, _ = technique.final_answer(copy.deepcopy(context), call_ans)
            except Exception as error:  # noqa: BLE001 - a failed answer is recorded; the task is still evaluated
                recorder.emit("answer_error", error=f"{type(error).__name__}: {error}")
            result["final_answer"] = final_answer
        if trajectory is not None:
            try:
                path = trajectory.finish(agent.state["page"], final_answer)
                result["trajectory"] = str(path.parent.relative_to(out))
            except Exception as error:  # noqa: BLE001
                recorder.emit("trajectory_error", error=str(error))
        try:
            state = None
            if spec.get("site"):
                state = sites.episode_state(spec["site"]["base_url"], admin_token, spec["episode_id"])["state"]
            verdict = evaluate(task, state=state, page=jbrowser.EvalPage(agent.browser), answer=final_answer)
        except Exception as error:  # noqa: BLE001
            verdict = {"status": "error", "success": False, "checks": [], "error": str(error)}
        write(out / "evaluation.json", verdict)
        result["eval_status"], result["success"] = verdict["status"], verdict["success"]
        try:
            agent.close()
        except Exception as error:  # noqa: BLE001
            recorder.emit("cleanup_error", error=str(error))
    result["decisions"] = counters["decisions"]
    result["decisions_by_source"] = counters["by_source"]
    result["planned_decisions"] = counters["planned"]
    result["technique_requires"] = sorted(technique_cls.requires)
    result["safety_hidden_actions"] = counters["hidden"]
    result["claimed_done"] = result["agent_status"] == "done"
    result["false_done"] = result["claimed_done"] and result["eval_status"] == "failed"
    result.update(metering.summarize(recorder.events()))
    write(out / "result.json", result)
    return result


if __name__ == "__main__":
    run(sys.argv[1])
