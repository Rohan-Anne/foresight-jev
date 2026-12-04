"""Offline step-level evaluation (Mind2Web-style), on states recorded during a campaign.

For each recorded step where plain Jev decided, we ask the technique to decide on the SAME page/goal/history
(teacher forcing) and compare with Jev's recorded choice.

Jev access modes:
  reference - `call_jev` returns Jev's recorded answer, but ONLY for an unmodified request. Free. Use for Group A
              (predictors/retrieval) to measure coverage and agreement without spending anything.
  live      - `call_jev` sends the (possibly pruned) request to Jev. Costs Jev calls. Use for Group B, and run
              baseline in live mode to measure Jev's own self-agreement (the ceiling any technique can reach).

Metrics: operation accuracy, element (choice) accuracy, step agreement, coverage (decided without Jev), agreement on
covered vs uncovered steps, Jev calls per step, Jev input tokens per step vs the recorded request.
"""

import copy
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import config, metering
from .technique import (
    Context,
    DecisionRequest,
    EpisodeInfo,
    InvalidDecision,
    choose_with_options,
    load_technique,
    normalize_decision,
    validate_request,
)

# Teacher-forced replay: no screenshots are recorded, plans cannot execute, and feedback is not the technique's own.
CAPABILITIES = frozenset({"jev_options", "episode_store"})


class NeedsLiveJev(RuntimeError):
    pass


def recorded_steps(source: Path, technique="baseline", split=None):
    for folder in sorted((source / "episodes").glob("*")):
        result_path = folder / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        if result.get("technique") != technique or (split and result.get("split") != split):
            continue
        steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()] \
            if (folder / "steps.jsonl").exists() else []
        usable = [s for s in steps if s["decision"]["source"] == "jev" and len(s["jev_calls"]) == 1
                  and not s["jev_calls"][0]["modified_request"]]
        if usable:
            yield folder.name, result, usable


def run(args):
    source, out = Path(args.source), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists; choose a new --out")
    out.mkdir(parents=True)
    config.apply_browser_env()
    os.environ.update(config.backend_env(args.backend))
    if args.jev == "live":
        config.check_backend(args.backend)
    from jev_ultrafast import model

    model_choose = model.choose

    started_servers = []
    if args.jev == "live" and args.backend == "mock":
        from .mock import MockServer
        started_servers.append(MockServer(config.mock_port()).start())
    if args.jev == "live" and args.backend == "jev" and not config.setting("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is required for --jev live with the real backend")

    recorder = metering.Recorder(out / "events.jsonl")
    jev_url = os.environ.get("JEVBENCH_JEV_URL", config.JEV_DEFAULT_URL)
    text_url = os.environ.get("TEXT_MODEL_BASE_URL")
    endpoints = metering.Endpoints(config.JEV_DEFAULT_URL, text_url, config.setting("JEVBENCH_AUX_BASE_URL", text_url),
                                   jev_rewrite=jev_url if jev_url.rstrip("/") != config.JEV_DEFAULT_URL else None)
    budget = metering.JevBudget(out / "jev_requests.count", args.max_jev_requests)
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

    conf = json.loads(Path(args.config).read_text()) if args.config and Path(args.config).exists() else (
        json.loads(args.config) if args.config else {})
    cls = load_technique(args.technique)
    episodes = list(recorded_steps(source, args.source_technique, args.split))
    if args.limit:
        episodes = episodes[: args.limit]
    rows = []
    store = out / "store"
    store.mkdir()
    with (out / "steps.jsonl").open("w") as stream:
        for name, result, steps in episodes:
            technique = cls(Context(config=conf, recorder=recorder, llm_impl=llm_impl,
                                    resources=config.ROOT / "resources", seed=args.seed,
                                    capabilities=CAPABILITIES, store=store))
            technique.on_episode_start(EpisodeInfo(goal=steps[0]["task_goal"], start_url=steps[0]["page"]["url"],
                                                   first_page=copy.deepcopy(steps[0]["page"])))
            for index, step in enumerate(steps):
                reference = step["decision"]
                request = DecisionRequest(page=copy.deepcopy(step["page"]), goal=step["goal"],
                                          history=copy.deepcopy(step["history"]), step=step["step"],
                                          task_goal=step["task_goal"])
                calls = []
                before = len(recorder.events())

                def call_jev(req=None, *, model=None, _step=step, _request=request, _calls=calls):
                    req = req or _request
                    if model is not None and "jev_options" not in cls.requires:
                        raise InvalidDecision("call_jev(model=...) needs requires including 'jev_options'")
                    validate_request(req, _step["page"])
                    unmodified = req.page == _step["page"] and req.goal == _step["goal"] and \
                        req.history == _step["history"]
                    _calls.append({"modified": not unmodified, "model_option": model})
                    if args.jev == "reference":
                        if not unmodified or model is not None:
                            raise NeedsLiveJev("modified request or another Jev model needs --jev live")
                        return {**_step["decision"], "source": "jev", "probabilities": {}}
                    with metering.purpose("jev_decision"):
                        decision = choose_with_options(model_choose, req, model=model)
                    decision.pop("request", None)
                    return {**decision, "source": "jev"}

                row = {"episode": name, "task_id": result["task_id"], "template": result["template"],
                       "step": step["step"], "reference": reference["choice"],
                       "reference_operation": reference["operation"],
                       "reference_tokens_est": step["jev_calls"][0].get("input_tokens_est")}
                try:
                    decision = normalize_decision(technique.decide(request, call_jev), step["page"])
                    if decision.get("plan"):
                        raise InvalidDecision("plans need requires={'action_plans'}, which replay cannot run")
                    row.update(choice=decision["choice"], operation=decision["operation"], source=decision["source"],
                               status="ok")
                except NeedsLiveJev:
                    row.update(status="requires_live")
                except (InvalidDecision, RuntimeError, ValueError) as error:
                    row.update(status="error", error=str(error))
                new = [e for e in recorder.events()[before:] if e["event"] == "http" and e["backend"] == "jev"]
                row["jev_calls"] = len(calls)
                row["jev_requests"] = len(new)
                row["jev_tokens_est"] = sum(e.get("input_tokens_est", 0) for e in new)
                if row["status"] == "ok":
                    row["op_match"] = row["operation"] == row["reference_operation"]
                    row["choice_match"] = row["choice"] == row["reference"]
                    row["covered"] = len(calls) == 0
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                following = steps[index + 1]["history"] if index + 1 < len(steps) else []
                if len(following) > len(step["history"]):
                    technique.on_step_result(copy.deepcopy(following[-1]))
    for server in started_servers:
        server.stop()
    summary = summarize(rows)
    summary.update(source=str(source), technique=args.technique, config=conf, jev_mode=args.jev,
                   backend=args.backend, created=datetime.now(timezone.utc).isoformat(),
                   cost=metering.summarize(recorder.events()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text(replay_markdown(summary))
    print((out / "report.md").read_text())
    return summary


def _rate(rows, key):
    return sum(1 for r in rows if r.get(key)) / len(rows) if rows else None


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    covered = [r for r in ok if r["covered"]]
    called = [r for r in ok if not r["covered"]]
    ref_tokens = [r["reference_tokens_est"] for r in ok if r.get("reference_tokens_est")]
    live_tokens = [r["jev_tokens_est"] for r in called if r["jev_requests"]]
    return {
        "steps": len(rows), "evaluated": len(ok),
        "requires_live": sum(1 for r in rows if r["status"] == "requires_live"),
        "errors": sum(1 for r in rows if r["status"] == "error"),
        "operation_accuracy": _rate(ok, "op_match"),
        "step_agreement": _rate(ok, "choice_match"),
        "coverage": len(covered) / len(ok) if ok else None,
        "agreement_on_covered": _rate(covered, "choice_match"),
        "agreement_on_jev_called": _rate(called, "choice_match"),
        "jev_calls_per_step": sum(r["jev_calls"] for r in ok) / len(ok) if ok else None,
        "reference_tokens_per_step_est": sum(ref_tokens) / len(ref_tokens) if ref_tokens else None,
        "live_tokens_per_called_step_est": sum(live_tokens) / len(live_tokens) if live_tokens else None,
    }


def replay_markdown(s):
    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}%"

    def num(x):
        return "—" if x is None else f"{x:,.1f}"

    return "\n".join([
        f"# Replay: {s['technique']} on {s['source']} (Jev: {s['jev_mode']}, backend: {s['backend']})", "",
        *(["> WARNING: MOCK backend — plumbing test only, not research evidence.", ""] if s["backend"] == "mock"
          and s["jev_mode"] == "live" else []),
        f"Steps: {s['steps']} · evaluated: {s['evaluated']} · need live Jev: {s['requires_live']} · errors: {s['errors']}",
        "", "| Metric | Value |", "|---|---|",
        f"| Step agreement with recorded Jev choice | {pct(s['step_agreement'])} |",
        f"| Operation accuracy | {pct(s['operation_accuracy'])} |",
        f"| Coverage (decided without calling Jev) | {pct(s['coverage'])} |",
        f"| Agreement on covered steps | {pct(s['agreement_on_covered'])} |",
        f"| Agreement on steps that still called Jev | {pct(s['agreement_on_jev_called'])} |",
        f"| Jev calls per step | {num(s['jev_calls_per_step'])} |",
        f"| Recorded Jev input tokens per step (est.) | {num(s['reference_tokens_per_step_est'])} |",
        f"| Live Jev input tokens per called step (est.) | {num(s['live_tokens_per_called_step_est'])} |", ""])
