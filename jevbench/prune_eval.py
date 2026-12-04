"""Offline check of a Group B pruner WITHOUT calling Jev: does the human's action survive, and how much smaller is
Jev's request?

Each step runs the technique's `decide` with a `call_jev` that captures the request instead of sending it. Jev's
request body is built by the pinned upstream `choose` (its HTTP post is intercepted), so the size reflects exactly
what Jev would be billed for. Billed tokens are estimated from body size with a fit on real Jev usage.
"""

import copy
import json
import os
import random
import statistics
import time
from pathlib import Path

import httpx

from . import config, metering
from .mind2web import norm_value
from .technique import Context, DecisionRequest, load_technique, validate_request


class _Captured(Exception):
    def __init__(self, body):
        self.body = body


class MemoryRecorder(metering.Recorder):
    def __init__(self, path: Path):
        super().__init__(path)
        self.rows = []

    def emit(self, event: str, **data):
        super().emit(event, **data)
        self.rows.append({"event": event, **data})

    def events(self):
        return list(self.rows)


def jev_body_tokens(page, goal, history):
    from jev_ultrafast import model

    def capture(url, key, body):
        raise _Captured(body)

    original, had_key = model.post_json, "TYPESAFE_API_KEY" in os.environ
    model.post_json = capture
    os.environ.setdefault("TYPESAFE_API_KEY", "offline")
    try:
        model.choose(page, goal, history)
    except _Captured as captured:
        content = httpx.Request("POST", "https://api.typesafe.ai/v1/systemone", json=captured.body).content
        return metering.estimate_tokens(content.decode())
    finally:
        model.post_json = original
        if not had_key:
            del os.environ["TYPESAFE_API_KEY"]
    raise RuntimeError("upstream choose() did not build a request")


def gold_survives(page, gold):
    want = {"CLICK": "click", "TYPE": "fill", "SELECT": "select"}.get(gold["op"], "click")
    return any(a.get("backend_node_id") in gold["backend_node_ids"] and a["kind"] == want and (
        want != "select" or norm_value(a.get("value")) == norm_value(gold.get("value")))
        for a in page["actions"])


def sample_steps(data: Path, n_steps: int, seed: int):
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r)
    tasks = sorted(by_task)
    random.Random(seed).shuffle(tasks)
    chosen = []
    for t in tasks:
        if len(chosen) >= n_steps:
            break
        chosen.extend(by_task[t])
    return chosen[:n_steps]


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.config).read_text()) if args.config and Path(args.config).exists() else json.loads(
        args.config or "{}")
    manifest = {"technique": args.technique, "config": cfg, "data": str(args.data), "steps": args.steps,
                "seed": args.seed, "aux_model": cfg.get("model") or config.setting("JEVBENCH_AUX_MODEL")
                or os.environ.get("TEXT_MODEL"), "harness_hash": config.package_hash()}
    steps_path = out / "steps.jsonl"
    done = set()
    if (out / "manifest.json").exists():
        previous = json.loads((out / "manifest.json").read_text())
        if {k: previous.get(k) for k in manifest if k != "harness_hash"} != {
                k: manifest[k] for k in manifest if k != "harness_hash"}:
            raise SystemExit(f"{out} holds a different evaluation; choose a new --out")
        if steps_path.exists():
            done = {(r["task_id"], r["step"]) for r in map(json.loads, steps_path.read_text().splitlines())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    text_url = os.environ.get("TEXT_MODEL_BASE_URL")
    aux_url = config.setting("JEVBENCH_AUX_BASE_URL", text_url)
    recorder = MemoryRecorder(out / "events.jsonl")
    client = metering.metered_client(recorder, metering.Endpoints(config.JEV_DEFAULT_URL, text_url, aux_url),
                                     timeout=300)

    def llm_impl(messages, *, model=None, json_mode=True, max_tokens=512, temperature=0, **extra):
        key = config.setting("JEVBENCH_AUX_API_KEY") or os.environ.get("TEXT_MODEL_API_KEY", "")
        body = {"model": model or config.setting("JEVBENCH_AUX_MODEL") or os.environ.get("TEXT_MODEL"),
                "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **extra}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        response = client.post(aux_url.rstrip("/") + "/chat/completions", json=body,
                               headers={"Authorization": f"Bearer {key}"})
        response.raise_for_status()
        return response.json()

    cls = load_technique(args.technique)
    technique = cls(Context(config=cfg, recorder=recorder, llm_impl=llm_impl,
                            resources=config.ROOT / "resources", seed=args.seed))
    steps = sample_steps(Path(args.data), args.steps, args.seed)
    with steps_path.open("a") as stream:
        for i, s in enumerate(steps):
            step = len(s["history"])
            if (s["task_id"], step) in done:
                continue
            page = s["page"]
            request = DecisionRequest(page=copy.deepcopy(page), goal=s["goal"], history=copy.deepcopy(s["history"]),
                                      step=step, task_goal=s["goal"])
            sent = {}

            def call_jev(req=None, _request=request, _page=page):
                req = req or _request
                validate_request(req, _page)
                sent["request"] = req
                return {"choice": "DONE", "operation": "DONE", "source": "jev"}

            before = len(recorder.rows)
            started = time.perf_counter()
            technique.decide(request, call_jev)
            ms = (time.perf_counter() - started) * 1000
            new = recorder.rows[before:]
            pruned = sent["request"].page
            est_before = jev_body_tokens(page, s["goal"], s["history"])
            est_after = jev_body_tokens(pruned, s["goal"], s["history"])
            row = {"task_id": s["task_id"], "step": step, "website": s["website"],
                   "expressible": s["gold"]["expressible"],
                   "gold_kept": gold_survives(pruned, s["gold"]) if s["gold"]["expressible"] else None,
                   "actions_before": len(page["actions"]), "actions_after": len(pruned["actions"]),
                   "jev_tokens_est_before": est_before, "jev_tokens_est_after": est_after,
                   "jev_billed_est_before": metering.jev_billed_estimate(est_before),
                   "jev_billed_est_after": metering.jev_billed_estimate(est_after),
                   "aux_requests": sum(e["event"] == "http" and e["backend"] == "aux" for e in new),
                   "aux_input_tokens": sum((e.get("input_tokens_reported") or e.get("input_tokens_est", 0))
                                           for e in new if e["event"] == "http" and e["backend"] == "aux"),
                   "pruner_failed": any(e["event"] == "technique" and e.get("name") == "pruner_failed" for e in new),
                   "ms": ms}
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if (i + 1) % 25 == 0:
                print(f"[{i + 1}/{len(steps)}]", flush=True)
    rows = [json.loads(line) for line in steps_path.read_text().splitlines()]
    summary = summarize(rows)
    summary["manifest"] = manifest
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(markdown(summary))
    return summary


def summarize(rows):
    expressible = [r for r in rows if r["expressible"]]
    before = sum(r["jev_billed_est_before"] for r in rows)
    after = sum(r["jev_billed_est_after"] for r in rows)
    return {"steps": len(rows), "expressible_steps": len(expressible),
            "gold_kept": sum(r["gold_kept"] for r in expressible) / max(1, len(expressible)),
            "actions_kept": sum(r["actions_after"] for r in rows) / max(1, sum(r["actions_before"] for r in rows)),
            "jev_billed_est_per_step_before": before / max(1, len(rows)),
            "jev_billed_est_per_step_after": after / max(1, len(rows)),
            "jev_tokens_saved": 1 - after / before if before else 0.0,
            "aux_input_tokens_per_step": sum(r["aux_input_tokens"] for r in rows) / max(1, len(rows)),
            "pruner_failed": sum(r["pruner_failed"] for r in rows) / max(1, len(rows)),
            "median_ms": statistics.median(r["ms"] for r in rows) if rows else 0.0}


def markdown(s):
    m = s.get("manifest", {})
    return "\n".join([
        f"# Pruner check (no Jev calls): {m.get('technique')} {json.dumps(m.get('config', {}))}",
        f"Data: {m.get('data')} · {s['steps']} steps ({s['expressible_steps']} expressible) · "
        f"pruner model: {m.get('aux_model') if s['aux_input_tokens_per_step'] else 'none'}", "",
        "| Gold action kept | Actions kept | Est. Jev tokens/step before → after | Jev tokens saved "
        "| Pruner tokens/step | Pruner failures | Median pruner time |",
        "|---|---|---|---|---|---|---|",
        f"| {s['gold_kept']:.1%} | {s['actions_kept']:.1%} | {s['jev_billed_est_per_step_before']:,.0f} → "
        f"{s['jev_billed_est_per_step_after']:,.0f} | {s['jev_tokens_saved']:.1%} | "
        f"{s['aux_input_tokens_per_step']:,.0f} | {s['pruner_failed']:.1%} | {s['median_ms'] / 1000:.1f}s |", "",
        "Gold kept is over steps where the human's action is expressible at all. Jev tokens are estimated from the "
        "exact request body (upstream `choose`) with a fit on billed usage; confirm with `./jb compare`."])
