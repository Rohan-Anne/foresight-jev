"""A campaign = a set of techniques x tasks x trials, run under one frozen configuration.

* Every technique runs on the SAME tasks; order is shuffled within each trial block so time-of-day drift (Jev
  server load, model updates) hits all techniques equally. Baseline is always included.
* Warm-up episodes (one per technique) run first and are excluded from scoring.
* The manifest freezes everything that defines the measurement; `--resume` refuses to mix configurations.
* Completed episodes are never re-run (a failure is a result, not a retry opportunity).
"""

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import config, suites
from .technique import load_technique, technique_source_hash

IDENTITY_KEYS = ("harness_hash", "runner", "suite", "suite_hash", "task_ids", "techniques", "trials", "max_steps",
                 "max_decisions", "timeout", "backend", "models", "seed", "screenshots", "safety", "answer_step",
                 "subset")
LIVE_SUITES = {"online_mind2web"}
SUITE_DEFAULTS = {  # (max_steps, timeout seconds)
    "core": (25, 240),
    "online_mind2web": (30, 600),
    "webarena": (30, 600),
}


def runner_revision():
    try:
        dist = metadata.distribution("jev-ultrafast")
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        return {"version": dist.version, "commit": direct.get("vcs_info", {}).get("commit_id"),
                "url": direct.get("url")}
    except metadata.PackageNotFoundError:
        return None


def repo_commit():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=config.ROOT, text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def resources_hash(conf):
    paths = [config.ROOT / "resources" / v for v in conf.values()
             if isinstance(v, str) and (config.ROOT / "resources" / v).is_file()]
    return config.file_hash(paths) if paths else None


def parse_techniques(names, configs):
    out = []
    for item in names:
        name, _, spec = item.partition("=")
        spec = spec or name
        cls = load_technique(spec)
        conf = configs.get(name, {})
        out.append({"name": name, "spec": spec, "config": conf, "class_version": cls.version, "group": cls.group,
                    "requires": sorted(cls.requires),
                    "source_hash": technique_source_hash(spec), "resources_hash": resources_hash(conf)})
    if not any(t["spec"] == "baseline" for t in out):
        raise SystemExit("A campaign must include `baseline` so every technique has a same-time reference.")
    return out


def model_settings(backend):
    env = {**os.environ, **config.backend_env(backend)}
    return {"jev_model": env.get("TYPESAFE_MODEL", "jev-latest"), "jev_url": env.get("JEVBENCH_JEV_URL"),
            "text_model": env.get("TEXT_MODEL"), "text_url": env.get("TEXT_MODEL_BASE_URL"),
            "aux_model": config.setting("JEVBENCH_AUX_MODEL") or env.get("TEXT_MODEL"),
            "aux_url": config.setting("JEVBENCH_AUX_BASE_URL") or env.get("TEXT_MODEL_BASE_URL")}


def build_manifest(args, all_tasks, tasks, techniques):
    from . import validate

    return {
        "created": datetime.now(timezone.utc).isoformat(),
        "harness_hash": config.package_hash(),
        "repo": repo_commit(),
        "runner": runner_revision(),
        "browser_harness": metadata.version("browser-harness"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "suite": args.suite,
        "subset": getattr(args, "subset", None),
        "suite_hash": suites.suite_hash(all_tasks),
        "dataset_hash": (all_tasks[0].get("dataset_hash") if all_tasks else None),
        "safety": args.suite in LIVE_SUITES,
        "answer_step": any(t.get("answer_step") for t in tasks),
        "judge": ({"name": "WebJudge", "mode": "WebJudge_Online_Mind2Web_eval", "model": _judge_model(),
                   "upstream_commit": _judge_commit()} if args.suite in LIVE_SUITES else None),
        "validation": validate.validation_status(all_tasks, tasks) if args.suite == "core" else None,
        "split": args.split,
        "sample": args.sample,
        "task_ids": [t["id"] for t in tasks],
        "techniques": techniques,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "max_decisions": args.max_decisions or args.max_steps * 2,
        "timeout": args.timeout,
        "backend": args.backend,
        "models": model_settings(args.backend),
        "seed": args.seed,
        "screenshots": args.screenshots,
        "margin": args.margin,
        "max_jev_requests": args.max_jev_requests,
        "warmup": not args.no_warmup,
    }


def _judge_model():
    from .judge import default_model
    return default_model()


def _judge_commit():
    from .judge import COMMIT
    return COMMIT


def episode_id(task_id, technique, trial):
    return f"{task_id}__{technique}__t{trial}"


def preflight(args, all_tasks, tasks):
    problems = []
    if args.backend == "jev":
        if not config.setting("TYPESAFE_API_KEY"):
            problems.append("TYPESAFE_API_KEY is not set (.env). Use --backend mock to test plumbing for free.")
        if not config.setting("TEXT_MODEL_API_KEY"):
            problems.append("TEXT_MODEL_API_KEY is not set; TYPE_TEXT actions would fail.")
    if args.suite in LIVE_SUITES and not config.setting("OPENAI_API_KEY"):
        problems.append("OPENAI_API_KEY is not set: WebJudge cannot score live episodes (or pass --no-judge).")
    if args.suite == "core":
        from . import validate

        status = validate.validation_status(all_tasks, tasks)
        if status is None:
            problems.append("This suite version has not been validated. Run `jevbench validate` first "
                            "(or pass --allow-unvalidated for debugging).")
        elif status.get("stale"):
            problems.append("Harness code changed since the suite was validated. Re-run `./jb validate`.")
        elif not status["all_ok"]:
            problems.append(f"Tasks failed validation: {status['bad'][:5]}...")
    if args.allow_unvalidated:
        problems = [p for p in problems if "validat" not in p]
    if getattr(args, "no_judge", False):
        problems = [p for p in problems if "WebJudge" not in p]
    return problems


def start_infrastructure(backend, headless=True):
    config.apply_browser_env()
    from . import browser, sites
    from .mock import MockServer
    from .sites.server import SiteServer

    started = []
    site = SiteServer(config.sites_port()).start()
    started.append(site)
    if not sites.healthy(site.base_url):
        raise RuntimeError("benchmark sites did not start")
    if backend == "mock":
        started.append(MockServer(config.mock_port()).start())
    else:
        browser.ensure_text_model()
        from .answer import check_text_helper
        os.environ.update(config.backend_env(backend))
        config.check_backend(backend)
        check_text_helper()
    if not headless and browser.running_headless():
        print("Restarting the dedicated Chrome with a visible window (live websites often block headless browsers).")
        browser.stop_all()
    browser.start_chrome(headless=headless)
    browser.ensure_daemon()
    return site, started


def run_episode(out, spec, timeout, admin_token):
    folder = out / ("warmup" if spec.get("warmup") else "episodes") / spec["episode_id"]
    folder.mkdir(parents=True, exist_ok=True)
    spec["output"] = str(folder)
    spec_path = folder / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    env = {**os.environ, "PYTHONPATH": str(config.ROOT), "JEVBENCH_ADMIN_TOKEN": admin_token}
    started = time.perf_counter()
    try:
        proc = subprocess.run([sys.executable, "-m", "jevbench.worker", str(spec_path)], env=env, cwd=config.ROOT,
                              timeout=timeout + 90, capture_output=True, text=True)
        (folder / "worker.log").write_text(proc.stdout + proc.stderr)
        crashed = proc.returncode != 0
    except subprocess.TimeoutExpired as error:
        (folder / "worker.log").write_text(f"killed after {timeout + 90}s\n{error.stdout or ''}{error.stderr or ''}")
        crashed = True
    result_path = folder / "result.json"
    if crashed or not result_path.exists():
        task = spec["task"]
        result = {"episode_id": spec["episode_id"], "task_id": task["id"], "app": task["app"],
                  "template": task["template"], "split": task["split"], "generalization": task["generalization"],
                  "difficulty": task.get("difficulty"), "oracle_steps": task.get("oracle_steps"),
                  "technique": spec["technique"]["name"], "trial": spec["trial"], "warmup": spec.get("warmup", False),
                  "backend": spec["backend"], "success": False, "eval_status": "error", "stop_reason": "harness_crash",
                  "episode_ms": (time.perf_counter() - started) * 1000, "error": "worker crashed; see worker.log"}
        if result_path.exists():
            result = {**json.loads(result_path.read_text()), "stop_reason": "harness_crash"}
        result_path.write_text(json.dumps(result, indent=1))
    return json.loads(result_path.read_text())


def run(args):
    out = Path(args.out)
    all_tasks = suites.load_suite(args.suite, webarena_config=getattr(args, "webarena_config", None),
                                  subset=getattr(args, "subset", None))
    if args.suite in ("webarena", "online_mind2web") and args.split in ("dev", "train"):
        args.split = "test"  # these benchmarks are evaluation-only (develop on Mind2Web / dev data instead)
    default_steps, default_timeout = SUITE_DEFAULTS.get(args.suite, (25, 240))
    args.max_steps = args.max_steps or default_steps
    args.timeout = args.timeout or default_timeout
    live = args.suite in LIVE_SUITES
    tasks = suites.select(all_tasks, split=args.split, ids=args.tasks, apps=args.apps, sample=args.sample,
                          seed=args.seed)
    if not tasks:
        raise SystemExit("No tasks selected.")
    reset_needed = [t["id"] for t in tasks if t.get("require_reset")]
    if reset_needed:
        print(f"NOTE: {len(reset_needed)} WebArena tasks modify shared state (require_reset). Reset the deployment "
              "before each trial block or exclude them with --tasks.")
    configs = {}
    for item in args.config or []:
        name, _, value = item.partition("=")
        path = Path(value)
        configs[name] = json.loads(path.read_text() if path.suffix == ".json" and path.exists() else value)
    techniques = parse_techniques(args.techniques, configs)
    problems = preflight(args, all_tasks, tasks)
    if problems:
        raise SystemExit("Preflight failed:\n  - " + "\n  - ".join(problems))
    manifest = build_manifest(args, all_tasks, tasks, techniques)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        changed = [k for k in IDENTITY_KEYS if previous.get(k) != manifest.get(k)]
        if not args.resume:
            raise SystemExit(f"{out} already exists. Use a new --out, or --resume to continue the same campaign.")
        if changed:
            raise SystemExit(f"Refusing to resume: configuration changed ({', '.join(changed)}). Use a new --out.")
        manifest = previous
    out.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))

    site, started = start_infrastructure(args.backend, headless=not (args.headed or live))
    budget_file = out / "jev_requests.count"
    rng = random.Random(args.seed)
    plan = []
    if manifest["warmup"]:
        warm_task = (suites.select(all_tasks, split="dev") or sorted(tasks, key=lambda t: t["id"]))[0]
        plan += [(warm_task, t, 0, True) for t in techniques]
    for trial in range(1, args.trials + 1):
        block = [(task, t, trial, False) for task in tasks for t in techniques]
        rng.shuffle(block)
        plan += block
    total = sum(1 for p in plan if not p[3])
    print(f"Campaign {out}: {len(tasks)} tasks x {len(techniques)} techniques x {args.trials} trials = {total} "
          f"scored episodes (+{len(plan) - total} warm-up). Backend: {args.backend}.", flush=True)
    done = 0
    try:
        for task, tech, trial, warm in plan:
            eid = episode_id(task["id"], tech["name"], trial)
            folder = out / ("warmup" if warm else "episodes") / eid
            if (folder / "result.json").exists():
                done += not warm
                continue
            seed = int(hashlib.sha256(f"{args.seed}|{eid}".encode()).hexdigest()[:8], 16)
            spec = {"episode_id": eid, "task": task, "technique": tech, "trial": trial, "warmup": warm,
                    "backend": args.backend, "max_steps": args.max_steps,
                    "max_decisions": args.max_decisions or args.max_steps * 2, "timeout": args.timeout,
                    "seed": seed, "screenshots": args.screenshots,
                    "site": {"base_url": site.base_url} if task["suite"] == "core" else None,
                    "budget_file": str(budget_file), "max_jev_requests": args.max_jev_requests,
                    # Test-time memory: one folder per technique and trial, filled in the seeded episode order.
                    # Warm-up episodes get their own folder so they never seed the scored trials.
                    "store": str(out / ("warmup_stores" if warm else "stores") / tech["name"] / f"t{trial}")}
            result = run_episode(out, spec, args.timeout, site.token)
            done += not warm
            tag = "warm-up" if warm else f"{done}/{total}"
            print(f"[{tag}] {tech['name']:<18} {task['id']:<36} {'PASS' if result['success'] else 'fail':<4} "
                  f"stop={result.get('stop_reason')} jev={result.get('jev_requests')} "
                  f"tok~{result.get('jev_input_tokens_est')}", flush=True)
            if result.get("stop_reason") == "campaign_budget_exhausted":
                print("Jev request budget exhausted; stopping campaign (resume with a higher --max-jev-requests).")
                break
    finally:
        for server in started:
            server.stop()
    if live and not getattr(args, "no_judge", False):
        from .judge import judge_campaign

        try:
            judge_campaign(out)
        except SystemExit as error:
            print(f"Judging did not complete: {error}. Run `./jb judge {out}` later.")
    from .report import write_report

    paths = write_report(out)
    print(f"Report: {paths['html']}\nSummary: {paths['markdown']}")
