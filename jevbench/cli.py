"""jevbench command line. Run `./jevbench --help`."""

import argparse
import json
import sys
from pathlib import Path

from . import config, suites


def cmd_doctor(args):
    config.apply_browser_env()
    import urllib.request

    from . import browser, campaign, validate
    from .judge import COMMIT, HOME, default_model

    def reachable(url):
        try:
            with urllib.request.urlopen(url, timeout=3):
                return True
        except OSError:
            return False

    core = suites.load_suite("core")
    status = validate.validation_status(core)
    text_base = config.setting("TEXT_MODEL_BASE_URL") or ""
    om2w_cache = config.RUNTIME / "datasets" / "Online_Mind2Web.json"
    m2w = sorted(p.stem.replace(".shards", "") for p in (config.RUNTIME / "datasets" / "mind2web").glob("*.shards.json"))
    checks = [
        ("Agent", None),
        ("jev-ultrafast (pinned upstream)", (campaign.runner_revision() or {}).get("commit")),
        ("TYPESAFE_API_KEY (Jev)", "set" if config.setting("TYPESAFE_API_KEY") else "MISSING - needed for real runs"),
        ("TYPESAFE_MODEL", config.setting("TYPESAFE_MODEL", "jev-latest")),
        ("Text helper", f"{config.setting('TEXT_MODEL')} @ {text_base}"),
        ("Text helper reachable", reachable(text_base.rstrip("/")[:-3] + "/api/tags") if "127.0.0.1" in text_base
         else "remote (not checked)"),
        ("Benchmarks", None),
        ("HF_TOKEN (Online-Mind2Web gated data)", "set" if config.setting("HF_TOKEN") else "MISSING"),
        ("Online-Mind2Web tasks cached", om2w_cache.exists()),
        ("Mind2Web splits downloaded", ", ".join(m2w) or "none (./jb mind2web download --split test_task)"),
        ("OPENAI_API_KEY (WebJudge)", "set" if config.setting("OPENAI_API_KEY") else "MISSING"),
        ("Judge model / upstream commit", f"{default_model()} / {COMMIT[:10]}"),
        ("Judge environment installed", (HOME / ".ready").exists()),
        ("Infrastructure", None),
        ("Chrome (dedicated, CDP)", browser.chrome_version() or "not running (started on demand)"),
        ("Core smoke suite validated", (status or {}).get("all_ok", False)),
    ]
    for key, value in checks:
        print(f"\n{key}" if value is None else f"  {key:<40} {value}")
    if not config.setting("TYPESAFE_API_KEY"):
        print("\nNo Jev key yet: everything can still be exercised with --backend mock (free; not evidence).")


def cmd_up(args):
    config.apply_browser_env()
    from . import browser

    print("chrome:", browser.start_chrome(headless=not args.headed), browser.chrome_version())
    browser.ensure_daemon()
    print("browser-harness daemon: ready")
    print("text model:", browser.ensure_text_model())


def cmd_down(args):
    config.apply_browser_env()
    from . import browser

    for line in browser.stop_all():
        print(line)


def cmd_tasks(args):
    tasks = suites.select(suites.load_suite(args.suite, webarena_config=args.webarena_config, subset=args.subset),
                          split=args.split, apps=args.apps)
    if args.show:
        task = next((t for t in tasks if t["id"] == args.show), None)
        print(json.dumps(task, indent=1) if task else f"unknown task {args.show}")
        return
    for t in tasks:
        print(f"{t['id']:<38} {t['split']:<5} {t['generalization']:<16} {t.get('difficulty', ''):<7} {t['goal']}")
    print(f"\n{len(tasks)} tasks")


def cmd_validate(args):
    from . import validate
    from .sites.server import SiteServer

    tasks = suites.select(suites.load_suite("core"), split=args.split, ids=args.tasks, apps=args.apps)
    config.apply_browser_env()
    from . import browser

    browser.start_chrome(headless=not args.headed)
    server = SiteServer(config.sites_port()).start()
    try:
        rows = validate.validate_tasks(tasks, server.base_url, server.token)
    finally:
        server.stop()
    if len(tasks) == len(suites.load_suite("core")):
        path, record = validate.write_record(tasks, rows)
        print(f"\n{record['passed']}/{record['tasks']} tasks valid. Record: {path}")
    else:
        print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} valid (partial run; validate the full suite to record).")
    if not all(r["ok"] for r in rows):
        sys.exit(1)


def cmd_sites(args):
    """Serve the apps for manual exploration; prints a start URL for a task."""
    import time

    from . import sites as site_client
    from .sites.server import SiteServer

    server = SiteServer(config.sites_port()).start()
    tasks = suites.load_suite("core")
    chosen = [t for t in tasks if t["id"] == args.task] if args.task else [
        next(t for t in tasks if t["app"] == app) for app in ("shop", "mail", "travel", "tracker", "wiki")]
    for t in chosen:
        episode = f"manual-{t['id']}"
        site_client.reset_episode(server.base_url, server.token, episode, t["app"], t.get("variant"))
        print(f"{t['id']}: {server.base_url}/__start?ep={episode}&to={t['start_path']}\n    goal: {t['goal']}")
    print("Serving until Ctrl+C")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()


def cmd_judge(args):
    from .judge import judge_campaign
    from .report import write_report

    judge_campaign(Path(args.folder), model=args.model, workers=args.workers, rejudge=args.rejudge)
    write_report(Path(args.folder))


def cmd_label(args):
    from .judge import serve_labels

    serve_labels(Path(args.folder), n=args.n, seed=args.seed, port=args.port, labeler=args.labeler)


def cmd_agreement(args):
    from .judge import agreement

    result = agreement(Path(args.folder))
    print(json.dumps(result, indent=1) if result else "No human labels yet. Run ./jb label <campaign> first.")


def cmd_probe(args):
    from datetime import datetime, timezone

    from . import browser
    from .probe import probe

    config.apply_browser_env()
    tasks = suites.select(suites.load_suite(args.suite, subset=args.subset), ids=args.tasks, sample=args.sample)
    browser.start_chrome(headless=False) if not browser.chrome_version() else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = config.RESULTS / "probes" / f"{args.suite}-{args.subset}-{stamp}.json"
    record = probe(tasks, out)
    print(f"\n{record['counts']}  ->  {out}")


def cmd_mind2web(args):
    from . import mind2web

    if args.action == "download":
        for split in args.split:
            (mind2web.download_original if args.dataset == "original" else mind2web.download)(split)
        print("done")
    elif args.action == "eval":
        args.split = args.split[0]
        mind2web.run(args)
    elif args.action == "report":
        print(mind2web.rebuild_report(Path(args.out)).read_text())
    elif args.action == "export":
        n = mind2web.export(args.split[0], Path(args.out), n_tasks=args.tasks, k=args.k, seed=args.seed,
                            dataset=args.dataset)
        print(f"exported {n} steps -> {args.out}")


def cmd_prune_eval(args):
    from . import prune_eval

    prune_eval.run(args)


def cmd_compare(args):
    """The simple path: Mind2Web accuracy + Jev cost, technique(s) vs plain Jev, one command."""
    import copy as _copy
    from datetime import datetime

    from . import mind2web

    names = ["baseline"] + [t for t in args.techniques if t not in ("baseline", "jev_repeat")]
    if args.noise_floor:
        names.append("jev_repeat")
    if args.full:
        args.tasks = None
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    label = "-".join(n for n in names[1:] if n != "jev_repeat") or "baseline"
    root = Path(args.out or config.RESULTS / f"compare-{label}-{stamp}")
    splits = args.split
    for split in splits:
        if args.dataset == "original" and not mind2web._cache(split).exists():
            mind2web.download_original(split)
        elif args.dataset == "multimodal" and not (mind2web.DATA / f"{split}.shards.json").exists():
            mind2web.download(split)
    for split in splits:
        run_args = _copy.copy(args)
        run_args.split, run_args.techniques = split, names
        run_args.out = str(root / split) if len(splits) > 1 else str(root)
        mind2web.run(run_args)
    if len(splits) > 1:
        path = mind2web.combined_report(root, splits)
        print(path.read_text())
    print(f"Saved: {root}")


def cmd_run(args):
    from . import campaign

    campaign.run(args)


def cmd_report(args):
    from .report import write_report

    paths = write_report(Path(args.folder))
    print(Path(paths["markdown"]).read_text())
    print(f"HTML: {paths['html']}")


def cmd_replay(args):
    from . import replay

    replay.run(args)


def cmd_memory(args):
    from .techniques.memory_replay import build

    folders = sorted((Path(args.campaign) / "episodes").glob("*"))
    used, keys = build(folders, Path(args.out))
    print(f"Memory from {used} successful train-split episodes: {keys} states -> {args.out}")
    if used == 0:
        print("No successful TRAIN episodes found. Run a campaign with --split train first.")


def cmd_programs(args):
    from .techniques.workflow_programs import build

    folders = sorted((Path(args.campaign) / "episodes").glob("*"))
    used, skeletons = build(folders, Path(args.out))
    print(f"Programs from {used} successful train-split episodes: {skeletons} goal skeletons -> {args.out}")
    if used == 0:
        print("No successful TRAIN episodes found. Run a campaign with --split train first.")


def cmd_mock(args):
    import time

    from .mock import MockServer

    MockServer(config.mock_port()).start()
    print(f"Mock Jev + text model on http://127.0.0.1:{config.mock_port()} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


TECHNIQUE_TEMPLATE = '''"""{title}

Group: {group}. Hypothesis and success criteria live in experiments/{name}.md.
"""

from ..technique import Technique, act  # noqa: F401  (act() builds a Jev-free decision)


class {cls}(Technique):
    name = "{name}"
    version = "1"            # bump whenever behaviour changes; reports show it
    group = "{group}"        # "A" fewer calls, "B" cheaper calls, "planner"

    def on_episode_start(self, info):
        pass

    def decide(self, request, call_jev):
        # Group A: return act(action, source="{name}") without calling Jev when confident.
        # Group B: smaller = request.replace(); edit smaller.page / smaller.history; return call_jev(smaller)
        return call_jev(request)
'''

LOOP_TEMPLATE = '''"""{title}

Group: loop (owns the whole agent loop). Hypothesis and success criteria live in experiments/{name}.md.
Live campaigns only: ./jb run --suite core --techniques baseline {name} ...
"""

from ..technique import LoopTechnique, act, done  # noqa: F401


class {cls}(LoopTechnique):
    name = "{name}"
    version = "1"            # bump whenever behaviour changes; reports show it
    group = "loop"
    # requires = LoopTechnique.requires | {{"jev_options", "screenshot", "episode_store"}}   # opt in as needed

    def run_episode(self, env):
        # env.observe() -> request; env.jev(request) -> decision; env.execute(decision) -> what happened;
        # env.finish("done"|"blocked"). Budgets, safety and metering are enforced by the harness.
        while not env.done:
            env.execute(env.jev(env.observe()))
'''

CARD_TEMPLATE = """# Experiment card: {name}

Owner: 
Group: {group}  (A = fewer Jev calls, B = cheaper Jev calls, planner)
Technique: jevbench/techniques/{name}.py  (version 1)

Guide: docs/TECHNIQUES.md

## Idea
What the technique does and why it should save Jev calls or tokens.

## Hypothesis (write BEFORE running on a test split)
- Cost: reduces Jev calls/step by >= __% OR Jev input tokens/step by >= __%
- Accuracy: step SR non-inferior to baseline within __ points (default 5)
- Agreement with baseline: >= __% (plain Jev agrees with itself on about 92%)
- Group B: gold action kept in `./jb prune-eval` >= __%

## Development log (train split only)
| Version | Config | Command / folder | Result |
|---|---|---|---|

## Final run (frozen version)
   ./jb compare {name} --tasks 100 --noise-floor --out results/{name}-test_task-v1

## Results (paste report.md tables; link the run folder)

## Interpretation / failure analysis

## Decision: SUPPORTED / REJECTED / INCONCLUSIVE — next step
"""


def cmd_new(args):
    name = args.name
    if not name.isidentifier():
        raise SystemExit("Technique name must be a valid Python identifier, e.g. action_chunks")
    path = config.PACKAGE / "techniques" / f"{name}.py"
    card = config.ROOT / "experiments" / f"{name}.md"
    if path.exists() or card.exists():
        raise SystemExit(f"{path} or {card} already exists")
    cls = "".join(part.capitalize() for part in name.split("_"))
    template = LOOP_TEMPLATE if args.group == "loop" else TECHNIQUE_TEMPLATE
    path.write_text(template.format(title=name.replace("_", " ").title(), group=args.group, name=name, cls=cls))
    card.write_text(CARD_TEMPLATE.format(name=name, group=args.group))
    print(f"Created {path}\nCreated {card}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jevbench", description="Foresight's shared Jev overhead benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check keys, browser, runner pin and suite validation").set_defaults(fn=cmd_doctor)
    p = sub.add_parser("up", help="start the dedicated Chrome + browser daemon")
    p.add_argument("--headed", action="store_true", help="show the browser window")
    p.set_defaults(fn=cmd_up)
    sub.add_parser("down", help="stop the dedicated Chrome + daemon").set_defaults(fn=cmd_down)

    p = sub.add_parser("tasks", help="list tasks")
    p.add_argument("--suite", default="online_mind2web", choices=["online_mind2web", "webarena", "core"])
    p.add_argument("--subset", default="v1-100")
    p.add_argument("--webarena-config")
    p.add_argument("--split", default="all")
    p.add_argument("--apps", nargs="*")
    p.add_argument("--show", help="print one task in full (including its checker)")
    p.set_defaults(fn=cmd_tasks)

    p = sub.add_parser("validate", help="prove every task is solvable, non-trivial and deterministic")
    p.add_argument("--split", default="all")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--apps", nargs="*")
    p.add_argument("--headed", action="store_true")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("sites", help="serve the benchmark apps for manual exploration")
    p.add_argument("--task")
    p.set_defaults(fn=cmd_sites)

    p = sub.add_parser("run", help="run a campaign: techniques x tasks x trials")
    p.add_argument("--techniques", nargs="+", required=True,
                   help="names (built-in) or name=path/to/file.py:Class; must include baseline")
    p.add_argument("--config", nargs="*", help="name=path.json or name='{\"keep\": 20}'")
    p.add_argument("--suite", default="online_mind2web", choices=["online_mind2web", "webarena", "core"],
                   help="online_mind2web (default, live, judged), webarena (needs hosting), core (smoke test only)")
    p.add_argument("--subset", default="v1-100", help="online_mind2web: v1-100 (frozen team subset) or all")
    p.add_argument("--webarena-config")
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"],
                   help="core suite only; online_mind2web and webarena are evaluation-only")
    p.add_argument("--tasks", nargs="*", help="explicit task ids")
    p.add_argument("--apps", nargs="*")
    p.add_argument("--sample", type=int, help="stratified sample of N tasks (covers every template)")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--max-steps", type=int, help="action budget per episode (default: core 25, live 30)")
    p.add_argument("--max-decisions", type=int, help="decision budget (default 2x max-steps)")
    p.add_argument("--timeout", type=int, help="seconds per episode (default: core 240, live 600)")
    p.add_argument("--no-judge", action="store_true", help="live suites: skip WebJudge now (run ./jb judge later)")
    p.add_argument("--backend", default="jev", choices=config.BACKENDS)
    p.add_argument("--margin", type=float, default=0.05, help="non-inferiority margin on success (absolute)")
    p.add_argument("--max-jev-requests", type=int, help="hard cap on Jev requests for the whole campaign")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--screenshots", action="store_true")
    p.add_argument("--headed", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-unvalidated", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("compare", help="THE simple path: Mind2Web accuracy + Jev calls/tokens vs plain Jev")
    p.add_argument("techniques", nargs="*", help="technique names (baseline is always included)")
    p.add_argument("--tasks", type=int, default=30, help="tasks to sample (default 30; use 100+ for final numbers)")
    p.add_argument("--full", action="store_true", help="run the FULL split (required for external comparison)")
    p.add_argument("--dataset", default="original", choices=["original", "multimodal"],
                   help="original = the paper's test splits (external comparability); multimodal = SeeAct version")
    p.add_argument("--noise-floor", action="store_true",
                   help="also run plain Jev a second time: shows Jev's own run-to-run variation (+1 Jev call/step)")
    p.add_argument("--split", nargs="+", default=["test_task"],
                   choices=["test_task", "test_website", "test_domain", "train"],
                   help="one or more splits; for external comparison use all three test splits with --full")
    p.add_argument("--config", nargs="*")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--backend", default="jev", choices=config.BACKENDS)
    p.add_argument("--max-jev-requests", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue an interrupted run in the same --out")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("judge", help="[optional live benchmark] score live episodes with the official WebJudge")
    p.add_argument("folder")
    p.add_argument("--model", help="judge model (default JEVBENCH_JUDGE_MODEL or gpt-6-luna)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rejudge", action="store_true", help="re-judge everything (e.g. with another judge model)")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("label", help="blind human labelling page to validate the judge")
    p.add_argument("folder")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--port", type=int, default=8955)
    p.add_argument("--labeler", default="anonymous")
    p.set_defaults(fn=cmd_label)

    p = sub.add_parser("judge-agreement", help="judge vs human agreement, FPR/FNR")
    p.add_argument("folder")
    p.set_defaults(fn=cmd_agreement)

    p = sub.add_parser("probe", help="open live start pages (no model calls) to find blocked/down sites")
    p.add_argument("--suite", default="online_mind2web")
    p.add_argument("--subset", default="v1-100")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--sample", type=int)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("mind2web", help="Mind2Web offline benchmark: download | eval | export | report")
    p.add_argument("action", choices=["download", "eval", "export", "report"])
    p.add_argument("--split", nargs="+", default=["test_task"],
                   help="train | test_task | test_website | test_domain")
    p.add_argument("--techniques", nargs="+", default=["baseline"])
    p.add_argument("--config", nargs="*")
    p.add_argument("--tasks", type=int, help="number of tasks to sample (deterministic); omit for the full split")
    p.add_argument("--dataset", default="original", choices=["original", "multimodal"])
    p.add_argument("--k", type=int, default=50, help="candidates per step (MindAct top-K)")
    p.add_argument("--backend", default="jev", choices=config.BACKENDS)
    p.add_argument("--max-jev-requests", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_mind2web)

    p = sub.add_parser("report", help="regenerate a campaign report (no model calls)")
    p.add_argument("folder")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("replay", help="offline step-level agreement against recorded Jev decisions")
    p.add_argument("--source", required=True, help="campaign folder with recorded baseline episodes")
    p.add_argument("--technique", required=True)
    p.add_argument("--config")
    p.add_argument("--source-technique", default="baseline")
    p.add_argument("--split", choices=["train", "dev", "test"])
    p.add_argument("--jev", default="reference", choices=["reference", "live"])
    p.add_argument("--backend", default="jev", choices=config.BACKENDS)
    p.add_argument("--max-jev-requests", type=int)
    p.add_argument("--limit", type=int, help="max episodes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("memory", help="build retrieval memory from successful TRAIN episodes")
    p.add_argument("action", choices=["build"])
    p.add_argument("campaign")
    p.add_argument("--out", default=str(config.ROOT / "resources" / "memory.json"))
    p.set_defaults(fn=cmd_memory)

    p = sub.add_parser("programs", help="build workflow programs from successful TRAIN episodes")
    p.add_argument("action", choices=["build"])
    p.add_argument("campaign")
    p.add_argument("--out", default=str(config.ROOT / "resources" / "programs.json"))
    p.set_defaults(fn=cmd_programs)

    sub.add_parser("mock", help="run the free mock Jev/text server standalone").set_defaults(fn=cmd_mock)

    p = sub.add_parser("prune-eval", help="Group B pruner check without Jev calls: gold kept vs tokens saved")
    p.add_argument("--technique", required=True)
    p.add_argument("--config", help="inline JSON or path to a .json file")
    p.add_argument("--data", default="resources/mind2web/train.jsonl", help="output of ./jb mind2web export")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_prune_eval)

    p = sub.add_parser("new", help="scaffold a technique + experiment card")
    p.add_argument("name")
    p.add_argument("--group", default="A", choices=["A", "B", "planner", "loop"])
    p.set_defaults(fn=cmd_new)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
