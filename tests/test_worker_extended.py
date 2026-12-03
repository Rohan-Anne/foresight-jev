"""End-to-end worker episodes for the extended contract (decide path with plans; LoopTechnique path).

Runs `jevbench.worker.run` in-process with the unmodified Jev Agent, a fake in-memory browser, and fake Jev/text
models. No Chrome, no network, no API keys.
"""

import json
import os
import sys

import pytest
from jev_ultrafast import agent as agent_module
from jev_ultrafast import model as jev_model
from test_loop import FakeBrowser

from jevbench import browser as jbrowser
from jevbench import evaluate as jevaluate
from jevbench import metering, worker

TECHNIQUES = '''
from jevbench.technique import LoopTechnique, Technique, act, plan


class Chunker(Technique):
    name = "chunker"
    requires = frozenset({"action_plans", "episode_store"})

    def decide(self, request, call_jev):
        if request.step == 0:   # type into Search, then (queued) click Go, without asking Jev
            return plan([request.action("e1"), request.action("e2")], source="chunker")
        (self.ctx.store / "seen.txt").write_text(request.page["title"])
        return call_jev(request)

    def fill_text(self, context, call_text):
        return "wool socks", {"model": "chunker", "latency_ms": 0, "usage": {}}


class Looper(LoopTechnique):
    name = "looper"
    requires = LoopTechnique.requires | {"jev_options"}

    def run_episode(self, env):
        env.execute(act(env.observe().action("e1"), source="looper"), text="wool socks")
        env.execute(env.jev(env.observe(), model="jev-mini"))
        env.observe()
        env.finish("done")
'''


@pytest.fixture
def harness(tmp_path, monkeypatch):
    saved_env = dict(os.environ)
    jev_requests = []

    def fake_choose(page, goal, history):
        jev_requests.append({"model": os.environ.get("TYPESAFE_MODEL"), "title": page["title"]})
        choice = "DONE" if page["title"] == "Results" else "e2"
        return {"choice": choice, "operation": "DONE" if choice == "DONE" else "CLICK", "target": None,
                "confidence": 0.9, "probabilities": {choice: 0.9}, "model": "fake", "usage": {}, "latency_ms": 1,
                "raw_answers": {}, "request": {"page": page["title"]}}

    monkeypatch.setattr(jev_model, "choose", fake_choose)
    monkeypatch.setattr(jev_model, "field_text", lambda c: ("helper", {"model": "h", "latency_ms": 0, "usage": {}}))
    monkeypatch.setattr(agent_module, "choose", agent_module.choose)
    monkeypatch.setattr(agent_module, "field_text", agent_module.field_text)
    monkeypatch.setattr(agent_module, "Browser", agent_module.Browser)
    monkeypatch.setattr(agent_module, "MAX_STEPS", agent_module.MAX_STEPS)
    monkeypatch.setattr(jbrowser, "isolated_browser_class", lambda cookies=None: FakeBrowser)
    monkeypatch.setattr(jbrowser, "EvalPage", lambda b: None)
    monkeypatch.setattr(jevaluate, "evaluate",
                        lambda task, **k: {"status": "passed", "success": True, "checks": []})
    monkeypatch.setattr(metering, "guard_sockets", lambda endpoints: None)
    module = tmp_path / "my_techniques.py"
    module.write_text(TECHNIQUES)
    monkeypatch.syspath_prepend(str(tmp_path))

    def run(cls_name, store=True):
        out = tmp_path / cls_name
        spec = {"episode_id": cls_name, "output": str(out), "backend": "mock", "seed": 0, "trial": 1,
                "technique": {"name": cls_name.lower(), "spec": f"{module}:{cls_name}", "config": {}},
                "task": {"id": "t1", "suite": "core", "app": "shop", "template": "search", "split": "test",
                         "generalization": "seen", "goal": "Search for wool socks", "start_url": "https://shop/"},
                "max_steps": 10, "max_decisions": 20, "timeout": 60,
                "store": str(tmp_path / "stores" / cls_name) if store else None}
        (tmp_path / f"{cls_name}.json").write_text(json.dumps(spec))
        result = worker.run(str(tmp_path / f"{cls_name}.json"))
        steps = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
        return result, steps

    yield run, jev_requests
    os.environ.clear()
    os.environ.update(saved_env)
    sys.modules.pop("jevbench_user_my_techniques", None)


def test_worker_executes_plans_without_calling_jev(harness, tmp_path):
    run, jev_requests = harness
    result, steps = run("Chunker")
    assert result["error"] is None and result["stop_reason"] == "done"
    assert [s["decision"]["source"] for s in steps] == ["chunker", "chunker:plan", "jev"]
    assert [s["decision"]["planned"] for s in steps] == [None, True, None]
    assert result["planned_decisions"] == 1 and result["actions"] == 2
    assert jev_requests == [{"model": "mock-jev", "title": "Results"}]        # only the final DONE asked Jev
    assert (tmp_path / "stores" / "Chunker" / "seen.txt").read_text() == "Results"
    assert result["technique_requires"] == ["action_plans", "episode_store"]


def test_worker_without_store_refuses_store_techniques(harness):
    run, _ = harness
    with pytest.raises(Exception, match="episode_store"):
        run("Chunker", store=False)


def test_worker_runs_loop_techniques(harness):
    run, jev_requests = harness
    result, steps = run("Looper")
    assert result["error"] is None and result["stop_reason"] == "done", result
    assert [s["decision"]["choice"] for s in steps] == ["e1", "e2", "DONE"]
    assert [len(s["jev_calls"]) for s in steps] == [0, 1, 0]
    assert steps[1]["jev_calls"][0]["model_option"] == "jev-mini"
    assert jev_requests == [{"model": "jev-mini", "title": "Shop"}]
    assert result["jev_requests"] == 0     # fake Jev bypasses HTTP here; real runs are metered at the transport


@pytest.fixture
def builtin(harness, tmp_path):
    """Run a BUILT-IN technique by name through the same fake episode."""
    run, jev_requests = harness

    def go(name, choices=None):
        if choices is not None:     # scripted Jev: title -> choice
            def scripted(page, goal, history):
                jev_requests.append({"model": os.environ.get("TYPESAFE_MODEL"), "title": page["title"]})
                choice = choices[page["title"]] if len(history) < 3 else "DONE"
                op = {"e1": "TYPE_TEXT", "DONE": "DONE"}.get(choice, "CLICK")   # scripts only use these
                return {"choice": choice, "operation": op, "target": None, "confidence": 0.8,
                        "probabilities": {choice: 0.8}, "model": "fake", "usage": {}, "latency_ms": 1,
                        "raw_answers": {}, "request": {}}
            jev_model.choose = scripted
        out = tmp_path / name
        spec = {"episode_id": name, "output": str(out), "backend": "mock", "seed": 0, "trial": 1,
                "technique": {"name": name, "spec": name, "config": {}},
                "task": {"id": "t1", "suite": "core", "app": "shop", "template": "search", "split": "test",
                         "generalization": "seen", "goal": "Search for wool socks", "start_url": "https://shop/"},
                "max_steps": 10, "max_decisions": 20, "timeout": 60, "store": str(tmp_path / "stores" / name)}
        (tmp_path / f"{name}.json").write_text(json.dumps(spec))
        result = worker.run(str(tmp_path / f"{name}.json"))
        steps = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
        return result, steps

    return go, jev_requests


def test_loop_baseline_matches_baseline(builtin):
    go, jev_requests = builtin
    base, base_steps = go("baseline")
    loop, loop_steps = go("loop_baseline")
    assert base["stop_reason"] == loop["stop_reason"] == "done"
    assert [s["decision"]["choice"] for s in base_steps] == [s["decision"]["choice"] for s in loop_steps]
    assert [len(s["jev_calls"]) for s in base_steps] == [len(s["jev_calls"]) for s in loop_steps]


def test_fill_and_submit_saves_the_follow_up_jev_call(builtin):
    go, jev_requests = builtin
    result, steps = go("fill_and_submit", choices={"Shop": "e1", "Results": "DONE"})
    assert result["error"] is None and result["stop_reason"] == "done", result
    assert [(s["decision"]["choice"], s["decision"]["source"]) for s in steps] == [
        ("e1", "jev"), ("e2", "jev:plan"), ("DONE", "jev")]
    assert [r["title"] for r in jev_requests] == ["Shop", "Results"]      # 2 Jev calls for 3 decisions


def test_new_templates_load(tmp_path):
    from jevbench.cli import LOOP_TEMPLATE, TECHNIQUE_TEMPLATE
    from jevbench.technique import LoopTechnique, Technique, load_technique

    for group, template, base in (("A", TECHNIQUE_TEMPLATE, Technique), ("loop", LOOP_TEMPLATE, LoopTechnique)):
        path = tmp_path / f"t_{group}.py"
        source = template.format(title="X", group=group, name=f"t_{group}", cls="Thing")
        path.write_text(source.replace("from ..technique", "from jevbench.technique"))
        assert issubclass(load_technique(f"{path}:Thing"), base)
