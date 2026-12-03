"""Extended technique contract: capabilities, Jev options, action plans, episode store, and LoopTechnique's Env.

The Env tests drive the UNMODIFIED upstream `jev_ultrafast.agent.Agent` executor with a fake in-memory browser.
"""

import pytest
from jev_ultrafast import agent as agent_module
from jev_ultrafast.browser import StalePage

from jevbench import metering
from jevbench.loop import BudgetExhausted, Env, PlanQueue
from jevbench.technique import (
    Context,
    DecisionRequest,
    InvalidDecision,
    LoopTechnique,
    Technique,
    UnsupportedTechnique,
    act,
    choose_with_options,
    done,
    load_technique,
    normalize_decision,
    plan,
    resolve_plan_step,
)

# ------------------------------------------------------------------ fakes
SEARCH = {"url": "https://shop/", "title": "Shop", "text": "Welcome", "actions": [
    {"id": "e1", "kind": "fill", "node": 1, "label": "Search", "role": "textbox", "value": ""},
    {"id": "e2", "kind": "click", "node": 2, "label": "Go", "role": "button"},
    {"id": "e3", "kind": "click", "node": 3, "label": "Delete account", "role": "button"}]}
RESULTS = {"url": "https://shop/results", "title": "Results", "text": "3 results", "actions": [
    {"id": "e1", "kind": "click", "node": 7, "label": "First result", "role": "link"},
    {"id": "e2", "kind": "click", "node": 8, "label": "Go", "role": "button"}]}


class FakeBrowser:
    """Minimal stand-in for jev_ultrafast.browser.Browser: Go navigates to RESULTS, everything else stays."""

    def __init__(self, url):
        self.current, self.version, self.acted = dict(SEARCH), 0, []

    def observe(self, screenshot=True):
        page = {**self.current, "fingerprint": f"{self.current['url']}#{self.version}"}
        if screenshot:
            page["screenshot"] = "AAAA"
        return page

    def fresh(self, page, action=None):
        return page["fingerprint"] == f"{self.current['url']}#{self.version}"

    def act(self, action, page, text=None):
        if not self.fresh(page):
            raise StalePage("stale")
        self.acted.append((action["label"], text))
        if action["label"] == "Go":
            self.current = dict(RESULTS)
        self.version += 1

    def close(self):
        pass


def ctx(tmp_path, capabilities=frozenset(), store=None, config=None):
    return Context(config=config or {}, recorder=metering.Recorder(tmp_path / "events.jsonl"),
                   llm_impl=lambda *a, **k: {}, resources=tmp_path, seed=0, capabilities=capabilities, store=store)


ALL = frozenset({"jev_options", "action_plans", "screenshot", "episode_store", "closed_loop", "loop"})


# ------------------------------------------------------------------ capabilities
class NeedsPlans(Technique):
    name = "needs_plans"
    requires = frozenset({"action_plans"})


def test_old_runners_refuse_techniques_that_need_new_capabilities(tmp_path):
    # Runners that predate capabilities (e.g. the Mind2Web runner) build Context without them.
    legacy = Context(config={}, recorder=metering.Recorder(tmp_path / "e.jsonl"), llm_impl=None,
                     resources=tmp_path, seed=0)
    assert Technique(legacy).ctx is legacy                     # plain techniques still run everywhere
    with pytest.raises(UnsupportedTechnique, match="action_plans"):
        NeedsPlans(legacy)
    assert NeedsPlans(ctx(tmp_path, ALL)).requires == {"action_plans"}


def test_unknown_capability_is_rejected(tmp_path):
    class Typo(Technique):
        requires = frozenset({"actoin_plans"})

    with pytest.raises(UnsupportedTechnique, match="unknown"):
        Typo(ctx(tmp_path, ALL))


def test_loop_technique_base_is_not_picked_as_the_module_technique(tmp_path):
    path = tmp_path / "mine.py"
    path.write_text("from jevbench.technique import LoopTechnique\n"
                    "class Mine(LoopTechnique):\n    name='mine'\n    def run_episode(self, env):\n        pass\n")
    cls = load_technique(f"{path}:Mine")
    assert issubclass(cls, LoopTechnique) and "loop" in cls.requires


# ------------------------------------------------------------------ Jev options
def test_choose_with_options_switches_model_only_for_that_call(monkeypatch):
    seen = []
    monkeypatch.setenv("TYPESAFE_MODEL", "jev-latest")
    monkeypatch.delenv("JEVBENCH_JEV_MODELS", raising=False)

    def fake_choose(page, goal, history):
        import os
        seen.append(os.environ["TYPESAFE_MODEL"])
        return {"choice": "e2"}

    request = DecisionRequest(page=SEARCH, goal="g", history=[], step=0)
    choose_with_options(fake_choose, request)
    choose_with_options(fake_choose, request, model="jev-mini")
    import os
    assert seen == ["jev-latest", "jev-mini"] and os.environ["TYPESAFE_MODEL"] == "jev-latest"


def test_jev_model_allowlist(monkeypatch):
    monkeypatch.setenv("JEVBENCH_JEV_MODELS", "jev-latest, jev-mini")
    request = DecisionRequest(page=SEARCH, goal="g", history=[], step=0)
    with pytest.raises(InvalidDecision, match="not allowed"):
        choose_with_options(lambda *a: {}, request, model="gpt-anything")
    assert choose_with_options(lambda *a: {"ok": 1}, request, model="jev-mini") == {"ok": 1}


# ------------------------------------------------------------------ action plans
def test_plan_steps_resolve_by_kind_label_role_and_reject_ambiguity():
    decision = plan([SEARCH["actions"][0], SEARCH["actions"][1]], source="chunker")
    assert decision["choice"] == "e1" and decision["plan"] == [{"kind": "click", "label": "Go", "role": "button"}]
    # "Go" exists on RESULTS under a different id and node: still resolves (ids are page-local).
    assert resolve_plan_step(decision["plan"][0], RESULTS)["id"] == "e2"
    twice = {**RESULTS, "actions": RESULTS["actions"] + [{"id": "e9", "kind": "click", "node": 9, "label": "Go",
                                                          "role": "button"}]}
    assert resolve_plan_step(decision["plan"][0], twice) is None


def test_plan_queue_runs_resolvable_steps_and_drops_the_rest(tmp_path):
    tech = NeedsPlans(ctx(tmp_path, ALL))
    queue = PlanQueue(tech, tech.ctx.recorder)
    first = normalize_decision(plan([SEARCH["actions"][0], SEARCH["actions"][1],
                                     {"kind": "click", "label": "Nowhere", "role": "link"},
                                     SEARCH["actions"][1]], source="chunker"), SEARCH)
    queue.take(first)
    assert "plan" not in first and len(queue.steps) == 3
    request = DecisionRequest(page=SEARCH, goal="g", history=[], step=1)
    second = queue.next(request, SEARCH)
    assert second["choice"] == "e2" and second["source"] == "chunker:plan" and second["planned"]
    assert queue.next(request, SEARCH) is None and queue.steps == []      # "Nowhere" unresolved -> plan dropped
    events = [e["event"] for e in tech.ctx.recorder.events()]
    assert events == ["plan", "plan_dropped"]


def test_plan_requires_declaration_and_technique_can_veto(tmp_path):
    plain = Technique(ctx(tmp_path, ALL))
    with pytest.raises(InvalidDecision, match="action_plans"):
        PlanQueue(plain, plain.ctx.recorder).take(
            normalize_decision(plan([SEARCH["actions"][0], SEARCH["actions"][1]], source="x"), SEARCH))

    class Vetoes(NeedsPlans):
        def continue_plan(self, step, action, request):
            return False

    tech = Vetoes(ctx(tmp_path, ALL))
    queue = PlanQueue(tech, tech.ctx.recorder)
    queue.take(normalize_decision(plan([SEARCH["actions"][0], SEARCH["actions"][1]], source="x"), SEARCH))
    assert queue.next(DecisionRequest(page=SEARCH, goal="g", history=[], step=1), SEARCH) is None
    with pytest.raises(InvalidDecision, match="DONE"):
        queue.take({**done(source="x"), "plan": [{"kind": "click", "label": "Go"}]})


# ------------------------------------------------------------------ episode store
def test_episode_store_is_exposed_on_context(tmp_path):
    class Remembers(Technique):
        name = "remembers"
        requires = frozenset({"episode_store"})

    store = tmp_path / "store"
    store.mkdir()
    tech = Remembers(ctx(tmp_path, ALL, store=store))
    (tech.ctx.store / "memory.json").write_text("{}")
    assert (store / "memory.json").exists()


# ------------------------------------------------------------------ LoopTechnique Env
def make_env(tmp_path, technique, *, max_steps=10, max_decisions=20, jev_choice="e2"):
    agent_module.Browser = FakeBrowser
    agent = agent_module.Agent("https://shop/", "Search for socks",
                               screenshots="screenshot" in technique.requires)
    recorded, jev_requests, typed = [], [], []

    def fake_choose(page, goal, history):
        jev_requests.append(page)
        return {"choice": jev_choice, "operation": "CLICK", "target": "2", "confidence": 0.9,
                "probabilities": {jev_choice: 0.9}, "model": "fake", "usage": {}, "latency_ms": 1, "raw_answers": {}}

    text_override = {}

    def fake_field_text(context):
        if "value" in text_override:
            value = text_override.pop("value")
        else:
            value = "helper-text"
        typed.append(value)
        return value, {"model": "fake", "latency_ms": 0, "usage": {}}

    agent_module.field_text = fake_field_text

    def guard(page):  # hide irreversible controls, like jevbench.safety on live sites
        return {**page, "actions": [a for a in page["actions"] if "Delete" not in a["label"]]}

    env = Env(agent=agent, goal="Search for socks", start_url="https://shop/", guard=guard, choose=fake_choose,
              record=lambda req, d, calls: recorded.append((d["choice"], d["source"], len(calls))),
              after_step=lambda: None, text_override=text_override, stale_error=StalePage, max_steps=max_steps,
              max_decisions=max_decisions, technique=technique, screenshots="screenshot" in technique.requires)
    return env, agent, recorded, jev_requests, typed


@pytest.fixture(autouse=True)
def restore_agent_module():
    browser, field_text = agent_module.Browser, agent_module.field_text
    yield
    agent_module.Browser, agent_module.field_text = browser, field_text


class Loop(LoopTechnique):
    name = "loop"


def test_env_runs_a_full_episode_through_jevs_executor(tmp_path):
    tech = Loop(ctx(tmp_path, ALL))
    env, agent, recorded, jev_requests, typed = make_env(tmp_path, tech)
    request = env.observe()
    assert [a["label"] for a in request.page["actions"]] == ["Search", "Go"]     # safety-filtered
    assert request.screenshot is None                                         # not requested
    fill = env.execute(act(request.action("e1"), source="loop"), text="wool socks")
    assert fill["executed"] and fill["kind"] == "fill" and fill["text"] == "wool socks" and typed == ["wool socks"]
    request = env.observe()
    decision = env.jev(request)
    result = env.execute(decision)
    assert result["action"] == "Go" and result["page_changed"] and result["url"] == "https://shop/results"
    env.observe()
    end = env.finish("done")
    assert end["status"] == "done" and env.done
    assert recorded == [("e1", "loop", 0), ("e2", "jev", 1), ("DONE", "loop", 0)]
    assert len(jev_requests) == 1 and len(agent.state["history"]) == 2
    with pytest.raises(InvalidDecision, match="ended"):
        env.execute(done(source="loop"))


def test_env_validates_against_the_real_page(tmp_path):
    tech = Loop(ctx(tmp_path, ALL))
    env, *_ = make_env(tmp_path, tech)
    env.observe()
    with pytest.raises(InvalidDecision):
        env.execute({"choice": "e3", "source": "loop"})        # hidden by safety: not on the real page
    with pytest.raises(InvalidDecision):
        env.execute({"choice": "e99", "source": "loop"})
    with pytest.raises(InvalidDecision, match="text="):
        env.execute(act(SEARCH["actions"][1], source="loop"), text="not a field")
    invented = env.observe().replace()
    invented.page["actions"].append({"id": "e42", "kind": "click", "node": 42, "label": "Fake"})
    with pytest.raises(InvalidDecision):
        env.jev(invented)
    with pytest.raises(InvalidDecision, match="jev_options"):
        env.jev(model="jev-mini")


def test_env_reports_stale_pages_without_acting(tmp_path):
    tech = Loop(ctx(tmp_path, ALL))
    env, agent, *_ = make_env(tmp_path, tech)
    env.observe()
    agent.browser.version += 1            # the page changes under us (e.g. a late-loading banner)
    result = env.execute(act(SEARCH["actions"][1], source="loop"))
    assert result == {"executed": False, "stale": True, "status": "ready"}
    assert agent.browser.acted == [] and agent.state["history"] == []
    assert env.execute(act(env.observe().action("e2"), source="loop"))["executed"]


def test_env_enforces_budgets(tmp_path):
    tech = Loop(ctx(tmp_path, ALL))
    env, *_ = make_env(tmp_path, tech, max_steps=1, max_decisions=5)
    env.execute(act(env.observe().action("e2"), source="loop"))
    with pytest.raises(BudgetExhausted) as error:
        env.execute(act(env.observe().action("e1"), source="loop"))
    assert error.value.reason == "action_budget" and env.done
    tech2 = Loop(ctx(tmp_path, ALL))
    env2, *_ = make_env(tmp_path, tech2, max_decisions=0)
    with pytest.raises(BudgetExhausted) as error:
        env2.execute(done(source="loop"))
    assert error.value.reason == "decision_budget"


def test_env_screenshot_only_when_required(tmp_path):
    class Sees(LoopTechnique):
        name = "sees"
        requires = LoopTechnique.requires | {"screenshot"}

    env, *_ = make_env(tmp_path, Sees(ctx(tmp_path, ALL)))
    assert env.observe().screenshot == "AAAA"
