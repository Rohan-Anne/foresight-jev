import random

from jevbench.technique import DecisionRequest, load_technique, validate_request
from jevbench.techniques.prune_probe import apply_probe


def page():
    actions = [{"id": f"e{i}", "kind": "click", "label": f"Link number {i} with a long label", "role": "link",
                "node": i} for i in range(1, 41)]
    actions.append({"id": "e41", "kind": "fill", "label": "Search", "role": "textbox", "node": 41, "value": ""})
    actions.append({"id": "scroll_down", "kind": "scroll", "label": "Scroll down"})
    return {"url": "https://example.test/", "title": "t", "text": "x" * 5000, "actions": actions}


def request():
    return DecisionRequest(page=page(), goal="g", history=[], step=0, task_goal="g")


def test_every_probe_is_a_valid_group_b_request():
    real = page()
    for cfg in ({"drop": 0.3}, {"drop": 0.9}, {"text": "empty"}, {"text": 1500}, {"label_chars": 20},
                {"shuffle": True}, {"drop": 0.5, "text": 100, "label_chars": 5, "shuffle": True}):
        smaller, _ = apply_probe(request(), cfg, random.Random(0))
        validate_request(smaller, real)                    # never invents actions or changes kind/node
        assert any(a["id"] == "scroll_down" for a in smaller.page["actions"])   # controls are never dropped


def test_probes_change_only_what_they_say():
    r = request()
    smaller, change = apply_probe(r, {"text": "empty"}, random.Random(0))
    assert smaller.page["text"] == "" and smaller.page["actions"] == r.page["actions"]
    assert r.page["text"] == "x" * 5000                   # the original request is untouched
    smaller, _ = apply_probe(r, {"text": 1500}, random.Random(0))
    assert len(smaller.page["text"]) == 1500
    smaller, _ = apply_probe(r, {"label_chars": 20}, random.Random(0))
    assert all(len(a["label"]) <= 20 for a in smaller.page["actions"])
    smaller, change = apply_probe(r, {"drop": 0.5}, random.Random(0))
    assert 10 < change["after"]["actions"] < 35
    smaller, _ = apply_probe(r, {"shuffle": True}, random.Random(0))
    assert sorted(a["id"] for a in smaller.page["actions"]) == sorted(a["id"] for a in r.page["actions"])


def test_variants_load_by_spec():
    for name in ("Drop30", "Drop60", "TextEmpty", "Text1500", "Labels20", "Shuffle"):
        cls = load_technique(f"jevbench.techniques.prune_probe_variants:{name}")
        assert cls.group == "B" and cls.defaults
    assert load_technique("prune_probe").name == "prune_probe"
