import json

from jevbench import metering
from jevbench.technique import Context, DecisionRequest
from jevbench.techniques.prune_rules import PruneRules

OPTIONS = [{"id": f"o{n}", "kind": "select", "node": 12, "label": f"Guests → {n}", "value": str(n), "current_value": "1",
            "role": "combobox", "backend_node_id": "12"} for n in range(2, 9)]
PAGE = {"url": "https://airbnb", "title": "airbnb", "text": "x" * 4000, "actions": [
    {"id": "e1", "kind": "fill", "node": 10, "label": "Where", "value": "", "role": "textbox", "backend_node_id": "10"},
    {"id": "e3", "kind": "click", "node": 11, "label": "Gift cards", "value": "", "role": "link",
     "backend_node_id": "11"}, *OPTIONS]}


def sent_page(tmp_path, config):
    ctx = Context(config=config, recorder=metering.Recorder(tmp_path / "e.jsonl"), llm_impl=None,
                  resources=tmp_path, seed=0)
    request = DecisionRequest(page=json.loads(json.dumps(PAGE)), goal="stay in Paris for 5 guests", history=[], step=0)
    sent = {}
    PruneRules(ctx).decide(request, lambda req: sent.setdefault("page", req.page))
    return sent["page"]


def test_defaults_trim_only_dropdown_options(tmp_path):
    page = sent_page(tmp_path, {})
    ids = [a["id"] for a in page["actions"]]
    assert ids[:2] == ["e1", "e3"] and "o5" in ids and len(ids) == 2 + 3
    assert page["text"] == PAGE["text"]


def test_text_chars_cuts_page_text(tmp_path):
    assert len(sent_page(tmp_path, {"text_chars": 1500})["text"]) == 1500


def test_null_settings_send_the_page_unchanged(tmp_path):
    page = sent_page(tmp_path, {"options_kept": None, "text_chars": None})
    assert page["actions"] == PAGE["actions"] and page["text"] == PAGE["text"]
