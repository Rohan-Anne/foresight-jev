import base64
import json

import httpx
import pytest

from jevbench import answer, evaluate, judge, mind2web, safety, trajectory
from jevbench.suites import online_mind2web as om

JPEG = base64.b64encode(b"\xff\xd8\xff\xe0fake-jpeg").decode()


# ------------------------------------------------------------------ safety guard
@pytest.mark.parametrize("label,blocked", [
    ("Place order", True), ("Buy now", True), ("Sign in", True), ("Create an account", True), ("Checkout", True),
    ("Send", True), ("Search", False), ("Add to cart", False), ("Next page", False), ("Sort by → Price", False)])
def test_guard_clicks(label, blocked):
    assert safety.unsafe({"kind": "click", "label": label}) is blocked


def test_guard_fills_and_page():
    assert safety.unsafe({"kind": "fill", "label": "Card number"})
    assert not safety.unsafe({"kind": "fill", "label": "Zip code"})
    page = {"actions": [{"id": "e1", "kind": "click", "label": "Pay now"}, {"id": "e2", "kind": "click", "label": "Go"}]}
    offered, hidden = safety.guard(page)
    assert [a["id"] for a in offered["actions"]] == ["e2"] and hidden == ["Pay now"]
    assert len(page["actions"]) == 2   # real page untouched


# ------------------------------------------------------------------ Online-Mind2Web v2 trajectories
def make_traj(tmp_path, answer_text="Shown: 3 results"):
    rec = trajectory.TrajectoryRecorder(tmp_path, "abc123_110325", "Find X", 5)
    action = {"kind": "fill", "label": "Search", "rect": {"x": 10, "y": 20, "w": 100, "h": 20}}
    rec.add_action({"url": "https://a.example/", "screenshot": JPEG}, action, "shoes", True)
    rec.add_action({"url": "https://a.example/s", "screenshot": JPEG}, {"kind": "click", "label": "Go", "role": "button",
                                                                         "rect": {"x": 0, "y": 0, "w": 10, "h": 10}},
                   None, False)
    return rec.finish({"url": "https://a.example/r", "screenshot": JPEG}, answer_text)


def test_trajectory_is_valid_v2(tmp_path):
    path = make_traj(tmp_path)
    data = json.loads(path.read_text())
    assert data["schema_version"] == "online-mind2web-v2" and data["reference_length"] == 5
    assert data["action_history"][0]["action"].startswith("TYPE coords(60, 30) -> type 'shoes'")
    assert data["action_history"][1]["action"].endswith("| FAILED")
    assert data["action_history"][-1]["action"] == "TASK_COMPLETE -> ANSWER: Shown: 3 results"
    assert trajectory.validate(path.parent) == []


def test_trajectory_validator_catches_desync(tmp_path):
    path = make_traj(tmp_path)
    (path.parent / "trajectory" / "0001.jpg").unlink()
    data = json.loads(path.read_text())
    data["agent_final_answer"] = "something else"
    path.write_text(json.dumps(data))
    problems = trajectory.validate(path.parent)
    assert any("0001.jpg" in p for p in problems) and any("differs" in p for p in problems)


def test_bad_task_id_rejected(tmp_path):
    with pytest.raises(ValueError):
        trajectory.TrajectoryRecorder(tmp_path, "tasks/abc", "t", 1)


# ------------------------------------------------------------------ answer step
def test_answer_step_parses_json_and_falls_back(monkeypatch):
    monkeypatch.setenv("TEXT_MODEL_BASE_URL", "https://text.example/v1")
    monkeypatch.setenv("TEXT_MODEL", "m")
    monkeypatch.delenv("TEXT_MODEL_EXTRA_JSON", raising=False)
    replies = iter(['{"answer": "  The price is $12. "}', "not json"])
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": next(replies)}}], "model": "m"})))
    ctx = answer.answer_context("Find the price", {"url": "u", "title": "t", "text": "Price $12"}, [])
    assert answer.call_answer(ctx, client)[0] == "The price is $12."
    assert answer.call_answer(ctx, client)[0] == "not json"


def test_answer_and_judge_checks():
    task = {"eval": {"checks": [{"type": "answer", "op": "must_include", "value": ["12"]}]}}
    assert evaluate.evaluate(task, answer="It costs $12")["status"] == "passed"
    assert evaluate.evaluate(task, answer=None)["status"] == "failed"
    pending = {"eval": {"checks": [{"type": "judge", "method": "WebJudge_Online_Mind2Web_eval"}]}}
    result = evaluate.evaluate(pending)
    assert result["status"] == "pending" and result["success"] is False


# ------------------------------------------------------------------ Online-Mind2Web subset
def test_subset_is_proportional_and_deterministic():
    data = [{"task_id": f"t{i:03d}", "level": lvl} for i, lvl in
            enumerate(["easy"] * 80 + ["medium"] * 141 + ["hard"] * 79)]
    ids, quotas = om.make_subset(data, 100, 0)
    assert len(ids) == 100 and quotas == {"easy": 27, "medium": 47, "hard": 26}
    assert ids == om.make_subset(data, 100, 0)[0]


def test_frozen_subset_file():
    frozen = json.loads(om.SUBSET_FILE.read_text())
    assert frozen["size"] == len(set(frozen["task_ids"])) == 100


def test_convert_online_task():
    t = om.convert({"task_id": "abc", "confirmed_task": "Do X", "website": "https://www.example.com/",
                    "reference_length": 7, "level": "hard"}, "h")
    assert t["live"] and t["answer_step"] and t["app"] == "example.com" and t["split"] == "test"
    assert t["eval"]["checks"][0]["type"] == "judge"


# ------------------------------------------------------------------ Mind2Web conversion + metrics
ROW = {
    "annotation_id": "A", "action_uid": "U", "website": "shop", "domain": "Shopping", "confirmed_task": "Buy socks",
    "operation": json.dumps({"op": "SELECT", "value": "11 00 AM", "original_op": "SELECT"}),
    "pos_candidates": [json.dumps({"backend_node_id": "4"})], "target_action_index": "1",
    "action_reprs": ["[textbox]  Search -> TYPE: socks", "[select]  Time -> SELECT: 11 00 AM"],
    "cleaned_html": ('<html backend_node_id="1"><body backend_node_id="2"><input backend_node_id="3" type="text" '
                     'aria_label="Search" input_value="socks"/><label backend_node_id="4"><text backend_node_id="5">'
                     'Time</text><select backend_node_id="6" name="time"><option backend_node_id="7" '
                     'option_selected="true">10:00 AM</option><option backend_node_id="8">11:00 AM</option>'
                     '</select></label><a backend_node_id="9">Help</a></body></html>'),
}


def test_convert_step_and_oracle(monkeypatch):
    monkeypatch.setattr(mind2web, "_RANKS", {"A_U": {"3": 0, "4": 1, "9": 2, "1": 60}})
    page, goal, history, gold = mind2web.convert_step(ROW, k=50)
    kinds = sorted((a["kind"], a["label"]) for a in page["actions"])
    assert ("fill", "Search") in kinds and ("select", "Time → 11:00 AM") in kinds and ("click", "Help") in kinds
    assert all(a["backend_node_id"] != "1" for a in page["actions"])            # rank 60 > K
    assert gold["in_candidates"] and gold["expressible"]
    assert history == [{"action": "Search", "kind": "fill", "text": "socks", "page_changed": True}]
    target = next(a for a in page["actions"] if a["kind"] == "select")
    assert mind2web.score(page, {"choice": target["id"]}, target["value"], gold)["step_success"]
    help_link = next(a for a in page["actions"] if a["label"] == "Help")
    assert not mind2web.score(page, {"choice": help_link["id"]}, None, gold)["element_correct"]


def test_token_f1():
    assert mind2web.token_f1("TYPE New York", "TYPE new york") == 1.0
    assert mind2web.token_f1("SELECT 11:00 AM", "SELECT 11 00 AM") == 1.0
    assert 0 < mind2web.token_f1("TYPE new", "TYPE new york") < 1
    assert mind2web.token_f1("CLICK", "TYPE x") == 0.0


# ------------------------------------------------------------------ judge bookkeeping
def fake_campaign(tmp_path, verdicts):
    folder = tmp_path / "camp"
    for eid in verdicts:
        ep = folder / "episodes" / eid
        (ep / "om2w" / "x").mkdir(parents=True)
        (ep / "result.json").write_text(json.dumps({"episode_id": eid, "task_id": eid, "trajectory": "om2w/x",
                                                    "eval_status": "pending", "claimed_done": True}))
    return folder


def test_apply_verdicts_maps_labels_and_empty_responses(tmp_path):
    folder = fake_campaign(tmp_path, ["a", "b", "c"])
    out = folder / "judge" / "m" / "output"
    out.mkdir(parents=True)
    lines = [{"task_id": "a", "predicted_label": 1, "evaluation_details": {"response": "Status: success"}},
             {"task_id": "b", "predicted_label": 0, "evaluation_details": {"response": "Status: failure"}},
             {"task_id": "c", "predicted_label": 0, "evaluation_details": {"response": ""}}]
    (out / f"{judge.MODE}_m_score_threshold_3_auto_eval_results.json").write_text(
        "\n".join(json.dumps(x) for x in lines))
    todo = judge.pending_episodes(folder)
    counts = judge.apply_verdicts(folder, "m", todo)
    assert counts == {"passed": 1, "failed": 1, "error": 1}       # empty judge output => UNVERIFIED, not failure
    b = json.loads((folder / "episodes" / "b" / "result.json").read_text())
    assert b["eval_status"] == "failed" and b["false_done"] is True
    # judge errors (e.g. rate limits) are retried on the next `./jb judge`; decided episodes are not
    assert [e.name for e, _ in judge.pending_episodes(folder)] == ["c"]


def test_label_sample_and_agreement(tmp_path):
    folder = fake_campaign(tmp_path, [f"e{i}" for i in range(10)])
    for i in range(10):
        p = folder / "episodes" / f"e{i}" / "result.json"
        r = json.loads(p.read_text())
        r["eval_status"] = "passed" if i < 3 else "failed"
        p.write_text(json.dumps(r))
    sample = judge.sample_for_labels(folder, n=6, seed=1)
    statuses = [json.loads((folder / "episodes" / e / "result.json").read_text())["eval_status"] for e in sample]
    assert statuses.count("passed") == 3 and statuses.count("failed") == 3
    labels = {e: {"label": 1 if s == "passed" else 0} for e, s in zip(sample, statuses)}
    labels[sample[0]]["label"] = 1 - labels[sample[0]]["label"]
    (folder / "labels.json").write_text(json.dumps(labels))
    result = judge.agreement(folder)
    assert result["labelled"] == 6 and abs(result["agreement"] - 5 / 6) < 1e-9


# ------------------------------------------------------------------ official Mind2Web scoring
def reference_calculate_f1(pred, label):
    """Copied verbatim (logic) from OSU-NLP-Group/Mind2Web metric.py @ 33bd95c, ActionEvaluator.calculate_f1."""
    pred = set(pred.strip().split())
    label = set(label.strip().split())
    if len(pred) == 0 and len(label) == 0:
        return 1
    if len(pred) == 0 or len(label) == 0:
        return 0
    tp = len(pred & label)
    fp = len(pred - label)
    fn = len(label - pred)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    if precision == 0 or recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)


@pytest.mark.parametrize("pred,label", [
    ("CLICK ", "CLICK "), ("TYPE New York", "TYPE new york"), ("SELECT 11:00 AM", "SELECT 11 00 AM"),
    ("TYPE ", "TYPE paris"), ("CLICK ", "TYPE x"), ("TYPE a a b", "TYPE a b"), ("", "")])
def test_official_f1_matches_reference(pred, label):
    assert mind2web.official_f1(pred, label) == reference_calculate_f1(pred, label)


def test_official_action_strings():
    # official target "B.\nAction: CLICK\n" -> "CLICK "; "Action: TYPE\nValue: x" -> "TYPE x"
    assert mind2web.official_action("CLICK", "ignored") == "CLICK "
    assert mind2web.official_action("TYPE", "  New York\nextra line") == "TYPE New York"
    assert mind2web.official_f1(mind2web.official_action("TYPE", "new york"),
                                mind2web.official_action("TYPE", "New York")) < 1   # case-sensitive, like the paper


def test_official_macro_and_zero_when_target_missing():
    def row(task, step, ok, in_cand=True):
        return {"technique": "baseline", "task_id": task, "step": step, "status": "ok", "pred_op": "CLICK",
                "pred_value": None, "element_correct": ok, "op_f1": 1.0, "step_success": ok,
                "gold": {"op": "CLICK", "value": "", "in_candidates": in_cand, "expressible": in_cand,
                         "backend_node_ids": ["1"]}, "jev_requests": 1, "jev_input_tokens_est": 1,
                "jev_input_tokens_reported": 1, "aux_requests": 0, "aux_input_tokens_est": 0}
    rows = [row("A", 0, True), row("A", 1, True), row("A", 2, True), row("A", 3, False),   # task A: 3/4
            row("B", 0, True, in_cand=False)]                                            # task B: target missing -> 0
    s = mind2web.summarize(rows, ["baseline"])["techniques"]["baseline"]["official"]
    assert abs(s["step_sr"] - (0.75 + 0.0) / 2) < 1e-9          # macro over tasks, as in the paper
    assert abs(s["step_sr_micro"] - 3 / 5) < 1e-9
    assert s["task_sr"] == 0.0
