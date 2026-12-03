import json

from jevbench.suites import validate_schema
from jevbench.suites.webarena import load

SITES = {"__SHOPPING__": "http://localhost:7770", "__GITLAB__": "http://localhost:8023"}


def write(folder, task_id, eval_block, **extra):
    raw = {"sites": ["shopping"], "task_id": task_id, "require_login": False, "storage_state": None,
           "start_url": "__SHOPPING__", "intent": f"task {task_id}", "intent_template_id": 7, "require_reset": False,
           "eval": eval_block, **extra}
    (folder / f"{task_id}.json").write_text(json.dumps(raw))


def test_conversion_and_unsupported_filtering(tmp_path):
    configs = tmp_path / "config_files"
    configs.mkdir()
    write(configs, 0, {"eval_types": ["url_match"], "reference_url": "__SHOPPING__/checkout/cart", "program_html": []})
    write(configs, 1, {"eval_types": ["program_html"], "reference_url": "", "program_html": [
        {"url": "last", "locator": "", "required_contents": {"must_include": ["Thank you"]}},
        {"url": "__GITLAB__/x", "locator": "document.title", "required_contents": {"exact_match": "X"}}]})
    write(configs, 2, {"eval_types": ["string_match"], "reference_answers": {"exact_match": "42"}})
    write(configs, 4, {"eval_types": ["string_match"], "reference_answers": {"fuzzy_match": ["about 42"]}})
    write(configs, 3, {"eval_types": ["program_html"], "program_html": [
        {"url": "last", "locator": "func:shopping_get_latest_order_url()", "required_contents": {"must_include": []}}]})
    cfg = tmp_path / "webarena.json"
    cfg.write_text(json.dumps({"config_dir": str(configs), "sites": SITES}))
    tasks = load(cfg)
    assert [t["id"] for t in tasks] == ["webarena.0", "webarena.1", "webarena.2"]
    assert tasks[2]["eval"]["checks"] == [{"type": "answer", "op": "exact_match", "value": "42"}]
    assert tasks[0]["eval"]["checks"][0] == {"type": "url", "op": "webarena",
                                             "value": "http://localhost:7770/checkout/cart"}
    page_checks = tasks[1]["eval"]["checks"]
    assert page_checks[0]["locator"] == "document.documentElement.outerHTML"
    assert page_checks[1]["url"] == "http://localhost:8023/x"
    assert tasks[0]["start_url"] == "http://localhost:7770"
    assert validate_schema(tasks) == []
    cfg.write_text(json.dumps({"config_dir": str(configs), "sites": SITES, "include_unsupported": True}))
    assert len(load(cfg)) == 5
