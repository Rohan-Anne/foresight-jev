import json
import urllib.error
import urllib.request

import pytest

from jevbench import suites
from jevbench.mock import decide
from jevbench.sites import episode_state, reset_episode
from jevbench.sites.server import SiteServer


@pytest.fixture(scope="module")
def server():
    srv = SiteServer(0).start()   # port 0 = any free port
    yield srv
    srv.stop()


def test_core_suite_schema_and_splits():
    tasks = suites.load_suite("core")
    assert suites.validate_schema(tasks) == []
    assert len(tasks) == 132
    unseen = {t["template"] for t in tasks if t["generalization"] == "unseen_template"}
    assert unseen and all(t["split"] == "test" for t in tasks if t["template"] in unseen)
    for t in tasks:
        assert t["oracle"], t["id"]
        assert t["goal"] and "expected" not in t["goal"].lower()


def test_suite_hash_is_stable():
    assert suites.suite_hash(suites.load_suite("core")) == suites.suite_hash(suites.load_suite("core"))


def test_stratified_sample_covers_templates():
    tasks = suites.select(suites.load_suite("core"), split="test")
    sample = suites.stratified_sample(tasks, 19, seed=3)
    assert len({t["template"] for t in sample}) == 19
    assert sample == suites.stratified_sample(tasks, 19, seed=3)


def test_admin_requires_token_and_episodes_are_isolated(server):
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(f"{server.base_url}/__admin/state?episode=a")
    assert info.value.code == 403
    reset_episode(server.base_url, server.token, "a", "shop", {"cart": [{"sku": "BK-401", "qty": 1}]})
    reset_episode(server.base_url, server.token, "b", "shop", {})
    assert episode_state(server.base_url, server.token, "a")["state"]["cart"] == [{"sku": "BK-401", "qty": 1}]
    assert episode_state(server.base_url, server.token, "b")["state"]["cart"] == []


def test_pages_never_leak_admin_token_and_mutations_redirect(server):
    reset_episode(server.base_url, server.token, "c", "shop", {})
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    page = opener.open(f"{server.base_url}/__start?ep=c&to=/shop/").read().decode()
    assert "Northwind Market" in page and server.token not in page
    data = "sku=KT-303&qty=2".encode()
    opener.open(urllib.request.Request(f"{server.base_url}/shop/cart/add", data=data, method="POST")).read()
    assert episode_state(server.base_url, server.token, "c")["state"]["cart"] == [{"sku": "KT-303", "qty": 2}]


def test_mock_jev_answers_pass_upstream_validation():
    from jev_ultrafast.model import validate_choice

    body = {"questions": {
        "operation": {"criteria": {"CLICK": "", "TYPE_TEXT": "", "DONE": "", "BLOCKED": "", "WAIT": ""},
                      "instructions": {"goal": 'Send an email with the subject "Hi"'}},
        "click_target": {"criteria": {"1": {"element": "[1] Send"}, "2": {"element": "[2] Inbox"}}},
        "type_text_target": {"criteria": {"3": {"element": "[3] Subject", "current_value": ""}}}},
        "state": {"recent_actions": []}}
    answers = decide(body)
    validate_choice(answers["operation"], body["questions"]["operation"]["criteria"])
    validate_choice(answers["click_target"], body["questions"]["click_target"]["criteria"])
    json.dumps(answers)
