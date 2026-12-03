import pytest

from jevbench.evaluate import PathError, apply_op, evaluate, matches, resolve, url_check

STATE = {"issues": [{"number": 1, "status": "open", "comments": []}, {"number": 2, "status": "closed"}],
         "cart": [{"sku": "A", "qty": 2}], "last_search": {"from": "BOS", "passengers": 2}}


class Page:
    def __init__(self, url="http://x/wiki/article/a?x=1", value="visible", error=False):
        self._url, self.value, self.error = url, value, error

    def url(self):
        return self._url

    def run(self, js):
        if self.error:
            raise RuntimeError("boom")
        return self.value

    def run_at(self, url, js):
        return self.value


def test_resolve_paths():
    assert resolve(STATE, "issues[number=2].status") == "closed"
    assert resolve(STATE, "cart[0].qty") == 2
    assert resolve(STATE, "cart[-1].sku") == "A"
    with pytest.raises(PathError):
        resolve(STATE, "issues[number=9].status")
    with pytest.raises(PathError):
        resolve(STATE, "missing")


def test_matching_is_normalized_but_strict_on_types():
    assert matches("Count me in for the hike.", "count me in  for the hike")
    assert not matches(2, 3)
    assert not matches(True, 1)          # booleans never equal ints
    assert matches({"a": 1, "b": "X"}, {"b": "x"})   # dict subset
    assert not matches([1, 2], [1])      # lists must match exactly


def test_ops():
    assert apply_op("contains", STATE["cart"], {"sku": "A", "qty": 2})
    assert not apply_op("contains", STATE["cart"], {"sku": "A", "qty": 1})
    assert apply_op("not_contains", STATE["cart"], {"sku": "B"})
    assert apply_op("count", STATE["issues"], {"where": {"status": "closed"}, "equals": 1})
    assert apply_op("length", STATE["cart"], 1)
    assert apply_op("includes_all", "<html>Hello World</html>", ["hello", "world"])


def test_url_ops():
    assert url_check("path_equals", "http://h/wiki/article/a?x=1#economy", "/wiki/article/a")
    assert url_check("webarena", "http://h/p?a=1&b=2", "http://h/p?a=1")
    assert not url_check("webarena", "http://h/p?a=2", "http://h/p?a=1")


def test_status_precedence():
    task = {"eval": {"checks": [{"type": "state", "path": "cart", "op": "length", "value": 1},
                                {"type": "page", "locator": "x", "op": "equals", "value": "visible"}]}}
    assert evaluate(task, state=STATE, page=Page())["status"] == "passed"
    # an evaluation error without any definite failure => unverified ("error"), never a pass
    assert evaluate(task, state=STATE, page=Page(error=True))["status"] == "error"
    # a definite failure dominates an error
    task["eval"]["checks"][0]["value"] = 5
    assert evaluate(task, state=STATE, page=Page(error=True))["status"] == "failed"
    unsupported = {"eval": {"checks": [{"type": "unsupported", "reason": "answer"}]}}
    assert evaluate(unsupported, state=STATE, page=Page())["status"] == "error"


def test_missing_state_path_fails_not_errors():
    task = {"eval": {"checks": [{"type": "state", "path": "orders[0]", "op": "subset", "value": {"a": 1}}]}}
    assert evaluate(task, state={"orders": []}, page=Page())["status"] == "failed"
