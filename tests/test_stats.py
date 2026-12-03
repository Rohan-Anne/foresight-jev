from jevbench import stats


def rows(technique, per_task):
    out = []
    for task, outcomes in per_task.items():
        for i, (success, calls) in enumerate(outcomes):
            out.append({"task_id": task, "technique": technique, "trial": i, "success": success,
                        "jev_requests": calls, "jev_input_tokens_est": calls * 1000})
    return out


def test_pass_hat_k_matches_tau_bench_definition():
    assert stats.pass_hat_k(3, 3, 3) == 1
    assert stats.pass_hat_k(3, 2, 3) == 0
    assert abs(stats.pass_hat_k(4, 2, 2) - 1 / 6) < 1e-9
    assert abs(stats.pass_at_k(4, 2, 2) - 5 / 6) < 1e-9


def test_bootstrap_is_task_clustered_and_deterministic():
    per_task = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 1.0}
    one = stats.bootstrap_mean(per_task, seed=1)
    two = stats.bootstrap_mean(per_task, seed=1)
    assert one == two and one[0] == 0.75 and one[1] <= 0.75 <= one[2]


def test_paired_relative_and_verdicts():
    tasks = {f"t{i}": [(True, 10)] * 3 for i in range(25)}
    cheaper = {f"t{i}": [(True, 6)] * 3 for i in range(25)}
    base, tech = rows("baseline", tasks), rows("x", cheaper)
    calls = stats.paired(base, tech, "jev_requests", relative=True)
    assert abs(calls["estimate"] + 0.4) < 1e-9
    success = stats.paired(base, tech, "success")
    tokens = stats.paired(base, tech, "jev_input_tokens_est", relative=True)
    assert stats.verdict(success, calls, tokens, 0.05).startswith("SUPPORTED")


def test_cheaper_but_worse_is_not_supported():
    base = rows("baseline", {f"t{i}": [(True, 10)] * 3 for i in range(25)})
    worse = rows("x", {f"t{i}": [(i % 3 != 0, 5)] * 3 for i in range(25)})
    success = stats.paired(base, worse, "success")
    calls = stats.paired(base, worse, "jev_requests", relative=True)
    tokens = stats.paired(base, worse, "jev_input_tokens_est", relative=True)
    assert stats.verdict(success, calls, tokens, 0.05).startswith("REJECTED")


def test_same_cost_is_not_supported():
    base = rows("baseline", {f"t{i}": [(True, 10)] * 3 for i in range(25)})
    same = rows("x", {f"t{i}": [(True, 10)] * 3 for i in range(25)})
    v = stats.verdict(stats.paired(base, same, "success"), stats.paired(base, same, "jev_requests", relative=True),
                      stats.paired(base, same, "jev_input_tokens_est", relative=True), 0.05)
    assert v.startswith("NOT SUPPORTED")
