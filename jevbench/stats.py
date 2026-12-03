"""Statistics used in reports.

* Uncertainty is computed by bootstrap over TASKS (trials of the same task are correlated, so resampling
  episodes would overstate confidence). Deterministic for a seed.
* pass@k / pass^k use the unbiased combinatorial estimators (pass^k as in tau-bench): with n trials and c
  successes on a task, pass@k = 1 - C(n-c,k)/C(n,k), pass^k = C(c,k)/C(n,k); averaged over tasks.
* Paired comparison: technique vs baseline on the SAME tasks; per-task differences, bootstrap CI and a sign-flip
  permutation p-value. A non-inferiority margin (pre-registered in the experiment card) turns this into a verdict.
"""

import math
import random
from collections import defaultdict


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def by_task(rows, field):
    groups = defaultdict(list)
    for r in rows:
        value = r.get(field)
        groups[r["task_id"]].append(float(value) if isinstance(value, (bool, int, float)) else None)
    return {t: [v for v in vs if v is not None] for t, vs in groups.items()}


def task_means(rows, field):
    return {t: sum(vs) / len(vs) for t, vs in by_task(rows, field).items() if vs}


def bootstrap_mean(per_task: dict, *, iterations=2000, seed=0, alpha=0.05):
    tasks = sorted(per_task)
    if not tasks:
        return None, None, None
    point = sum(per_task[t] for t in tasks) / len(tasks)
    if len(tasks) == 1:
        return point, None, None
    rng = random.Random(seed)
    draws = []
    for _ in range(iterations):
        sample = [per_task[rng.choice(tasks)] for _ in tasks]
        draws.append(sum(sample) / len(sample))
    return point, percentile(draws, alpha / 2), percentile(draws, 1 - alpha / 2)


def pass_hat_k(n, c, k):
    return math.comb(c, k) / math.comb(n, k) if n >= k else None


def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k) if n >= k else None


def pass_k_summary(rows, k):
    per = by_task(rows, "success")
    hats = [pass_hat_k(len(v), int(sum(v)), k) for v in per.values() if len(v) >= k]
    ats = [pass_at_k(len(v), int(sum(v)), k) for v in per.values() if len(v) >= k]
    return {"k": k, "pass_hat_k": mean(hats), "pass_at_k": mean(ats), "tasks": len(hats)}


def paired(base_rows, tech_rows, field, *, relative=False, iterations=2000, seed=0):
    """Mean over shared tasks of (technique - baseline). relative=True gives the ratio of means - 1."""
    b, t = task_means(base_rows, field), task_means(tech_rows, field)
    shared = sorted(set(b) & set(t))
    if not shared:
        return {"tasks": 0, "estimate": None, "ci": [None, None], "p_value": None}

    def stat(tasks):
        if relative:
            denominator = sum(b[x] for x in tasks)
            return (sum(t[x] for x in tasks) / denominator - 1) if denominator else None
        return sum(t[x] - b[x] for x in tasks) / len(tasks)

    estimate = stat(shared)
    rng = random.Random(seed)
    draws = [d for d in (stat([rng.choice(shared) for _ in shared]) for _ in range(iterations)) if d is not None]
    ci = [percentile(draws, 0.025), percentile(draws, 0.975)] if len(shared) > 1 else [None, None]
    diffs = [t[x] - b[x] for x in shared]
    observed = abs(sum(diffs))
    extreme = sum(1 for _ in range(iterations)
                  if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12)
    return {"tasks": len(shared), "estimate": estimate, "ci": ci, "p_value": (extreme + 1) / (iterations + 1)}


def verdict(success_diff, calls_rel, tokens_rel, margin):
    """Pre-registered decision rule.
    NON-INFERIOR: lower CI bound of success difference >= -margin.
    CHEAPER: upper CI bound of relative Jev calls OR Jev input tokens < 0 (a real reduction).
    """
    lo = success_diff["ci"][0]
    if lo is None:
        return "insufficient data (need >=2 shared tasks)"
    non_inferior = lo >= -margin
    hi_calls, hi_tokens = calls_rel["ci"][1], tokens_rel["ci"][1]
    cheaper = (hi_calls is not None and hi_calls < 0) or (hi_tokens is not None and hi_tokens < 0)
    if non_inferior and cheaper:
        return "SUPPORTED: cheaper and non-inferior"
    if success_diff["ci"][1] is not None and success_diff["ci"][1] < -margin:
        return "REJECTED: success is worse than the margin"
    if non_inferior and not cheaper:
        return "NOT SUPPORTED: no demonstrated cost reduction"
    return "INCONCLUSIVE: success could be worse than the margin (add tasks/trials)"
