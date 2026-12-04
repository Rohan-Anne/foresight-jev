"""Campaign report: summary.json, episodes.csv, report.md (paste into experiment cards) and report.html.

Headline metrics are fixed for everyone:
  ACCURACY  - task success (state-checked), with task-bootstrap 95% CI; pass^k reliability; step agreement
              comes from `jevbench replay`.
  COST      - Jev requests and Jev input tokens per episode and per success; plus every other model the
              technique adds (text helper, auxiliary models, local models). Failures and retries are included.
"""

import csv
import html
import json
from collections import Counter
from pathlib import Path

from . import config, metering, stats

COST_FIELDS = ["jev_requests", "jev_input_tokens_est", "jev_input_tokens_reported", "jev_input_tokens_billed_est",
               "text_requests",
               "text_input_tokens_est", "aux_requests", "aux_input_tokens_est", "local_model_calls", "local_model_ms",
               "model_wait_ms", "episode_ms"]


def load_rows(folder: Path):
    rows = []
    for path in sorted((folder / "episodes").glob("*/result.json")):
        row = json.loads(path.read_text())
        metering.backfill_billed_estimate(row)
        rows.append(row)
    return rows


def _price(name):
    value = config.setting(f"JEVBENCH_PRICE_{name}_INPUT_PER_M")
    return float(value) if value else None


def technique_summary(rows, trials, seed=0):
    n = len(rows)
    per_task_success = stats.task_means(rows, "success")
    success, lo, hi = stats.bootstrap_mean(per_task_success, seed=seed)
    successes = sum(1 for r in rows if r["success"])
    for r in rows:
        r["total_input_tokens_est"] = sum(r.get(f"{b}_input_tokens_est") or 0 for b in ("jev", "text", "aux"))
        r["jev_free_decisions"] = sum(v for k, v in (r.get("decisions_by_source") or {}).items() if k != "jev")
        r["strict_success"] = bool(r["success"] and r.get("claimed_done"))
        r["step_ratio"] = (r["actions"] / r["oracle_steps"]) if r["success"] and r.get("oracle_steps") else None
    out = {
        "episodes": n, "tasks": len(per_task_success), "successes": successes,
        "jev_token_field": metering.jev_token_field(rows),
        "success_rate": success, "success_ci": [lo, hi],
        "strict_success_rate": stats.mean([r["strict_success"] for r in rows]),
        "unverified": sum(1 for r in rows if r.get("eval_status") == "error"),
        "false_done_rate": (sum(1 for r in rows if r.get("false_done"))
                            / max(1, sum(1 for r in rows if r.get("claimed_done")))),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in rows)),
        "pass_k": stats.pass_k_summary(rows, trials) if trials > 1 else None,
        "step_ratio_vs_oracle": stats.mean([r["step_ratio"] for r in rows]),
        "jev_free_decision_share": (sum(r["jev_free_decisions"] for r in rows)
                                    / max(1, sum(r.get("decisions") or 0 for r in rows))),
        "jev_models": sorted({m for r in rows for m in (r.get("jev_models_reported") or [])}),
    }
    for field in COST_FIELDS + ["total_input_tokens_est"]:
        values = [r.get(field) for r in rows]
        if field == "jev_input_tokens_reported" and any(v is None for v in values):
            out[field] = {"mean": None, "note": "provider did not report usage for every request"}
            continue
        point, clo, chi = stats.bootstrap_mean(stats.task_means(rows, field), seed=seed)
        total = sum(v or 0 for v in values)
        out[field] = {"mean": point, "ci": [clo, chi], "total": total,
                      "per_success": (total / successes) if successes else None}
    out["episode_ms"]["median"] = stats.percentile([r.get("episode_ms") for r in rows], 0.5)
    out["episode_ms"]["p95"] = stats.percentile([r.get("episode_ms") for r in rows], 0.95)
    prices = {"jev": _price("JEV"), "text": _price("TEXT"), "aux": _price("AUX")}
    if any(prices.values()):
        dollars = sum((r.get(f"{b}_input_tokens_reported") or r.get(f"{b}_input_tokens_est") or 0) * (p or 0) / 1e6
                      for r in rows for b, p in prices.items())
        out["usd_total_est"] = dollars
        out["usd_per_success_est"] = dollars / successes if successes else None
    return out


def comparisons(by_tech, margin, seed=0):
    base = by_tech.get("baseline")
    out = {}
    if not base:
        return out
    for name, rows in by_tech.items():
        if name == "baseline":
            continue
        for r in base + rows:
            metering.backfill_billed_estimate(r)
        token_field = metering.jev_token_field(base + rows)
        success = stats.paired(base, rows, "success", seed=seed)
        calls = stats.paired(base, rows, "jev_requests", relative=True, seed=seed)
        tokens = stats.paired(base, rows, token_field, relative=True, seed=seed)
        out[name] = {
            "success_diff": success, "jev_requests_rel": calls, "jev_tokens_rel": tokens,
            "jev_tokens_field": token_field,
            "total_tokens_rel": stats.paired(base, rows, "total_input_tokens_est", relative=True, seed=seed),
            "latency_rel": stats.paired(base, rows, "episode_ms", relative=True, seed=seed),
            "verdict": (("PRELIMINARY (fewer than 20 shared tasks): " if success["tasks"] < 20 else "")
                        + stats.verdict(success, calls, tokens, margin)),
        }
    return out


def breakdown(by_tech, key):
    out = {}
    for name, rows in by_tech.items():
        groups = {}
        for r in rows:
            groups.setdefault(r.get(key), []).append(r)
        out[name] = {str(g): {"episodes": len(rs), "success_rate": stats.mean([x["success"] for x in rs]),
                              "jev_requests": stats.mean([x.get("jev_requests") for x in rs]),
                              "jev_input_tokens_est": stats.mean([x.get("jev_input_tokens_est") for x in rs])}
                     for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    return out


def warnings(manifest, rows, summaries):
    w = []
    if manifest.get("backend") in config.BACKEND_WARNINGS:
        w.append(config.BACKEND_WARNINGS[manifest["backend"]])
    models = sorted({m for s in summaries.values() for m in s["jev_models"]})
    if len(models) > 1:
        w.append(f"Jev reported multiple model versions during this campaign: {models}. Comparisons may be confounded.")
    if (manifest.get("repo") or {}).get("dirty"):
        w.append("The harness repository had uncommitted changes when this campaign started.")
    validation = manifest.get("validation")
    if manifest.get("suite") == "core" and (not validation or not validation.get("all_ok")):
        w.append("Task suite was not fully validated for this version (jevbench validate).")
    pending = sum(1 for r in rows if r.get("eval_status") == "pending")
    if pending:
        w.append(f"{pending} episodes are awaiting the official judge (counted as failures until judged). "
                 "Run ./jb judge <campaign>.")
    if manifest.get("judge") and not summary_agreement(manifest):
        w.append("The judge has not been validated against human labels for this campaign (./jb label, ~50 episodes).")
    unverified = sum(1 for r in rows if r.get("eval_status") == "error")
    if unverified:
        w.append(f"{unverified} episodes could not be evaluated (UNVERIFIED). They count as failures in success rates.")
    tasks = len({r["task_id"] for r in rows})
    if tasks < 30:
        w.append(f"Only {tasks} tasks: confidence intervals will be wide. Use the full test split for claims.")
    if manifest.get("trials", 1) < 3:
        w.append("Fewer than 3 trials per task: reliability (pass^k) and run-to-run variance are not measured.")
    if metering.jev_token_field(rows) != "jev_input_tokens_reported":
        w.append("The backend did not report a real Jev bill on every request; token comparisons use the Jev billing "
                 "estimate from request size.")
    return w


def summary_agreement(manifest):
    return manifest.get("_agreement")


def write_report(folder: Path):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = load_rows(folder)
    judge_info = None
    if manifest.get("judge"):
        from .judge import agreement, judge_usage

        judge_info = {**manifest["judge"], "cost": judge_usage(folder), "agreement": agreement(folder)}
        manifest["_agreement"] = judge_info["agreement"]
    margin = manifest.get("margin", 0.05)
    by_tech = {}
    for r in rows:
        by_tech.setdefault(r["technique"], []).append(r)
    order = ["baseline"] + sorted(k for k in by_tech if k != "baseline")
    by_tech = {k: by_tech[k] for k in order if k in by_tech}
    summaries = {k: technique_summary(v, manifest.get("trials", 1)) for k, v in by_tech.items()}
    summary = {
        "manifest": manifest, "summaries": summaries, "comparisons": comparisons(by_tech, margin),
        "by_app": breakdown(by_tech, "app"), "by_generalization": breakdown(by_tech, "generalization"),
        "by_difficulty": breakdown(by_tech, "difficulty"), "warnings": warnings(manifest, rows, summaries),
        "judge": judge_info,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    fields = sorted({k for r in rows for k in r if not isinstance(r.get(k), (dict, list))})
    with (folder / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "report.md").write_text(markdown(summary))
    (folder / "report.html").write_text(render_html(summary, folder))
    return {"json": folder / "summary.json", "markdown": folder / "report.md", "html": folder / "report.html"}


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def num(x, digits=1):
    return "—" if x is None else f"{x:,.{digits}f}"


def ci(pair, fmt=pct):
    return "" if not pair or pair[0] is None else f" [{fmt(pair[0])}, {fmt(pair[1])}]"


def signed_pct(x):
    return "—" if x is None else f"{100 * x:+.1f}%"


def header_lines(summary):
    m = summary["manifest"]
    title = f"Campaign summary ({m['suite']}, split={m['split']}, backend={m['backend']})"
    info = (f"Tasks: {len(m['task_ids'])} · Trials: {m['trials']} · Max steps: {m['max_steps']} · "
            f"Jev model: {m['models']['jev_model']} · Runner: {((m.get('runner') or {}).get('commit') or '?')[:10]} · "
            f"Harness: {m['harness_hash']} · Suite: {m['suite_hash']}")
    return title, info


def main_table(summary):
    head = ["Technique", "Success [95% CI]", "pass^k", "Jev calls / ep", "Jev input tokens / ep",
            "Jev calls / success", "Text-helper calls / ep", "Aux model calls (tokens) / ep", "Local model calls / ep",
            "Jev-free decisions", "Median s"]
    rows = []
    for name, s in summary["summaries"].items():
        tok = s[s.get("jev_token_field", "jev_input_tokens_reported")].get("mean")
        tok = tok if tok is not None else s["jev_input_tokens_billed_est"]["mean"]
        pk = s["pass_k"]["pass_hat_k"] if s["pass_k"] else None
        aux = f"{num(s['aux_requests']['mean'])} ({num(s['aux_input_tokens_est']['mean'], 0)})"
        rows.append([name, pct(s["success_rate"]) + ci(s["success_ci"]), pct(pk), num(s["jev_requests"]["mean"]),
                     num(tok, 0), num(s["jev_requests"]["per_success"]), num(s["text_requests"]["mean"]), aux,
                     num(s["local_model_calls"]["mean"]), pct(s["jev_free_decision_share"]),
                     num((s["episode_ms"].get("median") or 0) / 1000)])
    return head, rows


def comparison_table(summary):
    head = ["Technique", "Δ success [95% CI]", "Δ Jev calls [95% CI]", "Δ Jev input tokens [95% CI]",
            "Δ all input tokens", "p (success)", "Verdict"]
    rows = []
    for name, c in summary["comparisons"].items():
        rows.append([name, signed_pct(c["success_diff"]["estimate"]) + ci(c["success_diff"]["ci"], signed_pct),
                     signed_pct(c["jev_requests_rel"]["estimate"]) + ci(c["jev_requests_rel"]["ci"], signed_pct),
                     signed_pct(c["jev_tokens_rel"]["estimate"]) + ci(c["jev_tokens_rel"]["ci"], signed_pct),
                     signed_pct(c["total_tokens_rel"]["estimate"]),
                     num(c["success_diff"]["p_value"], 3), c["verdict"]])
    return head, rows


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def markdown(summary):
    m = summary["manifest"]
    title, info = header_lines(summary)
    lines = [f"# {title}", ""] + [f"> WARNING: {w}" for w in summary["warnings"]] + ["", info, ""]
    lines += md_table(*main_table(summary))
    if summary["comparisons"]:
        lines += ["", f"## Paired vs baseline (non-inferiority margin {pct(m.get('margin', 0.05))})", ""]
        lines += md_table(*comparison_table(summary))
    lines += judge_lines(summary.get("judge"))
    return "\n".join(lines) + "\n"


def judge_lines(j):
    if not j:
        return []
    out = ["", "## Outcome judge", "",
           f"WebJudge ({j['mode']}), model `{j['model']}`, upstream commit {j['upstream_commit'][:10]}. "
           f"Judge cost (evaluation overhead, not charged to techniques): {j['cost']['calls']} calls, "
           f"{j['cost']['input_tokens']:,} input tokens."]
    a = j.get("agreement")
    if a:
        out.append(f"Human validation on {a['labelled']} labelled episodes: agreement {pct(a['agreement'])}"
                   f"{ci(a['agreement_ci'])}, false-positive rate {pct(a['false_positive_rate'])}, "
                   f"false-negative rate {pct(a['false_negative_rate'])}.")
    else:
        out.append("Not yet validated against human labels (run ./jb label <campaign>).")
    return out


def svg_scatter(points, xlabel, title):
    """points: [(name, x, y, ylo, yhi)]"""
    width, height, pad = 520, 320, 52
    xs = [p[1] for p in points if p[1] is not None]
    if not xs:
        return ""
    xmax = max(xs) * 1.15 or 1
    colors = ["#1f3a5f", "#d1495b", "#00798c", "#edae49", "#66a182", "#8e6c8a", "#30638e"]

    def sx(x):
        return pad + (x / xmax) * (width - 2 * pad)

    def sy(y):
        return height - pad - y * (height - 2 * pad)

    parts = [f'<svg width="{width}" height="{height}" role="img" aria-label="{html.escape(title)}">',
             f'<text x="{width / 2}" y="18" text-anchor="middle" font-weight="600">{html.escape(title)}</text>',
             f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#999"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#999"/>',
             f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle">{html.escape(xlabel)} (lower is cheaper)</text>',
             f'<text x="14" y="{height / 2}" transform="rotate(-90 14 {height / 2})" text-anchor="middle">Task success</text>']
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text x="{pad - 6}" y="{sy(tick) + 4}" text-anchor="end" font-size="11">{int(tick * 100)}%</text>')
    for i, (name, x, y, lo, hi) in enumerate(points):
        if x is None or y is None:
            continue
        c = colors[i % len(colors)]
        if lo is not None:
            parts.append(f'<line x1="{sx(x)}" y1="{sy(lo)}" x2="{sx(x)}" y2="{sy(hi)}" stroke="{c}" stroke-width="2"/>')
        parts.append(f'<circle cx="{sx(x)}" cy="{sy(y)}" r="6" fill="{c}"/>'
                     f'<text x="{sx(x) + 9}" y="{sy(y) + (-8 if i % 2 == 0 else 18)}" font-size="12" '
                     f'fill="{c}">{html.escape(name)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_html(summary, folder):
    s = summary["summaries"]
    calls = [(n, v["jev_requests"]["mean"], v["success_rate"], *v["success_ci"]) for n, v in s.items()]
    tokens = [(n, v["jev_input_tokens_est"]["mean"], v["success_rate"], *v["success_ci"]) for n, v in s.items()]

    def html_table(head, rows):
        th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><tr>{th}</tr>{body}</table>"

    title, info = header_lines(summary)
    top = (f"<h1>{html.escape(title)}</h1>" + "".join(f'<p class="warn">⚠️ {html.escape(w)}</p>'
                                                      for w in summary["warnings"])
           + f"<p>{html.escape(info)}</p>" + html_table(*main_table(summary)))
    if summary["comparisons"]:
        margin = summary["manifest"].get("margin", 0.05)
        top += (f"<h2>Paired vs baseline (non-inferiority margin {pct(margin)})</h2>"
                + html_table(*comparison_table(summary)))
    judge_md = judge_lines(summary.get("judge"))
    if judge_md:
        top += "<h2>Outcome judge</h2>" + "".join(f"<p>{html.escape(x)}</p>" for x in judge_md[3:])

    def breakdown_table(title, data):
        groups = sorted({g for per in data.values() for g in per})
        head = "".join(f"<th>{html.escape(g)}</th>" for g in groups)
        body = ""
        for name, per in data.items():
            cells = "".join(
                f"<td>{pct(per[g]['success_rate'])} · {num(per[g]['jev_requests'])} calls</td>" if g in per else "<td>—</td>"
                for g in groups)
            body += f"<tr><td>{html.escape(name)}</td>{cells}</tr>"
        return f"<h2>{html.escape(title)}</h2><table><tr><th>Technique</th>{head}</tr>{body}</table>"

    stops = "".join(f"<tr><td>{html.escape(n)}</td><td>{html.escape(json.dumps(v['stop_reasons']))}</td>"
                    f"<td>{v['unverified']}</td><td>{pct(v['false_done_rate'])}</td>"
                    f"<td>{num(v['step_ratio_vs_oracle'], 2)}</td></tr>" for n, v in s.items())
    episodes = "".join(
        f"<tr><td>{html.escape(r['technique'])}</td><td>{html.escape(r['task_id'])}</td><td>{r['trial']}</td>"
        f"<td>{'PASS' if r['success'] else ('UNVERIFIED' if r.get('eval_status') == 'error' else 'fail')}</td>"
        f"<td>{html.escape(str(r.get('stop_reason')))}</td><td>{r.get('jev_requests')}</td>"
        f"<td>{r.get('jev_input_tokens_est')}</td><td>{r.get('actions')}</td>"
        f"<td><a href=\"episodes/{html.escape(r['episode_id'])}/\">evidence</a></td></tr>"
        for r in sorted(load_rows(folder), key=lambda r: (r["technique"], r["task_id"], r["trial"])))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>jevbench report</title><style>
body{{font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;max-width:1200px;margin:24px auto;padding:0 18px;color:#1d2330}}
table{{border-collapse:collapse;margin:8px 0 18px;width:100%}}
td,th{{border-bottom:1px solid #e1e5eb;padding:5px 8px;text-align:left}}
th{{background:#f2f4f7}} .warn{{background:#fff4e5;border:1px solid #f5c27a;padding:6px 10px;border-radius:6px}}
.charts{{display:flex;gap:18px;flex-wrap:wrap}} details{{margin:12px 0}}</style></head><body>
{top}
<div class="charts">{svg_scatter(calls, "Mean Jev requests per episode", "Success vs Jev calls")}
{svg_scatter(tokens, "Mean Jev input tokens per episode (est.)", "Success vs Jev input tokens")}</div>
<h2>Failure modes</h2><table><tr><th>Technique</th><th>Stop reasons</th><th>Unverified</th><th>False DONE rate</th>
<th>Actions ÷ oracle steps (successes)</th></tr>{stops}</table>
{breakdown_table("By app", summary["by_app"])}
{breakdown_table("Seen vs unseen workflows", summary["by_generalization"])}
{breakdown_table("By difficulty", summary["by_difficulty"])}
<details><summary>All episodes</summary><table><tr><th>Technique</th><th>Task</th><th>Trial</th><th>Outcome</th>
<th>Stop</th><th>Jev calls</th><th>Jev tokens (est)</th><th>Actions</th><th></th></tr>{episodes}</table></details>
<details><summary>Manifest</summary><pre>{html.escape(json.dumps(summary["manifest"], indent=1))}</pre></details>
</body></html>"""
