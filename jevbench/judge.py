"""Judge live episodes with the official WebJudge, and validate the judge against human labels.

`./jb judge <campaign>`            judge every episode whose evaluation is pending (resumable)
`./jb label <campaign>`            blind human labelling page for a stratified sample of judged episodes
`./jb judge-agreement <campaign>`  judge-vs-human agreement, false positive/negative rates, success-rate gap
"""

import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from . import config, stats

REPO = "OSU-NLP-Group/Online-Mind2Web"
COMMIT = "1a8db93168d5d7870402b7f453160e1c557153c8"   # pinned; changing it is a benchmark-version change
FILES = ["LICENSE", "requirements.txt", "src/run.py", "src/utils.py", "src/clean_html.py",
         "src/methods/agenttrek_eval.py", "src/methods/automomous_eval.py", "src/methods/webjudge_general_eval.py",
         "src/methods/webjudge_online_mind2web.py", "src/methods/webvoyager_eval.py"]
HOME = config.RUNTIME / "webjudge" / COMMIT[:10]
MODE = "WebJudge_Online_Mind2Web_eval"


def default_model():
    return config.setting("JEVBENCH_JUDGE_MODEL", "gpt-6-luna")


def setup():
    """Download the pinned upstream files and create the judge's own virtualenv (upstream requirements)."""
    marker = HOME / ".ready"
    if marker.exists():
        return HOME
    for rel in FILES:
        target = HOME / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}"
        with urllib.request.urlopen(url, timeout=60) as response:
            target.write_bytes(response.read())
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv is required to create the judge environment")
    subprocess.run([uv, "venv", str(HOME / "venv"), "--python", "3.12", "-q"], check=True)
    subprocess.run([uv, "pip", "install", "-q", "--python", str(HOME / "venv" / "bin" / "python"), "-r",
                    str(HOME / "requirements.txt")], check=True)
    marker.write_text(COMMIT)
    return HOME


def pending_episodes(folder: Path, rejudge=False):
    out = []
    for result_path in sorted((folder / "episodes").glob("*/result.json")):
        result = json.loads(result_path.read_text())
        if not result.get("trajectory"):
            continue
        judge_failed = result.get("eval_status") == "error" and result.get("judge")   # e.g. rate limit: retry
        if result.get("eval_status") == "pending" or judge_failed or (rejudge and result.get("judge")):
            out.append((result_path.parent, result))
    return out


def judge_campaign(folder: Path, *, model=None, workers=8, rejudge=False):
    folder = Path(folder)
    model = model or default_model()
    if not config.setting("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY missing in .env (WebJudge uses OpenAI).")
    todo = pending_episodes(folder, rejudge)
    if not todo:
        print("Nothing to judge.")
        return {}
    home = setup()
    work = folder / "judge" / model
    if rejudge and work.exists():
        shutil.rmtree(work)
    inputs, outputs = work / "input", work / "output"
    inputs.mkdir(parents=True, exist_ok=True)
    for episode, result in todo:
        link = inputs / episode.name
        if not link.exists():
            link.symlink_to((episode / result["trajectory"]).resolve(), target_is_directory=True)
    env = {**os.environ, "OPENAI_API_KEY": config.setting("OPENAI_API_KEY")}
    print(f"WebJudge ({model}, upstream {COMMIT[:10]}) on {len(todo)} episodes...", flush=True)
    proc = subprocess.run([str(home / "venv" / "bin" / "python"), str(config.PACKAGE / "judge_runner.py"),
                           str(home / "src"), str(inputs), str(outputs), model, str(workers)],
                          env=env, capture_output=True, text=True)
    (work / "runner.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"judge runner failed; see {work / 'runner.log'}")
    return apply_verdicts(folder, model, todo)


def apply_verdicts(folder: Path, model: str, todo):
    outputs = folder / "judge" / model / "output"
    verdicts = {}
    path = outputs / f"{MODE}_{model}_score_threshold_3_auto_eval_results.json"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                verdicts[row["task_id"]] = row
    errors = json.loads((outputs / "judge_errors.json").read_text()) if (outputs / "judge_errors.json").exists() else {}
    counts = {"passed": 0, "failed": 0, "error": 0}
    quota = [e for e in errors.values() if "rate_limit" in e or "insufficient_quota" in e or "429" in e]
    if quota:
        print(f"WARNING: {len(quota)} judge calls hit OpenAI rate/quota limits (e.g. free-tier daily cap). Those "
              "episodes are UNVERIFIED; re-run `./jb judge <campaign>` later - it retries them automatically.")
    for episode, result in todo:
        row = verdicts.get(episode.name)
        response = ((row or {}).get("evaluation_details") or {}).get("response")
        if row is None or not response:
            status, detail = "error", errors.get(episode.name) or "judge returned no verdict"
        else:
            status, detail = ("passed" if row["predicted_label"] == 1 else "failed"), None
        judge_record = {"judge": "WebJudge", "mode": MODE, "model": model, "upstream_commit": COMMIT,
                        "status": status, "error": detail, "key_points": (row or {}).get("key_points"),
                        "response": response, "image_scores": [r.get("Score") for r in (row or {}).get(
                            "image_judge_record") or []]}
        (episode / "judge.json").write_text(json.dumps(judge_record, indent=1))
        evaluation = {"status": status, "success": status == "passed", "checks": [
            {"check": {"type": "judge", "method": MODE}, "passed": status == "passed", "judge_model": model}]}
        (episode / "evaluation.json").write_text(json.dumps(evaluation, indent=1))
        result.update(eval_status=status, success=status == "passed", judge=model,
                      false_done=bool(result.get("claimed_done")) and status == "failed")
        (episode / "result.json").write_text(json.dumps(result, indent=1))
        counts[status] += 1
    usage = judge_usage(folder)
    print(f"Judged: {counts}. Judge cost so far: {usage['calls']} calls, {usage['input_tokens']} input tokens.")
    return counts


def judge_usage(folder: Path):
    calls = tokens = out = 0
    for path in (Path(folder) / "judge").glob("*/output/judge_usage.jsonl"):
        for line in path.read_text().splitlines():
            usage = json.loads(line).get("usage") or {}
            calls += 1
            tokens += usage.get("prompt_tokens") or 0
            out += usage.get("completion_tokens") or 0
    return {"calls": calls, "input_tokens": tokens, "output_tokens": out}


# ------------------------------------------------------------------------------------------- human validation
def sample_for_labels(folder: Path, n=50, seed=0):
    """Stratified by judge verdict (half judged success, half judged failure when possible) so that both the
    false-positive and false-negative rates are estimable. Technique names and verdicts are hidden from labelers."""
    judged = []
    for path in sorted((Path(folder) / "episodes").glob("*/result.json")):
        r = json.loads(path.read_text())
        if r.get("eval_status") in ("passed", "failed") and r.get("trajectory"):
            judged.append(r)
    rng = random.Random(seed)
    yes = [r for r in judged if r["eval_status"] == "passed"]
    no = [r for r in judged if r["eval_status"] == "failed"]
    rng.shuffle(yes)
    rng.shuffle(no)
    take_yes = min(len(yes), n // 2)
    take_no = min(len(no), n - take_yes)
    take_yes = min(len(yes), n - take_no)
    chosen = yes[:take_yes] + no[:take_no]
    rng.shuffle(chosen)
    return [r["episode_id"] for r in chosen]


def agreement(folder: Path):
    folder = Path(folder)
    labels_path = folder / "labels.json"
    if not labels_path.exists():
        return None
    labels = json.loads(labels_path.read_text())
    rows = []
    for eid, entry in labels.items():
        if entry.get("label") not in (0, 1):
            continue
        result = json.loads((folder / "episodes" / eid / "result.json").read_text())
        if result.get("eval_status") not in ("passed", "failed"):
            continue
        rows.append({"task_id": eid, "human": entry["label"], "judge": int(result["eval_status"] == "passed")})
    if not rows:
        return None
    n = len(rows)
    agree = sum(r["human"] == r["judge"] for r in rows)
    pos = [r for r in rows if r["human"] == 1]
    neg = [r for r in rows if r["human"] == 0]
    fn = sum(1 for r in pos if r["judge"] == 0)
    fp = sum(1 for r in neg if r["judge"] == 1)
    for r in rows:
        r["agree"] = float(r["human"] == r["judge"])
    point, lo, hi = stats.bootstrap_mean({r["task_id"]: r["agree"] for r in rows})
    return {"labelled": n, "agreement": agree / n, "agreement_ci": [lo, hi],
            "false_negative_rate": fn / len(pos) if pos else None,
            "false_positive_rate": fp / len(neg) if neg else None,
            "human_success_rate_on_sample": len(pos) / n,
            "judge_success_rate_on_sample": sum(r["judge"] for r in rows) / n,
            "note": "Sample is stratified by judge verdict; rates describe the judge, not the agent population."}


def serve_labels(folder: Path, n=50, seed=0, port=8955, labeler="anonymous"):
    import html
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    folder = Path(folder)
    labels_path = folder / "labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    sample_path = folder / "label_sample.json"
    if sample_path.exists():
        sample = json.loads(sample_path.read_text())
    else:
        sample = sample_for_labels(folder, n, seed)
        sample_path.write_text(json.dumps(sample, indent=1))

    def episode_page(index):
        eid = sample[index]
        episode = folder / "episodes" / eid
        result = json.loads((episode / "result.json").read_text())
        traj = episode / result["trajectory"]
        data = json.loads((traj / "result.json").read_text())
        steps = "".join(
            f"<div class=step><p><b>Step {s['step']}</b> — {html.escape(s['action'])}<br><small>{html.escape(s.get('url') or '')}"
            f"</small></p><img src='/img/{index}/{html.escape(s['screenshot'])}'></div>" for s in data["action_history"])
        current = labels.get(eid, {}).get("label")
        answer = html.escape(data.get("agent_final_answer") or "(none)")
        nav = (f"<a href='/?i={index - 1}'>← previous</a> " if index else "") + (
            f"<a href='/?i={index + 1}'>next →</a>" if index + 1 < len(sample) else "")
        done = sum(1 for e in sample if labels.get(e, {}).get("label") in (0, 1, -1))
        return f"""<!doctype html><meta charset=utf-8><title>Label {index + 1}/{len(sample)}</title><style>
body{{font:15px -apple-system,Helvetica,sans-serif;max-width:1100px;margin:20px auto}} img{{max-width:100%;border:1px solid #ccc}}
.step{{margin:18px 0;padding-top:8px;border-top:1px solid #eee}} button{{font-size:16px;padding:8px 18px;margin-right:10px}}
.bar{{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:2px solid #ddd}}</style>
<div class=bar><b>Episode {index + 1} of {len(sample)}</b> ({done} labelled) · {nav}<br>
<p><b>Task:</b> {html.escape(data['task'])}</p>
<p><b>Agent's final answer:</b> {answer}</p>
<form method=post action='/label'><input type=hidden name=i value={index}>
<button name=label value=1>✅ Success</button><button name=label value=0>❌ Failure</button>
<button name=label value=-1>? Unsure</button> Current: {current}</form>
<small>Success = every requirement of the task is visibly satisfied (filters actually applied, right item, right
answer). Judge only from these screenshots and actions. Technique and judge verdict are hidden on purpose.</small></div>
{steps}"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):  # noqa: N802
            url = urlsplit(self.path)
            if url.path.startswith("/img/"):
                _, _, index, name = url.path.split("/", 3)
                result = json.loads((folder / "episodes" / sample[int(index)] / "result.json").read_text())
                path = folder / "episodes" / sample[int(index)] / result["trajectory"] / "trajectory" / Path(name).name
                body, ctype = path.read_bytes(), "image/jpeg"
            else:
                index = int(parse_qs(url.query).get("i", ["0"])[0])
                body, ctype = episode_page(max(0, min(index, len(sample) - 1))).encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            form = parse_qs(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode())
            index, label = int(form["i"][0]), int(form["label"][0])
            labels[sample[index]] = {"label": label if label in (0, 1) else -1, "labeler": labeler}
            labels_path.write_text(json.dumps(labels, indent=1))
            self.send_response(303)
            self.send_header("Location", f"/?i={min(index + 1, len(sample) - 1)}")
            self.end_headers()

    print(f"Labelling {len(sample)} episodes at http://127.0.0.1:{port}/  (labels -> {labels_path}). Ctrl+C to stop.")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    judge_campaign(Path(sys.argv[1]))
