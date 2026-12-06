"""Mind2Web offline step-level benchmark (Deng et al., NeurIPS 2023), in Jev's action space.

Datasets:
* original (default, for external comparability): the paper's test splits (osunlp/Mind2Web test.zip, password
  published in the official README; must not be redistributed) - cross-task 252 tasks / 2,094 steps, cross-website
  177 / 1,373, cross-domain 912 / 5,911. Published MindAct / GPT results are on these splits.
* multimodal: osunlp/Multimodal-Mind2Web (the SeeAct-era filtered version).

Official scoring (OSU-NLP-Group/Mind2Web src/action_prediction/metric.py @ 33bd95c, MIT) is the headline:
macro average over tasks (as reported in the paper), token-SET F1 on "OP value" (case-sensitive, whitespace split),
steps whose target is not in the top-K score 0, task success = every step correct.

Protocol (MindAct, the standard for Mind2Web action prediction):
* For each recorded step, candidates are the top-K elements (K=50) of the official ranker
  (`osunlp/Mind2Web/scores_all_data.pkl`). If the human's target is not in the top-K, the step counts as a miss
  (as in the paper); recall@K is reported so this is visible.
* Teacher forcing: the agent sees the human's previous actions as history.
* Metrics: Element Accuracy, Operation F1 (token F1 of "OP value"), Step Success Rate (element correct and
  Op F1 = 1), Task Success Rate (all steps successful). Micro-averaged over steps, as in the paper.
* Splits: train, test_task (cross-task), test_website (cross-website), test_domain (cross-domain).

Jev adaptation: candidates become Jev observed actions (input/textarea -> TYPE_TEXT + CLICK, select -> SELECT
options, everything else -> CLICK) labelled with their visible text/attributes; page text is the cleaned page text
(first 6,000 chars, Jev's own cap); candidates are in document order, as Jev's own page reader presents live
pages, capped at 250 actions like Jev's snapshot (the Jev API rejects more than 255 choices). TYPE values come
from the same text helper as live runs (metered).
"""

import copy
import json
import pickle
import random
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import config, metering, stats

HF_TREE = "https://huggingface.co/api/datasets/osunlp/Multimodal-Mind2Web/tree/main/data"
HF_FILE = "https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web/resolve/main/data/{name}"
SCORES_URL = "https://huggingface.co/datasets/osunlp/Mind2Web/resolve/main/scores_all_data.pkl"
DATA = config.RUNTIME / "datasets" / "mind2web"
ORIGINAL = config.RUNTIME / "datasets" / "mind2web_original"
ORIGINAL_TEST_ZIP = "https://huggingface.co/datasets/osunlp/Mind2Web/resolve/main/test.zip"
ORIGINAL_TREE = "https://huggingface.co/api/datasets/osunlp/Mind2Web/tree/main/data/train"
ORIGINAL_FILE = "https://huggingface.co/datasets/osunlp/Mind2Web/resolve/main/data/train/{name}"
OFFICIAL_SCORER = "OSU-NLP-Group/Mind2Web src/action_prediction/metric.py @ 33bd95caeee7bba22dd08ecc935845e15c5e5dc7"
DATASETS = ("original", "multimodal")
# Mind2Web paper, Table 2 (macro averages). GPT-4 used 50 tasks per split and top-10 candidates.
PUBLISHED = {
    "test_task": [("MindAct Flan-T5-XL (fine-tuned)", 55.1, 75.7, 52.0, 5.2),
                  ("MindAct Flan-T5-L (fine-tuned)", 53.4, 75.7, 50.3, 7.1),
                  ("GPT-4, 3-shot*", 41.6, 60.6, 36.2, 2.0), ("GPT-3.5, 3-shot", 20.3, 56.6, 17.4, 0.8)],
    "test_website": [("MindAct Flan-T5-XL (fine-tuned)", 42.0, 65.2, 38.9, 5.1),
                     ("MindAct Flan-T5-L (fine-tuned)", 39.2, 67.1, 35.3, 1.1),
                     ("GPT-4, 3-shot*", 35.8, 51.1, 30.1, 2.0), ("GPT-3.5, 3-shot", 19.3, 48.8, 16.2, 0.6)],
    "test_domain": [("MindAct Flan-T5-XL (fine-tuned)", 42.1, 66.5, 39.6, 2.9),
                    ("MindAct Flan-T5-L (fine-tuned)", 39.7, 67.2, 37.3, 2.7),
                    ("GPT-4, 3-shot*", 37.1, 46.5, 26.4, 2.0), ("GPT-3.5, 3-shot", 21.6, 52.8, 18.6, 1.0)],
}
SPLITS = ("train", "test_task", "test_website", "test_domain")
COLUMNS = ["annotation_id", "action_uid", "cleaned_html", "operation", "pos_candidates", "website", "domain",
           "subdomain", "confirmed_task", "action_reprs", "target_action_index"]
NON_EDITABLE_INPUTS = {"button", "submit", "reset", "checkbox", "radio", "image", "hidden", "file", "color", "range"}
WRAPPERS = {"label", "div", "span", "td", "li", "p", "fieldset"}
ROLE_BY_TAG = {"a": "link", "button": "button", "input": "textbox", "textarea": "textbox", "select": "combobox",
               "option": "option", "img": "img", "li": "listitem", "td": "cell", "label": "label"}
MAX_ACTIONS = 250   # same cap as jev-ultrafast's snapshot.js
LABEL_ATTRS = ("aria_label", "title", "alt", "placeholder", "value", "input_value", "name", "label")


# ------------------------------------------------------------------------------------------------- data
def _get(url, target: Path):
    token = config.setting("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=1800) as response, \
            tmp.open("wb") as stream:
        while chunk := response.read(1 << 20):
            stream.write(chunk)
    tmp.rename(target)


def shard_names(split):
    with urllib.request.urlopen(HF_TREE, timeout=60) as response:
        files = [f["path"].split("/")[-1] for f in json.loads(response.read()) if f["type"] == "file"]
    prefix = "train-" if split == "train" else f"{split}-"
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def download(split, progress=print):
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split}; choose from {SPLITS}")
    DATA.mkdir(parents=True, exist_ok=True)
    names = shard_names(split)
    for i, name in enumerate(names):
        target = DATA / name
        if not target.exists():
            progress(f"downloading {split} shard {i + 1}/{len(names)} ({name})")
            _get(HF_FILE.format(name=name), target)
    (DATA / f"{split}.shards.json").write_text(json.dumps(names))
    scores = DATA / "scores_all_data.pkl"
    if not scores.exists():
        progress("downloading candidate ranker scores (scores_all_data.pkl)")
        _get(SCORES_URL, scores)
    return names


def local_shards(split):
    index = DATA / f"{split}.shards.json"
    if not index.exists():
        raise SystemExit(f"Mind2Web split {split} not downloaded. Run: ./jb mind2web download --split {split}")
    return [DATA / n for n in json.loads(index.read_text())]


def _cache(split):
    return ORIGINAL / "cache" / f"{split}.jsonl"


def download_original(split, progress=print):
    """Original Mind2Web split -> slim JSONL cache (one row per step, raw_html/neg candidates dropped)."""
    import zipfile

    ORIGINAL.mkdir(parents=True, exist_ok=True)
    if split.startswith("test"):
        archive = ORIGINAL / "test.zip"
        if not archive.exists():
            progress("downloading original Mind2Web test.zip (~570 MB)")
            _get(ORIGINAL_TEST_ZIP, archive)
        if not (ORIGINAL / split).exists():
            progress(f"extracting {split} (password from the official README; do not redistribute)")
            with zipfile.ZipFile(archive) as z:
                members = [m for m in z.namelist() if m.startswith(f"{split}/")]
                z.extractall(ORIGINAL, members=members, pwd=b"mind2web")
    else:
        (ORIGINAL / split).mkdir(exist_ok=True)
        with urllib.request.urlopen(ORIGINAL_TREE, timeout=60) as response:
            names = [f["path"].split("/")[-1] for f in json.loads(response.read()) if f["type"] == "file"]
        for name in sorted(names):
            if not (ORIGINAL / split / name).exists():
                progress(f"downloading original train file {name}")
                _get(ORIGINAL_FILE.format(name=name), ORIGINAL / split / name)
    scores = DATA / "scores_all_data.pkl"
    if not scores.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        progress("downloading candidate ranker scores (scores_all_data.pkl)")
        _get(SCORES_URL, scores)
    if not _cache(split).exists():
        progress(f"building step cache for {split} (one-time)")
        _cache(split).parent.mkdir(parents=True, exist_ok=True)
        tmp = _cache(split).with_suffix(".part")
        with tmp.open("w") as out:
            for path in sorted((ORIGINAL / split).glob("*.json")):
                for task in json.loads(path.read_text()):
                    for i, action in enumerate(task["actions"]):
                        out.write(json.dumps({
                            "annotation_id": task["annotation_id"], "action_uid": action["action_uid"],
                            "cleaned_html": action["cleaned_html"], "operation": json.dumps(action["operation"]),
                            "pos_candidates": [json.dumps(c) for c in action["pos_candidates"]],
                            "website": task["website"], "domain": task["domain"], "subdomain": task["subdomain"],
                            "confirmed_task": task["confirmed_task"], "action_reprs": task["action_reprs"],
                            "target_action_index": str(i)}) + "\n")
        tmp.rename(_cache(split))
    return _cache(split)


def _original_rows(split):
    path = _cache(split)
    if not path.exists():
        raise SystemExit(f"Original Mind2Web {split} not prepared. Run: ./jb mind2web download --split {split}")
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


_RANKS = None


def ranks():
    global _RANKS
    if _RANKS is None:
        # Official file from osunlp/Mind2Web (pickle of plain dicts/floats).
        with (DATA / "scores_all_data.pkl").open("rb") as stream:
            _RANKS = pickle.load(stream)["ranks"]
    return _RANKS


def task_ids(split, dataset="original"):
    if dataset == "original":
        index = _cache(split).with_suffix(".ids.json")
        if not index.exists():
            seen = []
            for row in _original_rows(split):
                if row["annotation_id"] not in seen:
                    seen.append(row["annotation_id"])
            index.write_text(json.dumps(seen))
        return sorted(json.loads(index.read_text()))
    import pyarrow.parquet as pq

    ids = set()
    for shard in local_shards(split):
        ids.update(pq.read_table(shard, columns=["annotation_id"]).column(0).to_pylist())
    return sorted(ids)


def iter_tasks(split, *, n_tasks=None, seed=0, dataset="original"):
    """Yield (task_id, rows) one task at a time (the original cache stores each task's steps contiguously)."""
    if dataset != "original":
        yield from load_tasks(split, n_tasks=n_tasks, seed=seed, dataset=dataset).items()
        return
    chosen = set(task_ids(split, dataset))
    if n_tasks:
        chosen = set(random.Random(seed).sample(sorted(chosen), min(n_tasks, len(chosen))))
    current, rows = None, []
    for row in _original_rows(split):
        if row["annotation_id"] != current:
            if current in chosen and rows:
                yield current, sorted(rows, key=lambda r: int(r["target_action_index"]))
            current, rows = row["annotation_id"], []
        rows.append(row)
    if current in chosen and rows:
        yield current, sorted(rows, key=lambda r: int(r["target_action_index"]))


def selected_task_ids(split, *, n_tasks=None, seed=0, dataset="original"):
    ids = task_ids(split, dataset)
    return sorted(random.Random(seed).sample(ids, min(n_tasks, len(ids)))) if n_tasks else ids


def load_tasks(split, *, n_tasks=None, seed=0, ids=None, dataset="original"):
    """Return {annotation_id: [rows in step order]} for a deterministic sample of tasks (all tasks if n_tasks)."""
    chosen = set(ids or task_ids(split, dataset))
    if n_tasks and not ids:
        chosen = set(random.Random(seed).sample(sorted(chosen), min(n_tasks, len(chosen))))
    out = defaultdict(list)
    if dataset == "original":
        for row in _original_rows(split):
            if row["annotation_id"] in chosen:
                out[row["annotation_id"]].append(row)
        for rows in out.values():
            rows.sort(key=lambda r: int(r["target_action_index"]))
        return dict(sorted(out.items()))
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    for shard in local_shards(split):
        table = pq.read_table(shard, columns=COLUMNS)
        mask = pc.is_in(table.column("annotation_id"), value_set=pa.array(sorted(chosen)))
        for row in table.filter(mask).to_pylist():
            out[row["annotation_id"]].append(row)
    for rows in out.values():
        rows.sort(key=lambda r: int(r["target_action_index"]))
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------- convert
def _clean(text, limit=None):
    text = " ".join(str(text or "").split())
    return text[:limit] if limit else text


def _editable(e):
    if e.tag == "textarea":
        return True
    if e.tag == "input":
        return (e.get("type") or "").lower() not in NON_EDITABLE_INPUTS
    return e.get("role") in ("textbox", "searchbox", "combobox")


def _single(e, predicate):
    """A wrapper (e.g. <label>) that contains exactly one matching control acts as that control."""
    if e.tag not in WRAPPERS:
        return None
    found = [d for d in e.iter() if d is not e and isinstance(d.tag, str) and predicate(d)]
    return found[0] if len(found) == 1 else None


def norm_value(text):
    """Mind2Web stores values with punctuation replaced by spaces (e.g. '11 00 AM'); normalize both sides."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(text or "").lower()).split())


def _context_text(e):
    """Visible text next to a control (its parent's text without the control's own options)."""
    parent = e.getparent()
    for _ in range(2):
        if parent is None:
            return ""
        parts = [t for child in parent if child is not e and isinstance(child.tag, str)
                 and child.tag not in ("option", "select")
                 for t in child.itertext()]
        text = _clean(" ".join(parts), 60)
        if text:
            return text
        e, parent = parent, parent.getparent()
    return ""


def element_label(e):
    text = _clean(" ".join(e.itertext()), 100)
    if text:
        return text
    for attr in LABEL_ATTRS:
        if e.get(attr):
            return _clean(e.get(attr), 100)
    return ROLE_BY_TAG.get(e.tag, e.tag)


def parse_history(reprs):
    history = []
    for rep in reprs:
        m = re.match(r"\[(?P<role>[^\]]*)\]\s*(?P<label>.*?)\s*->\s*(?P<op>[A-Z]+)(?::\s*(?P<value>.*))?$", rep)
        if not m:
            continue
        op = m["op"]
        kind = {"TYPE": "fill", "SELECT": "select"}.get(op, "click")
        label = _clean(m["label"]) or m["role"]
        history.append({"action": label if kind != "select" else f"{label} → {m['value'] or ''}", "kind": kind,
                        "text": m["value"] if kind == "fill" else None, "page_changed": True})
    return history


def convert_step(row, k=50):
    """One Mind2Web step -> (Jev page, goal, history, gold). Returns None if the page cannot be parsed."""
    from lxml import etree

    try:
        root = etree.fromstring(row["cleaned_html"].encode(), etree.XMLParser(recover=True, huge_tree=True))
    except etree.XMLSyntaxError:
        return None
    if root is None:
        return None
    nodes, order = {}, {}
    for position, e in enumerate(root.iter()):
        if isinstance(e.tag, str) and e.get("backend_node_id"):
            nodes[e.get("backend_node_id")] = e
            order[e.get("backend_node_id")] = position
    step_ranks = ranks().get(f"{row['annotation_id']}_{row['action_uid']}", {})
    candidates = [bid for bid, r in sorted(step_ranks.items(), key=lambda kv: kv[1]) if r < k and bid in nodes]
    # Document order, exactly as Jev's own page reader presents a live page.
    candidates.sort(key=lambda bid: order[bid])
    actions = []
    for bid in candidates:
        e, node = nodes[bid], int(bid)
        tag = e.tag
        label = element_label(e)
        role = e.get("role") or ROLE_BY_TAG.get(tag, tag)
        base = {"node": node, "role": role, "label": label, "backend_node_id": bid, "rank": step_ranks[bid]}
        select_el = e if tag == "select" else _single(e, lambda d: d.tag == "select")
        fill_el = e if _editable(e) else (None if select_el is not None else _single(e, _editable))
        if fill_el is not None:
            value = fill_el.get("input_value") or ""
            actions.append({**base, "kind": "fill", "value": value})
            actions.append({**base, "kind": "click", "value": value, "label": f"Open {label}"})
        elif select_el is not None:
            options = [o for o in select_el.iter("option")]
            current = next((_clean(" ".join(o.itertext())) for o in options if o.get("option_selected")), "")
            name = _clean(select_el.get("aria_label") or select_el.get("title") or _context_text(select_el)
                          or select_el.get("name") or "dropdown", 60)
            for o in options:
                text = _clean(" ".join(o.itertext()), 80)
                if text and text != current:
                    actions.append({**base, "kind": "select", "value": text, "current_value": current,
                                    "label": f"{name} → {text}"})
        else:
            actions.append({**base, "kind": "click", "value": ""})
    # Jev's snapshot.js keeps at most 250 actions (and the Jev API accepts at most 255 choices per question).
    omitted = max(0, len(actions) - MAX_ACTIONS)
    actions = actions[:MAX_ACTIONS]
    for i, a in enumerate(actions):
        a["id"] = f"e{i + 1}"
    page_text = _clean(" ".join(root.itertext()), 6000)
    operation = json.loads(row["operation"])
    gold_ids = {json.loads(c)["backend_node_id"] for c in row["pos_candidates"]}
    page = {"url": f"https://{row['website']}", "title": row["website"], "text": page_text, "actions": actions,
            "omitted_actions": omitted}
    history = parse_history(row["action_reprs"][: int(row["target_action_index"])])
    want = {"CLICK": "click", "TYPE": "fill", "SELECT": "select"}.get(operation["op"], "click")
    expressible = any(a["backend_node_id"] in gold_ids and a["kind"] == want and (
        want != "select" or norm_value(a["value"]) == norm_value(operation.get("value"))) for a in actions)
    gold = {"backend_node_ids": sorted(gold_ids), "op": operation["op"], "value": operation.get("value") or "",
            "in_candidates": bool(gold_ids & set(candidates)), "expressible": expressible}
    return page, row["confirmed_task"], history, gold


# ------------------------------------------------------------------------------------------------- metrics
def token_f1(pred: str, gold: str) -> float:
    p, g = norm_value(pred).split(), norm_value(gold).split()
    if not p and not g:
        return 1.0
    common = sum(min(p.count(t), g.count(t)) for t in set(p))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def official_f1(pred: str, label: str) -> float:
    """Verbatim semantics of the official ActionEvaluator.calculate_f1 (token sets, case-sensitive)."""
    pred, label = set(pred.strip().split()), set(label.strip().split())
    if not pred and not label:
        return 1
    if not pred or not label:
        return 0
    tp, fp, fn = len(pred & label), len(pred - label), len(label - pred)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    if precision == 0 or recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)


def official_action(op: str, value) -> str:
    """The official 'Action: OP\\nValue: v' -> 'OP v' string (value only for TYPE/SELECT, first line, stripped)."""
    value = (str(value or "").strip().splitlines() or [""])[0].strip() if op in ("TYPE", "SELECT") else ""
    return f"{op} {value}"


def score(page, decision, value, gold):
    action = next((a for a in page["actions"] if a["id"] == decision["choice"]), None)
    if action is None:
        pred_op, element_ok = decision["choice"], False
    else:
        pred_op = {"fill": "TYPE", "select": "SELECT"}.get(action["kind"], "CLICK")
        element_ok = action["backend_node_id"] in gold["backend_node_ids"]
    gold_str = f"{gold['op']} {gold['value']}".strip() if gold["op"] != "CLICK" else "CLICK"
    pred_str = f"{pred_op} {value or ''}".strip() if pred_op in ("TYPE", "SELECT") else pred_op
    op_f1 = token_f1(pred_str, gold_str)
    # Official metric: target not in top-K -> all zeros; otherwise set-F1 on "OP value" strings.
    if gold["in_candidates"] and pred_op in ("CLICK", "TYPE", "SELECT"):
        off_f1 = official_f1(official_action(pred_op, value), official_action(gold["op"], gold["value"]))
    else:
        off_f1 = 0
    off_element = bool(element_ok and gold["in_candidates"])
    return {"element_correct": element_ok, "op_f1": op_f1, "step_success": element_ok and op_f1 == 1.0,
            "off_element": off_element, "off_f1": off_f1, "off_step": off_element and off_f1 == 1,
            "pred_op": pred_op, "pred_value": value, "pred_node": action["backend_node_id"] if action else None}


# ------------------------------------------------------------------------------------------------- run
def run(args):
    import os

    from .technique import Context, DecisionRequest, EpisodeInfo, load_technique, normalize_decision, validate_request

    out = Path(args.out)
    resume = getattr(args, "resume", False)
    if out.exists() and any(out.iterdir()) and not resume:
        raise SystemExit(f"{out} already exists; choose a new --out (or --resume to continue an interrupted run)")
    out.mkdir(parents=True, exist_ok=True)
    config.apply_browser_env()
    os.environ.update(config.backend_env(args.backend))
    config.check_backend(args.backend)
    from jev_ultrafast import model

    servers = []
    if args.backend == "mock":
        from .mock import MockServer
        servers.append(MockServer(config.mock_port()).start())
    elif not config.setting("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is required (or use --backend mock for a free plumbing test)")
    else:
        from .answer import check_text_helper
        from .browser import ensure_text_model
        ensure_text_model()
        check_text_helper()
    names = args.techniques
    if "baseline" not in names:
        raise SystemExit("Include baseline so every technique is compared on the same steps at the same time.")
    recorder = metering.Recorder(out / "events.jsonl")
    jev_url = os.environ.get("JEVBENCH_JEV_URL", config.JEV_DEFAULT_URL)
    text_url = os.environ.get("TEXT_MODEL_BASE_URL")
    endpoints = metering.Endpoints(config.JEV_DEFAULT_URL, text_url, config.setting("JEVBENCH_AUX_BASE_URL", text_url),
                                   jev_rewrite=jev_url if jev_url.rstrip("/") != config.JEV_DEFAULT_URL else None)
    client = metering.metered_client(recorder, endpoints,
                                     metering.JevBudget(out / "jev_requests.count", args.max_jev_requests))
    model.CLIENT = client
    metering.guard_sockets(endpoints)

    def llm_impl(messages, *, model=None, json_mode=True, max_tokens=512, temperature=0, **extra):
        base = (config.setting("JEVBENCH_AUX_BASE_URL") or text_url or "").rstrip("/")
        key = config.setting("JEVBENCH_AUX_API_KEY") or os.environ.get("TEXT_MODEL_API_KEY", "")
        body = {"model": model or config.setting("JEVBENCH_AUX_MODEL") or os.environ.get("TEXT_MODEL"),
                "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **extra}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        response = client.post(base + "/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
        response.raise_for_status()
        return response.json()

    configs = {}
    for item in args.config or []:
        name, _, value = item.partition("=")
        path = Path(value)
        configs[name] = json.loads(path.read_text() if path.suffix == ".json" and path.exists() else value)
    classes = {n: load_technique(n.partition("=")[2] or n) for n in names}
    dataset = getattr(args, "dataset", "original")
    ids = selected_task_ids(args.split, n_tasks=args.tasks, seed=args.seed, dataset=dataset)
    manifest = {"benchmark": "Mind2Web (offline, MindAct candidate protocol)", "split": args.split, "k": args.k,
                "dataset": dataset, "official_scorer": OFFICIAL_SCORER, "full_split": not args.tasks,
                "tasks": len(ids), "task_ids": ids, "techniques": names, "configs": configs,
                "backend": args.backend, "seed": args.seed, "created": datetime.now(timezone.utc).isoformat(),
                "harness_hash": config.package_hash(), "text_model": os.environ.get("TEXT_MODEL"),
                "jev_model": os.environ.get("TYPESAFE_MODEL", "jev-latest")}
    done_tasks, rows = set(), []
    if resume and (out / "manifest.json").exists():
        previous = json.loads((out / "manifest.json").read_text())
        for key in ("split", "k", "dataset", "task_ids", "techniques", "configs", "backend", "seed"):
            if previous.get(key) != manifest.get(key):
                raise SystemExit(f"Refusing to resume: {key} changed. Use a new --out.")
        manifest = previous
        if (out / "steps.jsonl").exists():
            kept = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines() if line.strip()]
            finished = {r["task_id"] for r in kept if r.get("task_complete")}
            rows = [r for r in kept if r["task_id"] in finished]   # drop partially processed tasks; redo them
            done_tasks = finished
            (out / "steps.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        print(f"Resuming: {len(done_tasks)} tasks already complete.", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Mind2Web {args.split} ({dataset}): {len(ids)} tasks, techniques {names}, backend {args.backend}",
          flush=True)
    rng = random.Random(args.seed)
    with (out / "steps.jsonl").open("a") as stream:
        for t_index, (task_id, task_rows) in enumerate(
                iter_tasks(args.split, n_tasks=args.tasks, seed=args.seed, dataset=dataset)):
            if task_id in done_tasks:
                continue
            instances = {}
            for name, cls in classes.items():
                instances[name] = cls(Context(config=configs.get(name, {}), recorder=recorder, llm_impl=llm_impl,
                                              resources=config.ROOT / "resources", seed=args.seed))
            started = False
            for row in task_rows:
                converted = convert_step(row, args.k)
                if converted is None:   # unparseable page: the official evaluation would still count the step
                    for name in instances:
                        entry = {"technique": name, "task_id": task_id, "split": args.split, "website": row["website"],
                                 "domain": row["domain"], "step": int(row["target_action_index"]),
                                 "gold": {"in_candidates": False, "expressible": False, "op": None, "value": "",
                                          "backend_node_ids": []}, "candidates": 0, "status": "unconverted",
                                 **ZERO_SCORES, "jev_requests": 0, "jev_input_tokens_est": 0,
                                 "jev_input_tokens_billed_est": 0,
                                 "jev_input_tokens_reported": 0, "text_requests": 0, "aux_requests": 0,
                                 "aux_input_tokens_est": 0}
                        rows.append(entry)
                        stream.write(json.dumps(entry, default=str) + "\n")
                    continue
                page, goal, history, gold = converted
                if not started:
                    for inst in instances.values():
                        inst.on_episode_start(EpisodeInfo(goal=goal, start_url=page["url"],
                                                          first_page=copy.deepcopy(page)))
                    started = True
                order = list(instances)
                rng.shuffle(order)
                for name in order:
                    inst = instances[name]
                    before = len(recorder.events())
                    request = DecisionRequest(page=copy.deepcopy(page), goal=goal, history=copy.deepcopy(history),
                                              step=int(row["target_action_index"]), task_goal=goal)

                    def call_jev(req=None, _request=request, _page=page):
                        req = req or _request
                        validate_request(req, _page)
                        with metering.purpose("jev_decision"):
                            d = model.choose(req.page, req.goal, req.history)
                        d.pop("request", None)
                        return {**d, "source": "jev"}

                    entry = {"technique": name, "task_id": task_id, "split": args.split, "website": row["website"],
                             "domain": row["domain"], "step": int(row["target_action_index"]),
                             "gold": gold, "candidates": len(page["actions"])}
                    value = None
                    try:
                        decision = normalize_decision(inst.decide(request, call_jev), page)
                        action = next((a for a in page["actions"] if a["id"] == decision["choice"]), None)
                        if action and action["kind"] == "fill":
                            context = model.field_context(goal, action, page, history)

                            def call_text(c=None, _context=context):
                                with metering.purpose("text_value"):
                                    return model.field_text(c or _context)
                            value = inst.fill_text(copy.deepcopy(context), call_text)[0]
                        elif action and action["kind"] == "select":
                            value = action["value"]
                        entry.update(source=decision["source"], choice=decision["choice"],
                                     confidence=decision.get("confidence"),
                                     target_confidence=decision.get("target_confidence"),
                                     **score(page, decision, value, gold), status="ok")
                    except Exception as error:  # noqa: BLE001 - recorded as a failed step, never dropped
                        entry.update(status="error", error=f"{type(error).__name__}: {error}", **ZERO_SCORES)
                        if "budget" in str(error) and "exhausted" in str(error):
                            raise SystemExit("Jev request budget exhausted; results so far are in " + str(out))
                    new = [e for e in recorder.events()[before:] if e["event"] == "http"]
                    entry["jev_requests"] = sum(1 for e in new if e["backend"] == "jev")
                    entry["jev_input_tokens_billed_est"] = sum(e.get("input_tokens_billed_est", 0) for e in new
                                                               if e["backend"] == "jev")
                    entry["jev_input_tokens_est"] = sum(e.get("input_tokens_est", 0) for e in new
                                                        if e["backend"] == "jev")
                    # Billed tokens: answered requests must report usage; unanswered ones (connection failures)
                    # returned nothing to bill and count as 0.
                    answered = [e for e in new if e["backend"] == "jev" and e.get("status") == 200]
                    entry["jev_input_tokens_reported"] = (
                        sum(e.get("input_tokens_reported") or 0 for e in answered)
                        if all(e.get("input_tokens_reported") is not None for e in answered) else None)
                    entry["text_requests"] = sum(1 for e in new if e["backend"] == "text")
                    entry["aux_requests"] = sum(1 for e in new if e["backend"] == "aux")
                    entry["aux_input_tokens_est"] = sum(e.get("input_tokens_est", 0) for e in new
                                                        if e["backend"] == "aux")
                    rows.append(entry)
                    stream.write(json.dumps(entry, default=str) + "\n")
                    stream.flush()
            # mark the task complete (resume only trusts complete tasks)
            stream.write(json.dumps({"task_id": task_id, "task_complete": True, "technique": "_marker"}) + "\n")
            stream.flush()
            rows.append({"task_id": task_id, "task_complete": True, "technique": "_marker"})
            print(f"[{t_index + 1}/{len(ids)}] {task_id[:8]} {len(task_rows)} steps", flush=True)
    for server in servers:
        server.stop()
    metering.release_sockets()
    rows = [r for r in rows if r.get("technique") != "_marker"]
    summary = summarize(rows, names)
    summary["manifest"] = manifest
    summary["jev_models"] = sorted({e["model_reported"] for e in recorder.events()
                                    if e["event"] == "http" and e["backend"] == "jev" and e.get("model_reported")})
    summary["cost_totals"] = metering.summarize(recorder.events())
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "report.md").write_text(markdown(summary))
    print((out / "report.md").read_text())
    return summary


ZERO_SCORES = {"element_correct": False, "op_f1": 0.0, "step_success": False, "off_element": False, "off_f1": 0,
               "off_step": False}


def backfill_official(r):
    """Older runs (before the official scorer was added): derive official scores from stored predictions."""
    if "off_step" in r:
        return
    gold = r["gold"]
    ok = r.get("status") == "ok" and gold.get("in_candidates") and r.get("pred_op") in ("CLICK", "TYPE", "SELECT")
    r["off_f1"] = official_f1(official_action(r["pred_op"], r.get("pred_value")),
                              official_action(gold["op"], gold["value"])) if ok else 0
    r["off_element"] = bool(r.get("element_correct") and gold.get("in_candidates"))
    r["off_step"] = r["off_element"] and r["off_f1"] == 1


def token_field(rows):
    for r in rows:
        metering.backfill_billed_estimate(r)
    return metering.jev_token_field(rows)


def summarize(rows, names):
    by = defaultdict(list)
    for r in rows:
        by[r["technique"]].append(r)
    base_choice = {(r["task_id"], r["step"]): (r.get("pred_node"), r.get("pred_op")) for r in by.get("baseline", [])}
    out = {"techniques": {}, "comparisons": {}}
    for name in names:
        rs = by.get(name, [])
        if not rs:
            continue
        tasks = defaultdict(list)
        for r in rs:
            tasks[r["task_id"]].append(r)
        for r in rs:
            backfill_official(r)
            r["success"] = r["off_step"]            # official step success drives comparisons
            same = base_choice.get((r["task_id"], r["step"]))
            r["agrees_with_baseline"] = same is not None and same == (r.get("pred_node"), r.get("pred_op"))
        per_task_sr = {t: sum(x["step_success"] for x in v) / len(v) for t, v in tasks.items()}
        point, lo, hi = stats.bootstrap_mean(per_task_sr)

        def macro(field):
            return stats.mean([stats.mean([float(x[field]) for x in v]) for v in tasks.values()])

        off_sr = {t: stats.mean([float(x["off_step"]) for x in v]) for t, v in tasks.items()}
        _, off_lo, off_hi = stats.bootstrap_mean(off_sr)
        out["techniques"][name] = {
            "steps": len(rs), "tasks": len(tasks),
            "official": {
                "element_acc": macro("off_element"), "op_f1": macro("off_f1"), "step_sr": macro("off_step"),
                "step_sr_ci": [off_lo, off_hi],
                "task_sr": stats.mean([all(x["off_step"] for x in v) for v in tasks.values()]),
                "element_acc_micro": stats.mean([float(r["off_element"]) for r in rs]),
                "op_f1_micro": stats.mean([float(r["off_f1"]) for r in rs]),
                "step_sr_micro": stats.mean([float(r["off_step"]) for r in rs]),
            },
            "element_accuracy": stats.mean([r["element_correct"] for r in rs]),
            "operation_f1": stats.mean([r["op_f1"] for r in rs]),
            "step_success_rate": stats.mean([r["step_success"] for r in rs]),
            "step_sr_task_macro": point, "step_sr_task_macro_ci": [lo, hi],
            "task_success_rate": stats.mean([all(x["step_success"] for x in v) for v in tasks.values()]),
            "candidate_recall_at_k": stats.mean([r["gold"]["in_candidates"] for r in rs]),
            "step_sr_when_target_in_candidates": stats.mean(
                [r["step_success"] for r in rs if r["gold"]["in_candidates"]]),
            "expressible_ceiling": stats.mean([r["gold"]["expressible"] for r in rs]),
            "agreement_with_baseline": stats.mean([r["agrees_with_baseline"] for r in rs]) if name != "baseline" else 1.0,
            "jev_free_steps": stats.mean([r["jev_requests"] == 0 for r in rs]),
            "jev_requests_per_step": stats.mean([r["jev_requests"] for r in rs]),
            "jev_input_tokens_per_step_est": stats.mean([r["jev_input_tokens_est"] for r in rs]),
            "jev_input_tokens_per_step": stats.mean([r[token_field(rs)] or 0 for r in rs]),
            "token_source": metering.TOKEN_SOURCES[token_field(rs)],
            "aux_requests_per_step": stats.mean([r["aux_requests"] for r in rs]),
            "aux_input_tokens_per_step_est": stats.mean([r["aux_input_tokens_est"] for r in rs]),
            "errors": sum(1 for r in rs if r["status"] == "error"),
        }
    base = by.get("baseline", [])
    for name in names:
        if name == "baseline" or name not in by:
            continue
        field = token_field(base + by[name])
        success = stats.paired(base, by[name], "success")
        calls = stats.paired(base, by[name], "jev_requests", relative=True)
        tokens = stats.paired(base, by[name], field, relative=True)
        out["comparisons"][name] = {"step_sr_diff": success, "jev_requests_rel": calls, "jev_tokens_rel": tokens,
                                    "token_source": metering.TOKEN_SOURCES[field],
                                    "verdict": (("PRELIMINARY (fewer than 20 tasks): " if success["tasks"] < 20 else "")
                                                + stats.verdict(success, calls, tokens, 0.05))}
    return out


def markdown(summary):
    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}%"

    def num(x):
        return "—" if x is None else f"{x:,.1f}"

    def sp(x):
        return "—" if x is None else f"{100 * x:+.1f}%"

    m = summary["manifest"]
    dataset = m.get("dataset", "multimodal")
    scope = "FULL split" if m.get("full_split") else f"{m['tasks']}-task sample"
    lines = [f"# Mind2Web ({dataset} dataset) — {m['split']}, {scope} ({m['tasks']} tasks), backend {m['backend']}", "",
             f"Jev model(s): {', '.join(summary.get('jev_models') or ['?'])} · Text helper: {m.get('text_model')} · "
             f"Token counts: {next(iter(summary['techniques'].values()), {}).get('token_source', '?')} · "
             f"Scorer: official ({OFFICIAL_SCORER.split(' @ ')[0]})", ""]
    if m["backend"] in config.BACKEND_WARNINGS:
        lines += [f"> WARNING: {config.BACKEND_WARNINGS[m['backend']]}", ""]
    agent = "Laya" if m["backend"] == "laya" else "Jev"
    if dataset != "original" or not m.get("full_split"):
        lines += ["> NOTE: published numbers below are on the FULL original splits; this run is "
                  + ("a sample" if not m.get("full_split") else "a different dataset version")
                  + ", so the comparison is indicative only.", ""]
    lines += ["## Accuracy (official Mind2Web metrics, macro average over tasks)", "",
              "| System | Element Acc | Op F1 | Step SR [95% CI] | Task SR |", "|---|---|---|---|---|"]
    for name, s in summary["techniques"].items():
        o = s["official"]
        lines.append(f"| **{agent}: {name}** | {pct(o['element_acc'])} | {pct(o['op_f1'])} | {pct(o['step_sr'])} "
                     f"[{pct(o['step_sr_ci'][0])}, {pct(o['step_sr_ci'][1])}] | {pct(o['task_sr'])} |")
    for label, ele, f1, sr, task in PUBLISHED.get(m["split"], []):
        lines.append(f"| {label} (paper) | {ele:.1f}% | {f1:.1f}% | {sr:.1f}% | {task:.1f}% |")
    if PUBLISHED.get(m["split"]):
        lines += ["", "*Paper (Deng et al. 2023, Table 2), original dataset, full split; GPT-4 was run on 50 tasks with "
                  "top-10 candidates. Fine-tuned MindAct was trained on Mind2Web; Jev was not.*"]
    lines += ["", "## Cost and consistency", "",
              "| Technique | Agree w/ baseline | Jev-free steps | Jev calls/step | Jev input tokens/step | "
              "Aux tokens/step | Recall@K | Expressible ceiling |", "|" + "---|" * 8]
    for name, s in summary["techniques"].items():
        lines.append(f"| {name} | {pct(s['agreement_with_baseline'])} | {pct(s['jev_free_steps'])} | "
                     f"{num(s['jev_requests_per_step'])} | {num(s['jev_input_tokens_per_step'])} | "
                     f"{num(s['aux_input_tokens_per_step_est'])} | {pct(s['candidate_recall_at_k'])} | "
                     f"{pct(s['expressible_ceiling'])} |")
    lines += ["", "## Secondary: lenient scoring (micro average, case/punctuation-insensitive F1)", "",
              "| Technique | Element Acc | Op F1 | Step SR | Official micro Step SR |", "|---|---|---|---|---|"]
    for name, s in summary["techniques"].items():
        lines.append(f"| {name} | {pct(s['element_accuracy'])} | {pct(s['operation_f1'])} | "
                     f"{pct(s['step_success_rate'])} | {pct(s['official']['step_sr_micro'])} |")
    if summary["comparisons"]:
        lines += ["", "## Paired vs baseline (official per-task step SR; margin 5 points)", "",
                  "| Technique | Δ step SR [95% CI] | Δ Jev calls [95% CI] | Δ Jev tokens [95% CI] | Verdict |",
                  "|---|---|---|---|---|"]
        for name, c in summary["comparisons"].items():
            def fmt(d):
                lo, hi = d["ci"]
                return f"{sp(d['estimate'])} [{sp(lo)}, {sp(hi)}]"
            lines.append(f"| {name} | {fmt(c['step_sr_diff'])} | {fmt(c['jev_requests_rel'])} | "
                         f"{fmt(c['jev_tokens_rel'])} | {c['verdict']} |")
    return "\n".join(lines) + "\n"


def rebuild_report(folder: Path):
    """Re-summarize a finished run from its saved steps and events (no model calls)."""
    folder = Path(folder)
    rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("technique") != "_marker"]
    manifest = json.loads((folder / "manifest.json").read_text())
    for r in rows:   # older runs: unanswered requests (no usage) were stored as None
        if r.get("jev_input_tokens_reported") is None and r.get("status") == "error" and "connection" in r.get(
                "error", "").lower():
            r["jev_input_tokens_reported"] = 0
    events = metering.Recorder(folder / "events.jsonl").events()
    summary = summarize(rows, manifest["techniques"])
    summary["manifest"] = manifest
    summary["jev_models"] = sorted({e["model_reported"] for e in events
                                    if e["event"] == "http" and e["backend"] == "jev" and e.get("model_reported")})
    summary["cost_totals"] = metering.summarize(events)
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (folder / "report.md").write_text(markdown(summary))
    return folder / "report.md"


def export(split, out: Path, n_tasks=None, k=50, seed=0, dataset="original"):
    """Training data for Group A / predictors: human Mind2Web steps in Jev's format (train split only)."""
    if split != "train":
        raise SystemExit("Export is restricted to the train split (test splits are for evaluation only).")
    tasks = load_tasks(split, n_tasks=n_tasks, seed=seed, dataset=dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as stream:
        for task_id, rows in tasks.items():
            for row in rows:
                converted = convert_step(row, k)
                if converted is None:
                    continue
                page, goal, history, gold = converted
                gold_actions = [a["id"] for a in page["actions"] if a["backend_node_id"] in gold["backend_node_ids"]]
                stream.write(json.dumps({"task_id": task_id, "website": row["website"], "domain": row["domain"],
                                         "goal": goal, "page": page, "history": history, "gold": gold,
                                         "gold_action_ids": gold_actions}) + "\n")
                n += 1
    return n


SPLIT_NAMES = {"test_task": "Cross-Task", "test_website": "Cross-Website", "test_domain": "Cross-Domain"}


def combined_report(root: Path, splits):
    """One table across splits in the paper's layout (official macro metrics), next to the published numbers."""
    root = Path(root)
    summaries = {sp: json.loads((root / sp / "summary.json").read_text()) for sp in splits
                 if (root / sp / "summary.json").exists()}
    if not summaries:
        return None
    first = next(iter(summaries.values()))
    m = first["manifest"]
    techniques = list(first["techniques"])
    full = all(s["manifest"].get("full_split") for s in summaries.values())
    head = "| System | " + " | ".join(f"{SPLIT_NAMES.get(sp, sp)} Ele / OpF1 / StepSR / SR" for sp in summaries) + " |"
    lines = [f"# Mind2Web ({m.get('dataset')} dataset) — official metrics, macro average over tasks", "",
             f"Jev model(s): {', '.join(sorted({x for s in summaries.values() for x in s.get('jev_models') or []}))}"
             f" · Text helper: {m.get('text_model')} · Splits: "
             + ", ".join(f"{SPLIT_NAMES.get(sp, sp)} {s['manifest']['tasks']} tasks" for sp, s in summaries.items())
             + (" (FULL)" if full else " (SAMPLED — not directly comparable to the paper)"), "", head,
             "|---|" + "---|" * len(summaries)]

    def cell(o):
        return f"{100 * o['element_acc']:.1f} / {100 * o['op_f1']:.1f} / **{100 * o['step_sr']:.1f}** / {100 * o['task_sr']:.1f}"

    agent = "Laya" if m.get("backend") == "laya" else "Jev"
    if m.get("backend") in config.BACKEND_WARNINGS:
        lines[1:1] = ["", f"> WARNING: {config.BACKEND_WARNINGS[m['backend']]}"]
    for name in techniques:
        lines.append(f"| **{agent}: {name}** | " + " | ".join(cell(s["techniques"][name]["official"])
                                                         for s in summaries.values()) + " |")
    for i, (label, *_ ) in enumerate(PUBLISHED["test_task"]):
        cells = []
        for sp in summaries:
            row = PUBLISHED.get(sp, [])[i] if i < len(PUBLISHED.get(sp, [])) else None
            cells.append(f"{row[1]:.1f} / {row[2]:.1f} / {row[3]:.1f} / {row[4]:.1f}" if row else "—")
        lines.append(f"| {label} (paper) | " + " | ".join(cells) + " |")
    lines += ["", "*Paper: Deng et al. 2023 (Mind2Web), Table 2. GPT-4 used 50 tasks per split and top-10 candidates. "
              "MindAct was fine-tuned on Mind2Web train; Jev was not.*", "",
              "| Technique | " + " | ".join(f"{SPLIT_NAMES.get(sp, sp)} Jev tokens/step" for sp in summaries) + " |",
              "|---|" + "---|" * len(summaries)]
    for name in techniques:
        lines.append(f"| {name} | " + " | ".join(f"{s['techniques'][name]['jev_input_tokens_per_step']:,.0f}"
                                               for s in summaries.values()) + " |")
    path = root / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
