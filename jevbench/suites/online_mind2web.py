"""Online-Mind2Web (OSU NLP, COLM 2025): 300 real tasks on 136 live websites, judged by WebJudge.

The dataset is gated on Hugging Face: accept the terms at huggingface.co/datasets/osunlp/Online-Mind2Web and put
HF_TOKEN in .env. Task definitions are downloaded once into .runtime/datasets/ and their hash is recorded.

Subsets:
  v1-100  - the team's frozen evaluation subset: 100 tasks, stratified by the dataset's own difficulty level in
            proportion to the full set (27 easy / 47 medium / 26 hard), seed 0. IDs are committed in
            suites/data/online_mind2web_subset_v1.json so every run uses exactly the same tasks.
  all     - all 300 tasks.

Online-Mind2Web has no train/dev split. It is ONLY for frozen test runs; develop on Mind2Web train/dev data.
"""

import hashlib
import json
import random
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .. import config

DATASET_URL = "https://huggingface.co/datasets/osunlp/Online-Mind2Web/resolve/main/Online_Mind2Web.json"
CACHE = config.RUNTIME / "datasets" / "Online_Mind2Web.json"
SUBSET_FILE = Path(__file__).with_name("data") / "online_mind2web_subset_v1.json"


def download(force=False) -> Path:
    if CACHE.exists() and not force:
        return CACHE
    token = config.setting("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing. Accept the dataset terms at "
                         "https://huggingface.co/datasets/osunlp/Online-Mind2Web and add HF_TOKEN to .env")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DATASET_URL, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        CACHE.write_bytes(response.read())
    return CACHE


def raw_tasks():
    path = download()
    data = json.loads(path.read_text())
    return data, hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def make_subset(data, n=100, seed=0):
    """Proportional stratification by level; deterministic."""
    rng = random.Random(seed)
    by_level = {}
    for t in sorted(data, key=lambda t: t["task_id"]):
        by_level.setdefault(t["level"], []).append(t["task_id"])
    total = len(data)
    quotas = {lvl: round(n * len(ids) / total) for lvl, ids in by_level.items()}
    while sum(quotas.values()) != n:   # fix rounding
        lvl = max(by_level, key=lambda k: len(by_level[k]))
        quotas[lvl] += 1 if sum(quotas.values()) < n else -1
    picked = []
    for lvl in sorted(by_level):
        picked += rng.sample(by_level[lvl], quotas[lvl])
    return sorted(picked), quotas


def convert(t, dataset_hash):
    domain = urlsplit(t["website"]).netloc.removeprefix("www.")
    return {
        "id": f"om2w.{t['task_id']}",
        "source_id": t["task_id"],
        "suite": "online_mind2web",
        "app": domain,
        "template": f"om2w.{t['task_id']}",
        "split": "test",
        "generalization": "live",
        "difficulty": t.get("level"),
        "goal": t["confirmed_task"],
        "start_url": t["website"],
        "reference_length": int(t.get("reference_length") or 1),
        "oracle_steps": int(t.get("reference_length") or 0) or None,
        "live": True,
        "answer_step": True,
        "dataset_hash": dataset_hash,
        "eval": {"checks": [{"type": "judge", "method": "WebJudge_Online_Mind2Web_eval"}]},
        "tags": [t.get("level", "")],
    }


def load(subset="v1-100"):
    data, digest = raw_tasks()
    by_id = {t["task_id"]: t for t in data}
    if subset == "all":
        ids = sorted(by_id)
    else:
        frozen = json.loads(SUBSET_FILE.read_text())
        ids = frozen["task_ids"]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} subset tasks are no longer in the dataset (it was updated). "
                             f"Create a new subset version; do not silently substitute. Missing: {missing[:3]}")
    return [convert(by_id[i], digest) for i in ids]
