"""Calibration: run the authors' MindAct model through the authors' evaluation code on OUR Mind2Web data pipeline.

Executed with the separate MindAct virtualenv (torch/transformers):
    .runtime/mindact/venv/bin/python jevbench/calibrate_mindact.py <split> <model> <out_dir> [limit_tasks]

If the official metrics reproduce the paper's Table 2 for that model, our data loading, candidate ranks and scoring are
faithful, so Jev's numbers from the same pipeline are comparable to published results.

Samples are rebuilt from the slim step cache: positive candidates come from the data; negatives are all other ranked
candidates (the candidate-score file ranks every candidate of every step), each with its official rank. The official
evaluator shuffles candidates without a seed; we seed Python's RNG (123, the repo's config seed) for reproducibility.
"""

import json
import os
import pickle
import random
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / ".runtime" / "mindact" / "vendor" / "src"
CACHE = ROOT / ".runtime" / "datasets" / "mind2web_original" / "cache"
SCORES = ROOT / ".runtime" / "datasets" / "mind2web" / "scores_all_data.pkl"


def main():
    split, model_name, out_dir = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # The official dataloader imports `datasets` only to read raw files, which we do ourselves.
    sys.modules["datasets"] = types.SimpleNamespace(load_dataset=None)
    sys.path.insert(0, str(VENDOR / "action_prediction"))
    sys.path.insert(0, str(VENDOR))
    from metric import ActionEvaluatorMultiChoice

    with SCORES.open("rb") as stream:
        candidate_ranks = pickle.load(stream)["ranks"]
    samples, task_order = [], []
    for line in (CACHE / f"{split}.jsonl").open():
        row = json.loads(line)
        if row["annotation_id"] not in task_order:
            if limit and len(task_order) >= limit:
                continue
            task_order.append(row["annotation_id"])
        ranks = candidate_ranks[f"{row['annotation_id']}_{row['action_uid']}"]
        pos_ids = [json.loads(c)["backend_node_id"] for c in row["pos_candidates"]]
        samples.append({
            "website": row["website"], "confirmed_task": row["confirmed_task"], "annotation_id": row["annotation_id"],
            "previous_actions": row["action_reprs"][: int(row["target_action_index"])],
            "action_uid": row["action_uid"], "operation": json.loads(row["operation"]),
            "pos_candidates": [{"backend_node_id": b, "rank": ranks[b]} for b in pos_ids],
            "neg_candidates": [{"backend_node_id": b, "rank": r} for b, r in ranks.items() if b not in pos_ids],
            "cleaned_html": row["cleaned_html"],
        })
    device = os.environ.get("MINDACT_DEVICE", "cpu")
    tokenizer_name = {"osunlp/MindAct_ActionPrediction_flan-t5-xl": "google/flan-t5-xl",
                      "osunlp/MindAct_ActionPrediction_flan-t5-large": "google/flan-t5-large",
                      "osunlp/MindAct_ActionPrediction_flan-t5-base": "google/flan-t5-base"}[model_name]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, low_cpu_mem_usage=True).to(device).eval()
    random.seed(123)
    dataset = types.SimpleNamespace(data=samples, max_context_len=512)
    started = time.time()
    with torch.no_grad():
        result = ActionEvaluatorMultiChoice(tokenizer).evaluate_dataset(
            dataset, model, top_k=50, output_path=str(out), name=split)
    result = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in result.items()}
    result.update(split=split, model=model_name, tasks=len(task_order), steps=len(samples), device=device,
                  seconds=round(time.time() - started))
    (out / f"{split}_calibration.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: result[k] for k in ("marco_element_acc", "marco_action_f1", "marco_step_acc", "tasks",
                                             "steps", "seconds")}, default=str))


if __name__ == "__main__":
    main()
