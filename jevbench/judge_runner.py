"""Runs the OFFICIAL Online-Mind2Web WebJudge code (pinned commit) inside its own virtualenv.

Executed as:  <judge-venv>/bin/python judge_runner.py <vendor_src> <trajectories_dir> <output_dir> <model> <workers>

Unchanged from upstream: prompts, key-point extraction, per-screenshot scoring, score threshold (3), image cap,
final-judgment prompt and label parsing (run.auto_eval / methods.webjudge_online_mind2web / utils.extract_predication).

Documented deviations (infrastructure only):
1. API-parameter adapter: reasoning models (o-series, gpt-5*, gpt-6*) reject `max_tokens` and `temperature=0`.
   For those models we send `max_completion_tokens` (= 512 visible tokens + 4096 reasoning headroom) and the
   default temperature. Other models get exactly the upstream parameters.
2. Orchestration: upstream `parallel_eval` uses fork-based multiprocessing and divides tasks by the worker count
   (it fails when tasks < workers). We call the same per-task `auto_eval` from a thread pool, one task per call.
3. Usage logging: token usage of every judge call is appended to <output_dir>/judge_usage.jsonl.
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")


def main():
    vendor_src, trajectories, output, model_name, workers = sys.argv[1:6]
    sys.path.insert(0, vendor_src)
    import backoff
    import utils
    from openai import APIConnectionError, APIError, RateLimitError

    usage_lock = threading.Lock()
    usage_path = Path(output) / "judge_usage.jsonl"
    usage_path.parent.mkdir(parents=True, exist_ok=True)

    @backoff.on_exception(backoff.expo, (APIError, RateLimitError, APIConnectionError), max_tries=3)
    def generate(self, messages, max_new_tokens=512, temperature=0, model=None, **kwargs):
        name = model or self.model
        if name.startswith(REASONING_PREFIXES):
            params = {"max_completion_tokens": max_new_tokens + 4096}
        else:
            params = {"max_tokens": max_new_tokens, "temperature": temperature}
        response = self.client.chat.completions.create(model=name, messages=messages, **params, **kwargs)
        usage = response.usage.model_dump() if response.usage else None
        with usage_lock, usage_path.open("a") as stream:
            stream.write(json.dumps({"model": name, "usage": usage}) + "\n")
        return [choice.message.content for choice in response.choices]

    utils.OpenaiEngine.generate = generate
    import run  # noqa: E402  (upstream module; must import after the adapter is installed)

    args = argparse.Namespace(mode="WebJudge_Online_Mind2Web_eval", model=model_name, trajectories_dir=trajectories,
                              output_path=output, score_threshold=3)
    engine = utils.OpenaiEngine(model=model_name)
    task_dirs = sorted(d.name for d in Path(trajectories).iterdir() if d.is_dir())
    labels, lock = [], threading.Lock()
    errors = {}

    def one(task_dir):
        try:
            run.auto_eval(args, [task_dir], labels, lock, engine)
        except Exception as error:  # noqa: BLE001 - recorded; the episode becomes UNVERIFIED, never a pass
            errors[task_dir] = f"{type(error).__name__}: {error}"

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(task_dirs) or 1))) as pool:
        list(pool.map(one, task_dirs))
    (Path(output) / "judge_errors.json").write_text(json.dumps(errors, indent=1))
    print(f"judged {len(task_dirs) - len(errors)} / {len(task_dirs)}; errors: {len(errors)}")


if __name__ == "__main__":
    main()
