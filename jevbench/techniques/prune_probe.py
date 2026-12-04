"""Group B probe (cheaper calls): minimal, controlled reductions of what Jev sees, one at a time.

Port of the Foresight UI-prediction sensitivity tests (laya-laptop/foresight, experiment E3) to jevbench. Each probe
removes or coarsens ONE part of the observation and asks Jev as usual, so `./jb compare` measures, per part:
  * how many input tokens it costs (Jev tokens/step vs baseline), and
  * how much Jev depends on it (agreement with baseline, step SR vs the human).
That tells a pruner which parts are cheap to drop, and tells a UI predictor which parts it must get right.

Unlike the Laya version, the element Jev would pick is NOT protected (a real technique cannot know it), so dropped
elements can include the target: that is the realistic cost of pruning blindly.

Config (all optional; default = plain Jev):
    {"drop": 0.3,          # drop this share of clickable/fill/select elements, uniformly at random (seeded)
     "text": "empty",      # page text: "keep" | "empty" | <int> = keep the first N characters
     "label_chars": 20,    # truncate element labels to N characters
     "shuffle": true}      # shuffle element order (token-neutral control: does Jev use document order?)
Fixed variants for one-shot comparisons are in `prune_probe_variants.py`.
"""

import hashlib
import random

from ..technique import Technique

TARGET_KINDS = {"click", "fill", "select"}


def apply_probe(request, cfg, rng):
    """A reduced copy of `request` (the original is untouched) plus a small record of what changed."""
    smaller = request.replace()
    page = smaller.page
    actions = page["actions"]
    before = {"actions": len(actions), "text": len(page.get("text", "")),
              "label_chars": sum(len(a.get("label", "")) for a in actions)}
    drop = float(cfg.get("drop", 0) or 0)
    if drop > 0:
        actions = [a for a in actions if a["kind"] not in TARGET_KINDS or rng.random() >= drop]
    label_chars = cfg.get("label_chars")
    if label_chars:
        for a in actions:
            a["label"] = a.get("label", "")[: int(label_chars)]
    if cfg.get("shuffle"):
        targets = [a for a in actions if a["kind"] in TARGET_KINDS]
        rng.shuffle(targets)
        controls = [a for a in actions if a["kind"] not in TARGET_KINDS]
        actions = targets + controls
    text = cfg.get("text", "keep")
    if text == "empty":
        page["text"] = ""
    elif isinstance(text, int) or (isinstance(text, str) and text.isdigit()):
        page["text"] = page.get("text", "")[: int(text)]
    page["actions"] = actions
    after = {"actions": len(actions), "text": len(page.get("text", "")),
             "label_chars": sum(len(a.get("label", "")) for a in actions)}
    return smaller, {"before": before, "after": after}


class PruneProbe(Technique):
    name = "prune_probe"
    version = "1"
    group = "B"
    defaults: dict = {}

    def decide(self, request, call_jev):
        cfg = {**self.defaults, **self.ctx.config}
        # A per-step seed (technique, seed, page, step) so a variant drops the same elements whenever it is re-run,
        # independently of how many steps other techniques processed first.
        key = f"{self.name}|{self.ctx.seed}|{request.page.get('url')}|{request.step}|{request.task_goal}"
        rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
        with self.ctx.local(f"{self.name}.apply"):
            smaller, change = apply_probe(request, cfg, rng)
        self.ctx.log("probe", config=cfg, **change)
        return call_jev(smaller)
