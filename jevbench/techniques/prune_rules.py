"""Group B: model-free pruning. Keeps each dropdown's options that best match the goal, then calls Jev.

Config: {"options_kept": 3, "text_chars": null}. `text_chars: N` also cuts the page text to N characters. It saves
about 10 more points of Jev tokens but changes Jev's choice on about 13 more steps in 100 than Jev's own run-to-run
variation, so it is off by default. Results: experiments/prune_llm.md.
"""

import re

from ..technique import Technique


def words(text):
    return set(re.findall(r"[a-z]+|\d+", str(text).lower().replace(":00", "")))


def keep_best_options(actions, goal, n):
    goal_words = words(goal)

    def match(a):
        option = words(a.get("value"))
        return len(option & goal_words) / max(1, len(option))

    by_node = {}
    for position, a in enumerate(actions):
        if a["kind"] == "select":
            by_node.setdefault(a["node"], []).append((-match(a), position))
    kept = {position for options in by_node.values() for _, position in sorted(options)[:n]}
    return [a for position, a in enumerate(actions) if a["kind"] != "select" or position in kept]


class PruneRules(Technique):
    name = "prune_rules"
    version = "1"
    group = "B"
    defaults: dict = {"options_kept": 3, "text_chars": None}

    def decide(self, request, call_jev):
        cfg = {**self.defaults, **self.ctx.config}
        smaller = request.replace()
        with self.ctx.local(self.name):
            if cfg.get("options_kept") is not None:
                smaller.page["actions"] = keep_best_options(smaller.page["actions"], request.task_goal or request.goal,
                                                            int(cfg["options_kept"]))
            if cfg.get("text_chars") is not None:
                smaller.page["text"] = smaller.page.get("text", "")[: int(cfg["text_chars"])]
        return call_jev(smaller)
