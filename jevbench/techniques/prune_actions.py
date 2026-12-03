"""EXAMPLE Group B technique (cheaper calls): lexical pruning of the action list and page text before Jev sees it.

This is a deliberately simple template showing the mechanics Arya's/Rohan's pruning work plugs into. It is NOT a
tuned method. Config (via --config prune_actions=path.json or inline JSON):
    {"keep": 25, "text_chars": 1500}
"""

import re

from ..technique import Technique

CONTROL_KINDS = {"scroll", "wait", "key"}
SUBMITISH = re.compile(r"\b(search|submit|send|save|apply|add|create|confirm|continue|next|place|update|filter|book)\b",
                       re.I)


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


class PruneActions(Technique):
    name = "prune_actions"
    version = "1"
    group = "B"

    def decide(self, request, call_jev):
        keep = int(self.ctx.config.get("keep", 25))
        text_chars = int(self.ctx.config.get("text_chars", 1500))
        goal = tokens(request.task_goal or request.goal)
        actions = request.page["actions"]
        with self.ctx.local("prune_actions.score"):
            scored = []
            for a in actions:
                if a["kind"] in CONTROL_KINDS:
                    continue
                score = 2 * len(tokens(a["label"]) & goal) / max(1, len(tokens(a["label"])))
                if a["kind"] == "fill" and not a.get("value"):
                    score += 1
                if SUBMITISH.search(a["label"]):
                    score += 0.5
                scored.append((score, a["id"]))
            kept = {aid for _, aid in sorted(scored, key=lambda x: -x[0])[:keep]}
            pruned = [a for a in actions if a["kind"] in CONTROL_KINDS or a["id"] in kept]
            lines = request.page.get("text", "").split("\n")
            relevant = [ln for ln in lines if tokens(ln) & goal]
            text = "\n".join(relevant or lines)[:text_chars]
        smaller = request.replace()
        smaller.page["actions"] = pruned
        smaller.page["text"] = text
        self.ctx.log("pruned", before=len(actions), after=len(pruned), text_before=len(request.page.get("text", "")),
                     text_after=len(text))
        return call_jev(smaller)
