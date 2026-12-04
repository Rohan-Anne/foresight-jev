"""A small LLM removes elements that cannot be the next step before Jev sees the action list (Rohan, Group B).

Jev bills each listed action at roughly 106 input tokens (fit on results/baseline-test_task-100), so the action
list is most of a Jev call. The pruner sees the goal, recent actions and one compact line per element, and names
the elements to drop ("drop" mode) or to keep ("keep" mode). Decisions are per element: all actions on a node are
kept or dropped together. If the pruner's answer cannot be used, nothing is pruned and the failure is logged.

An optional rule stage runs first, without a model: `options_kept: N` keeps each dropdown's N options that best
match the goal (dropdown options are ~18% of Jev's tokens at k=50, but the human picks one on only ~4% of steps).
`mode: "none"` runs the rule stage alone.

`prompt: "guided"` adds guidance from the failure analysis of word matching on train: about half of the human's
clicks share no words with the goal (navigation such as "My flights", "Baggage info", "Sort by"), and those were
the elements word matching dropped.

Config: {"mode": "drop" | "keep" | "none", "prompt": "basic" | "guided", "options_kept": null, "model": null,
         "max_options": 8,
         "label_chars": 80, "history": 5, "context_tokens": 4096, "answer_tokens": 1024}

`context_tokens` must match the pruner server's context window. Ollama silently truncates longer prompts (losing
the goal), so a prompt that may not fit is refused and logged as a pruner failure instead of being sent.
"""

import json
import re

from ..technique import Technique
from .prune_rules import keep_best_options

PRUNABLE_KINDS = {"click", "fill", "select"}

INSTRUCTIONS = {
    "drop": ("You help a web agent by removing page elements it certainly will not use for its NEXT action. "
             "List only elements that cannot be the next step toward the goal. When unsure, do not list it. "
             'Answer with JSON: {"drop": [element numbers]}'),
    "keep": ("You help a web agent by choosing which page elements it might use for its NEXT action. "
             "List every element that could plausibly be the next step toward the goal. When unsure, include it. "
             'Answer with JSON: {"keep": [element numbers]}'),
}


GUIDANCE = ("Many correct next steps share no words with the goal: navigation links, tabs, menus, category links, "
            "search boxes, filters, sort options, date pickers and autocomplete suggestions often lead toward the goal "
            "indirectly. Keep any element that could plausibly start or continue a path to the goal. Elements that "
            "are usually safe to drop: footer, legal, social media, cookie, help and careers links, ads, and "
            "unrelated product categories or account settings.")


def elements(actions):
    groups = {}
    for a in actions:
        if a["kind"] in PRUNABLE_KINDS:
            groups.setdefault(a["node"], []).append(a)
    return list(groups.values())


def describe(index, group, max_options, label_chars):
    first = group[0]
    kinds = sorted({a["kind"] for a in group})
    label = first["label"].split(" → ")[0][:label_chars]
    line = f"[{index}] {first.get('role') or first['kind']}: {label}"
    value = first.get("current_value", first.get("value")) if first["kind"] != "select" else first.get(
        "current_value")
    if value:
        line += f' (value="{str(value)[:40]}")'
    if "select" in kinds:
        options = [a["value"] for a in group if a["kind"] == "select"]
        shown = ", ".join(str(o)[:30] for o in options[:max_options])
        more = f", +{len(options) - max_options} more" if len(options) > max_options else ""
        line += f" options: {shown}{more}"
    elif "fill" in kinds:
        line += " (text field)"
    return line


def history_lines(history, limit):
    lines = []
    for h in history[-limit:]:
        text = h.get("action") or h.get("text") or ""
        if text:
            lines.append(f"- {str(text)[:120]}")
    return lines


def parse_indices(content, key, count):
    match = re.search(r"\{.*\}", content or "", re.S)
    if not match:
        raise ValueError(f"no JSON object in pruner answer: {content!r:.200}")
    values = json.loads(match.group(0)).get(key)
    if not isinstance(values, list):
        raise ValueError(f"pruner answer has no {key!r} list: {content!r:.200}")
    numbers = {int(s) for s in (str(v).strip("[] ") for v in values) if s.isdigit()}
    return {n for n in numbers if 1 <= n <= count}


class PruneLlm(Technique):
    name = "prune_llm"
    version = "1"
    group = "B"

    def prune(self, request):
        cfg = self.ctx.config
        mode = cfg.get("mode", "drop")
        actions = request.page["actions"]
        if cfg.get("options_kept") is not None:
            actions = keep_best_options(actions, request.task_goal or request.goal, int(cfg["options_kept"]))
        groups = elements(actions)
        if mode == "none" or not groups:
            return actions, {"elements_before": len(groups), "elements_after": len(groups)}
        listing = [describe(i + 1, g, int(cfg.get("max_options", 8)), int(cfg.get("label_chars", 80)))
                   for i, g in enumerate(groups)]
        recent = history_lines(request.history, int(cfg.get("history", 5)))
        prompt = "\n".join([f"GOAL: {request.task_goal or request.goal}",
                            f"PAGE: {request.page.get('title', '')} ({request.page.get('url', '')})",
                            "RECENT ACTIONS:", *(recent or ["- none"]),
                            "ELEMENTS:", *listing])
        answer_tokens = int(cfg.get("answer_tokens", 1024))
        system = INSTRUCTIONS[mode] + (" " + GUIDANCE if cfg.get("prompt", "basic") == "guided" else "")
        prompt_tokens = (len(system) + len(prompt)) / 3 + 50
        if prompt_tokens + answer_tokens > int(cfg.get("context_tokens", 4096)):
            raise ValueError(f"prompt (~{prompt_tokens:.0f} tokens) + answer ({answer_tokens}) exceeds context_tokens")
        response = self.ctx.llm([{"role": "system", "content": system},
                                 {"role": "user", "content": prompt}],
                                model=cfg.get("model"), tag="aux:pruner", max_tokens=answer_tokens)
        chosen = parse_indices(response["choices"][0]["message"]["content"], mode, len(groups))
        keep_index = chosen if mode == "keep" else set(range(1, len(groups) + 1)) - chosen
        kept_nodes = {groups[i - 1][0]["node"] for i in keep_index}
        actions = [a for a in actions if a["kind"] not in PRUNABLE_KINDS or a["node"] in kept_nodes]
        return actions, {"elements_before": len(groups), "elements_after": len(kept_nodes)}

    def decide(self, request, call_jev):
        smaller = request.replace()
        try:
            smaller.page["actions"], info = self.prune(request)
        except Exception as error:  # noqa: BLE001 - the pruner failing must not change Jev's input; it is logged
            self.ctx.log("pruner_failed", error=f"{type(error).__name__}: {error}")
            return call_jev(request)
        self.ctx.log("pruned", before=len(request.page["actions"]), after=len(smaller.page["actions"]), **info)
        return call_jev(smaller)
