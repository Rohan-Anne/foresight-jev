"""Group A technique (fewer calls): replay workflow programs induced from Jev's own successful TRAIN episodes.

ActionEngine-style (arXiv 2602.20502) program execution, but the programs are learned rather than hand-written:
* Build (offline, `./jb programs build <train-campaign>`): every successful train trajectory becomes a goal skeleton
  plus a program. Strings the trajectory used that also appear in the goal (typed text, select options, link text)
  become slots, so `Add 2 of the product "Lamp" ...` yields `Add {1} of the product "{0}" ...` and steps like
  fill "Search products" = {0}. No-op actions (page did not change) are dropped. Demos of one skeleton that disagree
  at a step turn that step into a Jev step.
* Run: the goal is matched against the skeletons; the most specific match binds the slots. Each bound value must
  start like the values that slot was learned from (uppercase, lowercase or digit), so "the capital city of X" does
  not pass for an article title learned from "Port Amsel". Program steps execute as
  action plans without Jev calls, with fill values taken from the bound slots. A step that the harness cannot
  re-find is resolved here (case-insensitive, any digits); a step that still does not resolve, or a Jev step, is
  decided by Jev. When the program completes, the episode ends without asking Jev for DONE. After `max_misses`
  consecutive Jev fallbacks that do not match the program, the program is abandoned and plain Jev takes over.
Config: {"programs": "programs.json", "max_misses": 3}
"""

import json
import re
from collections import Counter, defaultdict

from ..technique import TERMINAL, Technique, act, done

NO_FILL = {"model": "workflow_programs", "latency_ms": 0, "usage": {}}
SLOT = re.compile(r"\{(\d+)\}")


def bounded(text):
    return r"(?<!\w)" + re.escape(text) + r"(?!\w)"


def option_text(label):
    return label.split(" → ", 1)[1] if " → " in label else None


def shared_phrase(label, goal):
    words, lower = label.split(), goal.lower()
    for size in range(len(words), 1, -1):
        for start in range(len(words) - size + 1):
            phrase = " ".join(words[start:start + size])
            if re.search(bounded(phrase.lower()), lower):
                return phrase
    return None


def induce(goal, steps):
    """(skeleton, program) for one successful trajectory. Steps are dicts with kind, label, role, value, text."""
    candidates = []
    for step in steps:
        if step["kind"] == "fill":
            candidates.append(step.get("text"))
        elif step["kind"] == "select":
            candidates += [step.get("value"), option_text(step["label"])]
        elif step.get("role") == "link":
            candidates.append(step["label"])
    candidates = sorted({c for c in candidates if c and c.strip()}, key=len, reverse=True)
    candidates += [p for s in steps if s["kind"] == "click" and (p := shared_phrase(s["label"], goal))]
    spans, slots = [], []
    for value in candidates:
        if any(value.lower() == s.lower() for s in slots):
            continue
        found = re.search(bounded(value.lower()), goal.lower())
        if not found or any(found.start() < e and s < found.end() for s, e, _ in spans):
            continue
        spans.append((found.start(), found.end(), len(slots)))
        slots.append(goal[found.start():found.end()])
    skeleton, cursor = "", 0
    for start, end, index in sorted(spans):
        skeleton += goal[cursor:start].replace("{", "{{").replace("}", "}}") + "{" + str(index) + "}"
        cursor = end
    skeleton += goal[cursor:].replace("{", "{{").replace("}", "}}")

    order = sorted(range(len(slots)), key=lambda i: -len(slots[i]))
    pattern = re.compile("|".join(f"(?P<s{i}>{bounded(slots[i])})" for i in order), re.I) if slots else None

    def template(text):
        if not text or pattern is None:
            return text
        return pattern.sub(lambda m: "{" + m.lastgroup[1:] + "}", text)

    program = [{"kind": s["kind"], "role": s.get("role"), "label": template(s["label"]),
                "value": template(s.get("value")) if s["kind"] == "select" else None,
                "text": template(s.get("text")) if s["kind"] == "fill" else None} for s in steps]
    return skeleton, program, slots


def shape(value):
    first = value.strip()[:1]
    return "upper" if first.isupper() else "lower" if first.islower() else "digit" if first.isdigit() else "other"


def merge(programs, slot_values):
    """One program per skeleton: steps the demos disagree on become Jev steps. Slot shapes are those learned."""
    lengths = Counter(len(p) for p in programs)
    length = max(lengths, key=lambda n: (lengths[n], -n))
    same = [p for p in programs if len(p) == length]
    merged = []
    for steps in zip(*same):
        first = steps[0]
        merged.append(first if all(s == first for s in steps) else {"jev": True, "kind": first["kind"],
                                                                    "role": first["role"]})
    shapes = defaultdict(set)
    for values in slot_values:
        for index, value in enumerate(values):
            shapes[str(index)].add(shape(value))
    return {"support": len(same), "program": merged, "slot_shapes": {k: sorted(v) for k, v in shapes.items()}}


def skeleton_regex(skeleton):
    parts = re.split(r"(\{\d+\})", skeleton.replace("{{", "\0").replace("}}", "\1"))
    out = ""
    for part in parts:
        match = SLOT.fullmatch(part)
        out += (f"(?P<s{match.group(1)}>.+?)" if match
                else re.escape(part.replace("\0", "{").replace("\1", "}")))
    return re.compile(out)


def literal_length(skeleton):
    return len(SLOT.sub("", skeleton))


def bind(text, slots):
    return SLOT.sub(lambda m: slots.get(m.group(1), m.group(0)), text) if text else text


def trajectory(folder):
    """Executed, page-changing actions of one episode as program steps (kind, label, role, value, text)."""
    lines = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    chosen = []
    for line in lines:
        choice = line["decision"]["choice"]
        if choice in TERMINAL:
            continue
        action = next((a for a in line["page"]["actions"] if a["id"] == choice), None)
        if action is not None:
            chosen.append(action)
    history = lines[-1]["history"] if lines else []
    if len(history) != len(chosen) or any(h["action"] != a["label"] for h, a in zip(history, chosen)):
        return None
    return [{"kind": a["kind"], "label": a["label"], "role": a.get("role"), "value": a.get("value"),
             "text": h.get("text")}
            for a, h in zip(chosen, history)
            if a["kind"] in ("click", "fill", "select") and h.get("page_changed") is not False]


def build(episode_dirs, out_path):
    """Programs from successful TRAIN episodes (each a folder with result.json and steps.jsonl)."""
    groups, used = defaultdict(list), 0
    for folder in episode_dirs:
        result = json.loads((folder / "result.json").read_text())
        if result.get("split") != "train" or not result.get("success") or result.get("warmup"):
            continue
        steps = trajectory(folder)
        if not steps:
            continue
        goal = json.loads((folder / "steps.jsonl").read_text().splitlines()[0])["task_goal"]
        skeleton, program, slots = induce(goal, steps)
        groups[skeleton].append((program, slots))
        used += 1
    entries = {skeleton: merge([p for p, _ in demos], [s for _, s in demos]) for skeleton, demos in groups.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"source_episodes": used, "programs": entries}, indent=1))
    return used, len(entries)


class WorkflowPrograms(Technique):
    name = "workflow_programs"
    version = "3"
    group = "A"
    requires = frozenset({"action_plans"})

    def __init__(self, ctx):
        super().__init__(ctx)
        path = ctx.resources / ctx.config.get("programs", "programs.json")
        self.library = json.loads(path.read_text())["programs"] if path.exists() else {}
        if not path.exists():
            ctx.log("programs_missing", path=str(path))
        self.max_misses = int(ctx.config.get("max_misses", 3))
        self.program, self.slots, self.index, self.misses, self.pending = None, {}, 0, 0, None

    def on_episode_start(self, info):
        matches = []
        for skeleton, entry in self.library.items():
            found = skeleton_regex(skeleton).fullmatch(info.goal)
            if found and all(shape(value) in entry["slot_shapes"][key[1:]]
                             for key, value in found.groupdict().items()):
                matches.append((literal_length(skeleton), entry["support"], skeleton, found))
        if not matches:
            self.ctx.log("no_program")
            return
        _, _, skeleton, found = max(matches, key=lambda m: (m[0], m[1]))
        self.slots = {key[1:]: value for key, value in found.groupdict().items()}
        self.program = [self.bound(step) for step in self.library[skeleton]["program"]]
        self.ctx.log("program", skeleton=skeleton, slots=self.slots, steps=len(self.program))

    def bound(self, step):
        if step.get("jev"):
            return step
        return {**step, "label": bind(step["label"], self.slots), "value": bind(step.get("value"), self.slots),
                "text": bind(step.get("text"), self.slots)}

    def resolve(self, step, page):
        pattern = re.compile(re.sub(r"\d+", r"\\d+", re.escape(step["label"])), re.I)
        hits = [a for a in page["actions"]
                if a["kind"] == step["kind"] and a.get("role") == step["role"] and pattern.fullmatch(a["label"])
                and (step["kind"] != "select" or str(a.get("value", "")).lower() == str(step["value"]).lower())]
        return hits[0] if len(hits) == 1 else None

    def queue(self):
        steps = []
        for step in self.program[self.index:]:
            if step.get("jev") or len(steps) == 10:
                break
            steps.append({k: step[k] for k in ("kind", "label", "role", "value", "text")})
        return steps

    def expect(self, action, step):
        self.pending = (action["label"], step["text"]) if action["kind"] == "fill" and step.get("text") else None

    def decide(self, request, call_jev):
        if self.program is None:
            return call_jev(request)
        if self.index >= len(self.program):
            self.ctx.log("program_done")
            return done(source=self.name)
        step = self.program[self.index]
        action = None if step.get("jev") else self.resolve(step, request.page)
        if action is not None:
            self.misses, self.index = 0, self.index + 1
            self.expect(action, step)
            return {**act(action, source=self.name), "plan": self.queue()}
        decision = call_jev(request)
        if decision["choice"] in TERMINAL:
            return decision
        chosen = request.action(decision["choice"])
        if chosen and chosen["kind"] == step["kind"] and chosen.get("role") == step["role"]:
            self.misses, self.index = 0, self.index + 1
            self.expect(chosen, step)
            return {**decision, "plan": self.queue()}
        self.misses += 1
        self.pending = None
        if self.misses >= self.max_misses:
            self.ctx.log("program_abandoned", at=self.index)
            self.program = None
        return decision

    def continue_plan(self, step, action, request):
        self.index += 1
        self.expect(action, step)
        return True

    def fill_text(self, context, call_text):
        if self.pending and context["field"]["label"] == self.pending[0]:
            value, self.pending = self.pending[1], None
            return value, NO_FILL
        return call_text(context)
