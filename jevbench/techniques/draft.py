"""Draft-then-Jev: one cheap draft call both PRUNES what Jev sees (Group B) and, when it is confident, SKIPS Jev (A).

This is the Foresight pruning + prediction loop as a jevbench technique:

    draft = cheap_model(page)                       # one call: a score for every element + a proposed action
    if accept and draft is confident:   return draft's action     (no Jev call; never DONE/BLOCKED)
    pruned = top-`keep` elements by draft score + all controls (+ optional text cut)
    decision = Jev(pruned)
    if rescue and Jev is unsure on the pruned page:  decision = Jev(full page)   (rare second call)

Jev cannot tell that its answer was pruned away: if it confidently picks a wrong element from the shortlist, rescue
does not fire. The guard against that is on the draft side: `keep_mass` prunes only when the draft's probability
is concentrated, and sends the full page when it is spread out.

Drafters (config "drafter"):
  * "laya"    - Laya (0.3B, local) speaking the same /v1/systemone protocol as Jev. Its probabilities over every
                operation and every target head give the element scores; its top answer is the proposal.
                This is the intended setting: Jev is the policy, Laya the cheap drafter.
  * "chat"    - a small OpenAI-compatible chat model (default qwen2.5:0.5b via the text helper) asked for a ranking
                and a choice. For runs where Laya itself stands in for Jev (drafting with the policy is circular).
  * "lexical" - word overlap with the goal (no model). Ranking only: it never proposes, so it cannot skip Jev.

Every draft call is metered as `aux` (HTTP through the harness client) or `local_model`, so its cost is reported
next to the Jev savings. Thresholds are fixed per variant BEFORE test runs (see experiments/draft_then_jev.md);
calibrating them is done on the train split only.

Config:
    {"drafter": "laya", "draft_url": "http://127.0.0.1:8791", "chat_model": "qwen2.5:0.5b",
     "keep": 15,            # elements (by node) Jev sees; null = no pruning. With keep_mass: the most it may keep
     "keep_mass": 0.95,     # adaptive: keep the fewest elements holding 95% of the draft's probability; if that
                            #   needs more than `keep`, the draft is unsure and nothing is pruned on that step
     "text_chars": null,    # cut page text to N chars; null = keep
     "accept": 0.9,         # skip Jev when P(op) * P(target) >= accept; null = never skip
     "rescue": 0.5}         # re-ask Jev on the full page if its confidence on the pruned page < rescue; null = off
"""

import json
import os
import re
from urllib.parse import urlsplit

from ..metering import purpose
from ..technique import Technique, act

TARGET_KINDS = {"click": "CLICK", "fill": "TYPE_TEXT", "select": "SELECT"}
DEFAULT_DRAFT_URL = "http://127.0.0.1:8791"


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


# --------------------------------------------------------------------------------------------- drafters
def systemone_body(page, goal, history, model_name):
    """The exact question set upstream jev_ultrafast.model.choose sends (pinned 86e0096), plus the id maps."""
    from jev_ultrafast.model import action_space
    from jev_ultrafast.questions import NEXT_ACTION, TARGET

    elements, targets, controls = action_space(page["actions"])
    labels = {"CLICK": "Click an element, button, menu option, autocomplete suggestion, or calendar day.",
              "TYPE_TEXT": "Enter or replace text in an editable field. A small LLM will supply the value from the goal.",
              "SELECT": "Select an observed dropdown value."}
    operations = {key: labels[key] for key in targets}
    operations.update({key: value["label"] for key, value in controls.items()})
    operations.update(DONE="Every requirement is visibly satisfied.", BLOCKED="No supported operation can progress.")
    questions = {"operation": {"type": "choice", "criteria": operations,
                               "instructions": {"goal": goal, "rules": NEXT_ACTION}}}
    for operation, candidates in targets.items():
        questions[operation.lower() + "_target"] = {
            "type": "choice",
            "criteria": {index: {"element": f"[{index}] {a['label']}",
                                 "current_value": a.get("current_value", a.get("value", "")),
                                 **{k: a[k] for k in ("role", "checked", "selected", "expanded") if k in a}}
                         for index, a in candidates.items()},
            "instructions": {"goal": goal, "operation": operation, "rules": [NEXT_ACTION, TARGET]}}
    body = {"model": model_name,
            "state": {"page": {k: page.get(k, "") for k in ("url", "title", "text")}, "elements": elements,
                      "recent_actions": [{k: h.get(k) for k in ("action", "kind", "text", "page_changed")}
                                         for h in history[-10:]]},
            "questions": questions}
    return body, targets, controls


def draft_systemone(request, url, model_name="laya"):
    """Scores {action_id: P(op) * P(target | op)} and a proposal from one /v1/systemone call (metered as aux)."""
    from jev_ultrafast import model

    body, targets, controls = systemone_body(request.page, request.goal, request.history, model_name)
    import httpx

    try:
        with purpose("aux:draft"):
            response = model.CLIENT.post(url.rstrip("/") + "/v1/systemone", json=body,
                                         headers={"Authorization": "Bearer draft"})
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise RuntimeError(f"Laya drafter not reachable at {url} ({type(error).__name__}). Start it first: see "
                           "experiments/draft_then_jev.md, 'Running it'.") from None
    answers = response.json()["answers"]
    op_probs = answers["operation"]["probabilities"]
    scores = {}
    for operation, candidates in targets.items():
        head = answers.get(operation.lower() + "_target") or {}
        probs = head.get("probabilities", {})
        for index, action in candidates.items():
            scores[action["id"]] = op_probs.get(operation, 0) * probs.get(index, 0)
    operation = answers["operation"]["choice"]
    proposal = None
    if operation in targets:
        head = answers[operation.lower() + "_target"]
        action = targets[operation][head["choice"]]
        proposal = {"id": action["id"], "operation": operation, "op_conf": answers["operation"]["confidence"],
                    "target_conf": head["confidence"]}
    else:
        proposal = {"id": controls[operation]["id"] if operation in controls else operation, "operation": operation,
                    "op_conf": answers["operation"]["confidence"], "target_conf": 1.0}
    return scores, proposal


def draft_lexical(request):
    goal = tokens(request.task_goal or request.goal)
    scores = {}
    for a in request.page["actions"]:
        if a["kind"] in TARGET_KINDS:
            label = tokens(a.get("label", ""))
            scores[a["id"]] = 2 * len(label & goal) / max(1, len(label)) + (0.5 if a["kind"] == "fill" else 0)
    return scores, None


CHAT_SYSTEM = ("You help a web agent. Given a goal and numbered page elements, return JSON "
               '{"top": [element numbers most likely to be the NEXT one to act on, best first, up to 15], '
               '"choice": best element number, "confidence": number between 0 and 1}. Only use listed numbers.')


def draft_chat(request, ctx, chat_model):
    """Small chat model drafter (used when Laya is the policy). Rank-based scores; proposal from its choice."""
    targets = [a for a in request.page["actions"] if a["kind"] in TARGET_KINDS]
    lines = [f"{i + 1}. [{a['kind']}] {a.get('label', '')[:80]}" for i, a in enumerate(targets)]
    user = json.dumps({"goal": request.task_goal or request.goal, "elements": "\n".join(lines)})
    reply = ctx.llm([{"role": "system", "content": CHAT_SYSTEM}, {"role": "user", "content": user}],
                    model=chat_model, max_tokens=250, tag="aux:draft")
    try:
        parsed = json.loads(reply["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, ValueError):
        parsed = {}
    top = [int(n) for n in parsed.get("top", []) if str(n).isdigit() and 1 <= int(n) <= len(targets)]
    lexical, _ = draft_lexical(request)
    # Ranked elements first (score > every lexical score), the rest by lexical overlap as a tie-breaker.
    scores = {a["id"]: lexical.get(a["id"], 0) / 10 for a in targets}
    for rank, n in enumerate(dict.fromkeys(top)):
        scores[targets[n - 1]["id"]] = 10 - rank / 100
    choice = parsed.get("choice")
    proposal = None
    if str(choice).isdigit() and 1 <= int(choice) <= len(targets):
        action = targets[int(choice) - 1]
        conf = parsed.get("confidence")
        conf = float(conf) if isinstance(conf, (int, float)) and 0 <= conf <= 1 else 0.0
        proposal = {"id": action["id"], "operation": TARGET_KINDS[action["kind"]], "op_conf": conf,
                    "target_conf": 1.0}
    return scores, proposal


# --------------------------------------------------------------------------------------------- pruning
def prune(request, scores, keep, text_chars, keep_mass=None, keep_min=5):
    """Keep every action of the best-scoring nodes plus all non-target controls. Returns (smaller request, info).

    Fixed size: the top-`keep` nodes. Adaptive (`keep_mass`, probability drafters only): the fewest nodes holding
    `keep_mass` of the draft's probability (at least `keep_min`). If that needs MORE than `keep` nodes the draft is
    unsure where the action is, so no element is pruned on this step: pruning is skipped exactly when it is risky.
    """
    smaller = request.replace()
    actions = smaller.page["actions"]
    info = {"pruned_mass": 0.0, "unsure": False}
    if keep:
        node_score = {}
        for a in actions:
            if a["kind"] in TARGET_KINDS:
                node_score[a["node"]] = max(node_score.get(a["node"], -1.0), scores.get(a["id"], 0.0))
        order = sorted(node_score, key=lambda n: -node_score[n])     # stable: document order breaks ties
        n_keep = int(keep)
        total = sum(max(0.0, v) for v in node_score.values())
        if keep_mass is not None and total > 0:
            cumulative, n_keep = 0.0, 0
            for node in order:
                if cumulative >= float(keep_mass) * total:
                    break
                cumulative += max(0.0, node_score[node])
                n_keep += 1
            n_keep = max(n_keep, int(keep_min))
            if n_keep > int(keep):
                n_keep, info["unsure"] = len(order), True
        kept = set(order[:n_keep])
        if total > 0:
            info["pruned_mass"] = round(sum(max(0.0, node_score[n]) for n in order[n_keep:]) / total, 4)
        smaller.page["actions"] = [a for a in actions if a["kind"] not in TARGET_KINDS or a["node"] in kept]
    info["kept_nodes"] = sorted({str(a.get("backend_node_id", a.get("node"))) for a in smaller.page["actions"]
                                 if a["kind"] in TARGET_KINDS})
    if text_chars is not None:
        smaller.page["text"] = smaller.page.get("text", "")[: int(text_chars)]
    return smaller, info


def same_endpoint(a, b):
    pa, pb = urlsplit(a or ""), urlsplit(b or "")
    return (pa.hostname, pa.port) == (pb.hostname, pb.port) and pa.hostname is not None


class DraftThenJev(Technique):
    name = "draft_then_jev"
    version = "1"
    group = "A"          # can skip Jev; with accept=None it only prunes (a Group B technique)
    defaults: dict = {"drafter": "laya", "keep": 15, "text_chars": None, "accept": 0.9, "rescue": 0.5}

    def draft_url(self, cfg):
        explicit = cfg.get("draft_url") or os.environ.get("JEVBENCH_DRAFT_URL")
        if explicit:
            return explicit
        if os.environ.get("TYPESAFE_MODEL") == "mock-jev":          # plumbing test: the mock speaks systemone
            return os.environ["JEVBENCH_JEV_URL"]
        return DEFAULT_DRAFT_URL

    def draft(self, request, cfg):
        drafter = cfg.get("drafter", "laya")
        if drafter == "laya":
            url = self.draft_url(cfg)
            jev_url = os.environ.get("JEVBENCH_JEV_URL")
            if same_endpoint(url, jev_url) and os.environ.get("TYPESAFE_MODEL") != "mock-jev":
                raise RuntimeError("drafter 'laya' is the policy itself here (Laya stands in for Jev); "
                                   "use drafter 'chat' or 'lexical' for stand-in runs")
            return draft_systemone(request, url)
        if drafter == "chat":
            return draft_chat(request, self.ctx, cfg.get("chat_model", "qwen2.5:0.5b"))
        if drafter == "lexical":
            with self.ctx.local(f"{self.name}.lexical"):
                return draft_lexical(request)
        raise ValueError(f"unknown drafter {drafter!r}")

    def decide(self, request, call_jev):
        cfg = {**self.defaults, **self.ctx.config}
        scores, proposal = self.draft(request, cfg)
        accept = cfg.get("accept")
        if accept is not None and proposal and proposal["operation"] in TARGET_KINDS.values():
            conf = proposal["op_conf"] * proposal["target_conf"]
            action = request.action(proposal["id"])
            if action is not None and conf >= float(accept):
                self.ctx.log("draft", technique=self.name, accepted=True, proposal=proposal, conf=conf, step=request.step,
                             url=request.page.get("url"))
                return act(action, source="draft", confidence=conf)
        smaller, info = prune(request, scores, cfg.get("keep"), cfg.get("text_chars"), cfg.get("keep_mass"),
                              cfg.get("keep_min", 5))
        decision = call_jev(smaller)
        rescued = False
        rescue = cfg.get("rescue")
        if rescue is not None and len(smaller.page["actions"]) < len(request.page["actions"]) and (
                decision["choice"] == "BLOCKED" or (decision.get("confidence") or 0) < float(rescue)):
            decision, rescued = call_jev(request), True
        self.ctx.log("draft", technique=self.name, accepted=False, proposal=proposal, kept=len(smaller.page["actions"]),
                     total=len(request.page["actions"]), jev_choice=decision["choice"],
                     draft_agrees=bool(proposal and proposal["id"] == decision["choice"]), rescued=rescued,
                     step=request.step, url=request.page.get("url"), **info)
        return decision
