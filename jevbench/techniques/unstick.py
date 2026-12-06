"""Group B technique: hide elements Jev keeps choosing without progress, so its next choice is a different one.

On live sites an episode can spend its whole decision budget on one element. The executor refuses a click whose
target is covered (a cookie banner, a sticky header) or stale, nothing tells Jev, and Jev chooses the same element
again on the same page. Jev also re-types the same field many times without submitting. Before each Jev call:
* if the previous decision chose an action and no action was executed since, its element is hidden;
* if the last `repeats` executed actions were the same action on the same element, that element is hidden.
Hidden elements stay hidden until the URL changes. Jev still makes every decision; no extra model calls.
Config: {"repeats": 2}
"""

from ..technique import TERMINAL, Technique


class Unstick(Technique):
    name = "unstick"
    version = "1"
    group = "B"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.repeats = int(ctx.config.get("repeats", 2))
        self.url, self.hidden, self.last = None, set(), None

    def decide(self, request, call_jev):
        page = request.page
        if page["url"] != self.url:
            self.url, self.hidden = page["url"], set()
        history = request.history
        if self.last and self.last["history"] == len(history) and self.last["node"] is not None:
            self.hide(self.last, "not_executed")
        recent = history[-self.repeats:]
        if (self.last and len(recent) == self.repeats and len(history) > self.last["history"]
                and all((h["action"], h["kind"], h.get("text")) == (recent[0]["action"], recent[0]["kind"],
                                                                     recent[0].get("text")) for h in recent)
                and recent[-1]["action"] == self.last["label"]):
            self.hide(self.last, "repeated")
        smaller = request.replace()
        smaller.page["actions"] = [a for a in page["actions"] if a.get("node") not in self.hidden]
        decision = call_jev(smaller)
        chosen = request.action(decision["choice"]) if decision["choice"] not in TERMINAL else None
        self.last = {"history": len(history), "node": chosen.get("node") if chosen else None,
                     "label": chosen["label"] if chosen else None}
        return decision

    def hide(self, last, reason):
        if last["node"] is not None and last["node"] not in self.hidden:
            self.hidden.add(last["node"])
            self.ctx.log("hidden", reason=reason, label=last["label"], url=self.url)
