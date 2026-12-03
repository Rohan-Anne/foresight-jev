"""EXAMPLE Group A technique using action plans: when Jev chooses to type into a field, queue the page's single
submit-like button so the follow-up click needs no Jev call. Mechanics template, not a tuned method.

Live campaigns only (`./jb run`): plans need real execution, which teacher-forced Mind2Web cannot provide.
Config: {"pattern": "search|go|submit|find"}
"""

import re

from ..technique import Technique, plan

DEFAULT = r"\b(search|go|submit|find)\b"


class FillAndSubmit(Technique):
    name = "fill_and_submit"
    version = "1"
    group = "A"
    requires = frozenset({"action_plans"})

    def decide(self, request, call_jev):
        decision = call_jev(request)
        field = request.action(decision["choice"])
        if field is None or field["kind"] != "fill":
            return decision
        pattern = re.compile(self.ctx.config.get("pattern", DEFAULT), re.I)
        buttons = [a for a in request.page["actions"] if a["kind"] == "click" and pattern.search(a["label"])]
        if len(buttons) != 1:
            return decision
        self.chunk_url = request.page["url"]
        self.ctx.log("chunk", field=field["label"], then=buttons[0]["label"])
        chunk = plan([field, buttons[0]], source="jev", confidence=decision.get("confidence"))
        return {**decision, "plan": chunk["plan"]}

    def continue_plan(self, step, action, request):
        # Only click if typing did not navigate away (an autocomplete jump, for example). The harness already checked
        # that exactly one matching button is on the current page.
        return request.page["url"] == getattr(self, "chunk_url", None)
