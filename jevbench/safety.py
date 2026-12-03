"""Live-website safety guard: never offer controls with irreversible real-world effects.

Applied identically to every technique (baseline included) on live suites. The pattern extends the `JEV_SAFE`
filter that ships with the jev-ultrafast compatibility patch (Jev's own guard for evaluation on third-party
sites) with account/login and payment-field rules. Hidden controls are logged per step, so a report can show
whether the guard blocked a task.
"""

import re

UNSAFE_CLICK = re.compile(
    r"\b(place (your )?order|pay( now)?|purchase|buy now|complete (purchase|booking|order|checkout)|"
    r"confirm (purchase|booking|order|payment|reservation)|book now|reserve now|checkout|check out|"
    r"send( message| gift| e-?gift| email)?|submit (request|application|order|payment|review|claim)|apply now|"
    r"donate|subscribe|contact (seller|agent|owner|host)|sign ?in|log ?in|sign ?up|register|create (an )?account|"
    r"join now|delete|unsubscribe|post (review|comment)|write a review)\b", re.I)
UNSAFE_FILL = re.compile(r"\b(card ?number|credit card|cvv|cvc|security code|expir|password|ssn|social security|"
                         r"routing|account number|iban)\b", re.I)


def unsafe(action) -> bool:
    label = str(action.get("label", ""))
    if action.get("kind") == "fill":
        return bool(UNSAFE_FILL.search(label))
    if action.get("kind") in ("click", "select"):
        return bool(UNSAFE_CLICK.search(label.split(" → ")[0]))
    return False


def guard(page: dict) -> tuple[dict, list[str]]:
    """Return (page offered to the policy, labels that were hidden)."""
    hidden = [a["label"] for a in page["actions"] if unsafe(a)]
    if not hidden:
        return page, []
    return {**page, "actions": [a for a in page["actions"] if not unsafe(a)]}, hidden
