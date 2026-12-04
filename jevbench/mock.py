"""A free, deterministic stand-in for Jev (/v1/systemone) and the text helper (/v1/chat/completions).

PURPOSE: test plumbing, techniques and reports without spending money. It speaks the same wire format and
returns `usage`, but it is a crude keyword heuristic, NOT a model of Jev. Results produced with
`--backend mock` are labelled MOCK everywhere and must never be reported as findings.
"""

import json
import math
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SUBMIT = {"search", "apply", "add to cart", "place order", "send", "confirm booking", "create issue", "close issue",
          "update assignee", "add comment", "archive", "star", "search flights", "add to wishlist", "filter",
          "update results", "proceed to checkout", "compose", "reply", "new issue"}
FINAL = {"add to cart", "place order", "send", "confirm booking", "create issue", "close issue", "update assignee",
         "add comment", "archive", "star", "add to wishlist", "search flights"}
STOP = set("the a an of to and with for my in on it this that from about".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9@.]+", str(text).lower()) if w not in STOP}


def softmax(scores):
    if not scores:
        return {}
    top = max(scores.values())
    exp = {k: math.exp(min(50, 3 * (v - top))) for k, v in scores.items()}
    total = sum(exp.values())
    probs = {k: round(v / total, 6) for k, v in exp.items()}
    best = max(probs, key=probs.get)
    probs[best] = round(probs[best] + (1 - sum(probs.values())), 6)
    return probs


def answer(scores):
    probs = softmax(scores)
    choice = max(probs, key=probs.get)
    return {"choice": choice, "probabilities": probs, "confidence": round(probs[choice], 4)}


def decide(body):
    questions = body["questions"]
    goal = questions["operation"]["instructions"]["goal"]
    gw = words(goal)
    history = body["state"].get("recent_actions", [])
    done_labels = {(h.get("kind"), str(h.get("action", "")).lower()) for h in history}
    last = history[-1] if history else None
    best_target, op_scores = {}, {}
    for op_key, q in questions.items():
        if op_key == "operation":
            continue
        op = op_key[:-len("_target")].upper()
        scores = {}
        for idx, crit in q["criteria"].items():
            label = re.sub(r"^\[[^\]]+\]\s*", "", crit["element"])
            lw = words(label)
            overlap = len(lw & gw) / max(1, len(lw))
            current = str(crit.get("current_value") or "")
            if op == "TYPE_TEXT":
                s = 1.5 * overlap + (0.6 if not current else -2) - (2 if ("fill", label.lower()) in done_labels else 0)
            elif op == "SELECT":
                option = label.split(" → ")[-1]
                s = (2.5 if words(option) and words(option) <= gw else -1) + 0.5 * overlap
            else:
                s = overlap + (0.8 if label.lower() in SUBMIT and last and last.get("kind") in ("fill", "select",
                                                                                                    "click") else 0)
                if ("click", label.lower()) in done_labels:
                    s -= 1.5
            scores[idx] = s
        if scores:
            best = max(scores, key=scores.get)
            best_target[op_key] = answer(scores)
            op_scores[op] = scores[best]
    criteria = questions["operation"]["criteria"]
    finished = bool(last and last.get("page_changed") and str(last.get("action", "")).lower() in FINAL)
    for op in criteria:
        if op == "DONE":
            op_scores[op] = 2.5 if finished else 0.3
        elif op == "BLOCKED":
            op_scores[op] = -1
        elif op not in op_scores:
            op_scores[op] = 0.1 if op == "SCROLL_DOWN" else -0.5
    op_scores = {k: v for k, v in op_scores.items() if k in criteria}
    answers = {"operation": answer(op_scores)}
    answers.update(best_target)
    return answers


QUOTED = re.compile(r'"([^"]+)"')


def text_value(context, goal_override=None):
    goal = goal_override or context.get("goal", "")
    label = str(context.get("field", {}).get("label", "")).lower()
    quoted = QUOTED.findall(goal)
    email = re.search(r"[\w.+-]+@[\w.-]+\.\w+", goal)
    date = re.search(r"\d{4}-\d{2}-\d{2}", goal)
    if "email" in label or label == "to":
        if email:
            return email.group(0)
    if "date" in label and date:
        return date.group(0)
    m = re.search(r"from ([A-Z][\w ]+?) to ([A-Z][\w ]+?) on", goal)
    if m and label in ("from", "to"):
        return m.group(1) if label == "from" else m.group(2)
    if label in ("message", "comment"):
        return quoted[-1] if quoted else goal
    if label in ("subject", "title") and quoted:
        return quoted[0]
    ship = re.search(r"Ship to ([^,]+), ([^,]+), (.+?) (\d{5})", goal)
    if ship:
        mapping = {"full name": 1, "street address": 2, "city": 3, "zip code": 4}
        if label in mapping:
            return ship.group(mapping[label])
    person = re.search(r"(?:passenger: |for )([A-Z][a-z]+) ([A-Z][a-z]+)", goal)
    if person and label in ("first name", "last name"):
        return person.group(1) if label == "first name" else person.group(2)
    if quoted:
        return quoted[0]
    m = re.search(r"about (?:the )?(.+?)\.?$", goal)
    return m.group(1) if m else goal


def make_handler():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _reply(self, status, data):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            self._reply(200, {"ok": True, "mock": True})

        def do_POST(self):  # noqa: N802
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw or b"{}")
            usage = {"input_tokens": math.ceil(len(raw.decode()) / 4), "output_tokens": 0}
            if self.path.endswith("/v1/systemone"):
                return self._reply(200, {"answers": decide(body), "model": "mock-jev-1", "usage": usage})
            if self.path.endswith("/chat/completions"):
                messages = body.get("messages", [])
                system = next((m["content"] for m in messages if m["role"] == "system"), "")
                user = next((m["content"] for m in messages if m["role"] == "user"), "")
                try:
                    context = json.loads(user)
                except ValueError:
                    context = {"goal": user}
                if "final answer" in system.lower() and isinstance(context, dict):
                    content = {"answer": f"Reached {context.get('final_title') or context.get('final_url', '')}"}
                elif '"steps"' in system or "sub-goal" in system.lower():
                    content = {"steps": [context.get("goal", user)]}
                elif '{"drop"' in system:
                    content = {"drop": []}
                elif '{"keep"' in system:
                    content = {"keep": [int(n) for n in re.findall(r"^\[(\d+)\]", user, re.M)]}
                elif isinstance(context, dict) and "field" in context:
                    content = {"text": text_value(context)}
                else:
                    content = {"text": user[:200]}
                return self._reply(200, {
                    "model": "mock-text-1", "choices": [{"message": {"role": "assistant",
                                                                     "content": json.dumps(content)}}],
                    "usage": {"prompt_tokens": usage["input_tokens"], "completion_tokens": 8}})
            self._reply(404, {"error": "unknown route"})

    return Handler


class MockServer:
    def __init__(self, port):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler())
        self.httpd.daemon_threads = True

    def start(self):
        import threading
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
