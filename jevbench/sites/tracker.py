"""Taskboard: issue tracker with filters, search, pagination, issue actions, comments, and new issues."""

from .common import Response, button, esc, form, layout, norm, not_found, redirect, select, text_input, textarea

SITE = "Taskboard"
LABELS = ["bug", "feature", "docs", "chore"]
PRIORITIES = ["low", "medium", "high"]
PEOPLE = ["Ana", "Ben", "Chloe", "Dev"]
PER_PAGE = 8
# number, title, label, priority, assignee, status
ISSUES = [
    (1, "Login button misaligned on mobile", "bug", "medium", "Ana", "open"),
    (2, "Add dark mode toggle", "feature", "low", "", "open"),
    (3, "Update installation guide", "docs", "low", "Chloe", "open"),
    (4, "Checkout fails with expired card", "bug", "high", "Ben", "open"),
    (5, "Rename staging database", "chore", "low", "", "closed"),
    (6, "Export reports as CSV", "feature", "medium", "Dev", "open"),
    (7, "Typo in pricing page", "docs", "low", "", "open"),
    (8, "Search results ignore filters", "bug", "high", "", "open"),
    (9, "Upgrade logging library", "chore", "medium", "Dev", "open"),
    (10, "Password reset email delayed", "bug", "high", "Ana", "open"),
    (11, "Add keyboard shortcuts", "feature", "low", "", "open"),
    (12, "Document API rate limits", "docs", "medium", "", "open"),
    (13, "Profile photo upload crashes", "bug", "high", "", "open"),
    (14, "Clean up unused feature flags", "chore", "low", "Ben", "open"),
    (15, "Calendar sync with Outlook", "feature", "high", "", "open"),
    (16, "Broken link in footer", "bug", "low", "", "closed"),
    (17, "Translate onboarding to Spanish", "feature", "medium", "Chloe", "open"),
    (18, "Notifications badge never clears", "bug", "medium", "", "open"),
    (19, "Archive old project boards", "chore", "low", "", "open"),
    (20, "Write release notes for 2.4", "docs", "medium", "Ana", "open"),
    (21, "Slow dashboard on large teams", "bug", "high", "Dev", "open"),
    (22, "Bulk edit issue labels", "feature", "medium", "", "open"),
]
NAV = [("Issues", "/tracker/"), ("New issue", "/tracker/new")]


def initial_state(variant):
    issues = [{"number": n, "title": t, "label": lab, "priority": p, "assignee": a, "status": st, "comments": []}
              for n, t, lab, p, a, st in ISSUES]
    return {"issues": issues, "next_number": len(issues) + 1}


def _page(title, body, **kw):
    return layout(SITE, NAV, title, body, **kw)


def _issue(state, number):
    return next((i for i in state["issues"] if str(i["number"]) == str(number)), None)


def listing(req):
    status = req.query.get("status", "open")
    label, q = req.query.get("label", ""), req.query.get("q", "")
    try:
        page = max(1, int(req.query.get("page", "1")))
    except ValueError:
        page = 1
    tokens = norm(q).split()
    items = [i for i in req.state["issues"] if (status == "all" or i["status"] == status)
             and (not label or i["label"] == label) and all(t in norm(i["title"]) for t in tokens)]
    pages = max(1, -(-len(items) // PER_PAGE))
    page = min(page, pages)
    shown = items[(page - 1) * PER_PAGE: page * PER_PAGE]
    filters = form("/tracker/", "<div class=row>" + (
        select("Status", "status", [("open", "Open"), ("closed", "Closed"), ("all", "All")], status)
        + select("Label", "label", [("", "Any label")] + [(x, x) for x in LABELS], label)
        + text_input("Search issues", "q", q)) + "</div>" + button("Filter"), method="get")
    rows = "".join(
        f'<tr><td><a href="/tracker/issue/{i["number"]}">#{i["number"]} {esc(i["title"])}</a></td>'
        f'<td>{i["label"]}</td><td>{i["priority"]}</td><td>{esc(i["assignee"] or "unassigned")}</td></tr>'
        for i in shown)
    base = f"/tracker/?status={esc(status)}&label={esc(label)}&q={esc(q)}"
    pager = (f'<a href="{base}&page={page - 1}">Previous page</a> ' if page > 1 else "") + (
        f'<a href="{base}&page={page + 1}">Next page</a>' if page < pages else "")
    body = (f"<div class=card>{filters}</div><h1>{len(items)} issues</h1>"
            + (f"<table>{rows}</table>" if rows else "<p>No issues match.</p>") + f"<p>Page {page} of {pages} {pager}</p>")
    return _page("Issues", body, flash=req.query.get("msg"))


def issue_page(req, issue):
    comments = "".join(f"<li>{esc(c)}</li>" for c in issue["comments"]) or "<li class=muted>No comments yet.</li>"
    toggle = "Reopen issue" if issue["status"] == "closed" else "Close issue"
    body = (f"<div class=card><h1>#{issue['number']} {esc(issue['title'])}</h1><p>Status: {issue['status']} · "
            f"Label: {issue['label']} · Priority: {issue['priority']} · Assignee: {esc(issue['assignee'] or 'unassigned')}"
            f"</p>" + form(f"/tracker/issue/{issue['number']}/toggle", button(toggle, secondary=True))
            + form(f"/tracker/issue/{issue['number']}/assign",
                   select("Assignee", "assignee", [("", "unassigned")] + [(p, p) for p in PEOPLE], issue["assignee"])
                   + button("Update assignee")) + "</div>"
            + f"<div class=card><h2>Comments</h2><ul>{comments}</ul>"
            + form(f"/tracker/issue/{issue['number']}/comment", textarea("Comment", "comment") + button("Add comment"))
            + "</div>")
    return _page(f"#{issue['number']}", body, flash=req.query.get("msg"))


def new_form(error=None, v=None):
    v = v or {}
    fields = (text_input("Title", "title", v.get("title", "")) + textarea("Description", "description",
                                                                          v.get("description", ""))
              + select("Label", "label", [(x, x) for x in LABELS], v.get("label", "bug"))
              + select("Priority", "priority", [(x, x) for x in PRIORITIES], v.get("priority", "medium"))
              + button("Create issue"))
    return _page("New issue", "<h1>New issue</h1><div class=card>" + form("/tracker/new", fields) + "</div>",
                 error=error)


def handle(req) -> Response:
    s, path = req.state, req.path.rstrip("/") or "/"
    if req.method == "GET":
        if path == "/":
            return listing(req)
        if path == "/new":
            return new_form()
        if path.startswith("/issue/"):
            issue = _issue(s, path.split("/")[-1])
            return issue_page(req, issue) if issue else not_found("Issue not found")
        return not_found()
    if path == "/new":
        v = {k: req.form.get(k, "").strip() for k in ("title", "description", "label", "priority")}
        if not v["title"] or v["label"] not in LABELS or v["priority"] not in PRIORITIES:
            return new_form("A title is required.", v)
        issue = {"number": s["next_number"], "title": v["title"], "description": v["description"],
                 "label": v["label"], "priority": v["priority"], "assignee": "", "status": "open", "comments": []}
        s["next_number"] += 1
        s["issues"].append(issue)
        return redirect(f"/tracker/issue/{issue['number']}?msg=Issue+created")
    parts = path.split("/")
    if len(parts) == 4 and parts[1] == "issue":
        issue = _issue(s, parts[2])
        if not issue:
            return not_found("Issue not found")
        if parts[3] == "toggle":
            issue["status"] = "open" if issue["status"] == "closed" else "closed"
            return redirect(f"/tracker/issue/{issue['number']}?msg=Issue+{issue['status']}")
        if parts[3] == "assign":
            who = req.form.get("assignee", "")
            if who in PEOPLE or who == "":
                issue["assignee"] = who
            return redirect(f"/tracker/issue/{issue['number']}?msg=Assignee+updated")
        if parts[3] == "comment":
            text = req.form.get("comment", "").strip()
            if text:
                issue["comments"].append(text)
            return redirect(f"/tracker/issue/{issue['number']}?msg=Comment+added")
    return not_found()
