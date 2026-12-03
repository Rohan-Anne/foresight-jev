"""Parcel Mail: inbox, search, read, star, archive, compose, reply, sent."""

from .common import Response, button, esc, form, layout, norm, not_found, redirect, text_input, textarea

SITE = "Parcel Mail"
ME = "you@parcel.example"
# id, sender name, sender address, subject, body, date
EMAILS = [
    ("m01", "Priya Natarajan", "priya@acme.example", "Quarterly budget review", "Can we move the budget review to Thursday?", "Nov 3"),
    ("m02", "Marcus Lee", "marcus@lee-design.example", "Logo concepts v2", "Attached are the revised logo concepts.", "Nov 3"),
    ("m03", "Helen Ortiz", "helen@cityclinic.example", "Appointment reminder", "Your dental appointment is on Nov 12 at 9am.", "Nov 2"),
    ("m04", "Tom Becker", "tom@becker.example", "Weekend hiking trip", "Are you still in for the hike on Saturday?", "Nov 2"),
    ("m05", "Priya Natarajan", "priya@acme.example", "Vendor contract draft", "Please review the vendor contract before Friday.", "Nov 1"),
    ("m06", "Library Services", "notices@library.example", "Book due soon", "Gardens of the North is due on Nov 8.", "Nov 1"),
    ("m07", "Grace Kim", "grace@kimlaw.example", "Lease renewal", "The lease renewal papers are ready to sign.", "Oct 31"),
    ("m08", "Marcus Lee", "marcus@lee-design.example", "Invoice for October", "Here is my invoice for October work.", "Oct 30"),
    ("m09", "Ana Souza", "ana@souza.example", "Dinner on Friday", "Does 7pm at Lucia's work for you?", "Oct 30"),
    ("m10", "IT Helpdesk", "helpdesk@acme.example", "Password expires soon", "Your password expires in 5 days.", "Oct 29"),
    ("m11", "Tom Becker", "tom@becker.example", "Photos from the lake", "Sharing the photos from our lake trip.", "Oct 28"),
    ("m12", "Grace Kim", "grace@kimlaw.example", "Signed agreement", "The signed agreement is attached for your records.", "Oct 27"),
    ("m13", "Helen Ortiz", "helen@cityclinic.example", "Lab results available", "Your lab results are available online.", "Oct 26"),
    ("m14", "Ana Souza", "ana@souza.example", "Book club pick", "This month's book club pick is The Quiet Algorithm.", "Oct 25"),
]
PRE_ARCHIVED = {"m12"}
PRE_STARRED = {"m03"}


def initial_state(variant):
    emails = [{"id": e[0], "from_name": e[1], "from_addr": e[2], "subject": e[3], "body": e[4], "date": e[5],
               "starred": e[0] in PRE_STARRED, "archived": e[0] in PRE_ARCHIVED} for e in EMAILS]
    return {"emails": emails, "sent": []}


NAV = [("Inbox", "/mail/"), ("Starred", "/mail/starred"), ("Archived", "/mail/archived"), ("Sent", "/mail/sent"),
       ("Compose", "/mail/compose")]


def _page(title, body, **kw):
    return layout(SITE, NAV, title, body, **kw)


def _list(title, emails, q=""):
    search = form("/mail/search", text_input("Search mail", "q", q) + button("Search"), method="get")
    rows = "".join(
        f'<tr><td>{"★" if e["starred"] else ""}</td><td>{esc(e["from_name"])}</td>'
        f'<td><a href="/mail/m/{e["id"]}">{esc(e["subject"])}</a></td><td class=muted>{esc(e["date"])}</td></tr>'
        for e in emails)
    return _page(title, f"<div class=card>{search}</div><h1>{esc(title)}</h1>"
                 + (f"<table>{rows}</table>" if rows else "<p>No messages.</p>"))


def _email(state, mid):
    return next((e for e in state["emails"] if e["id"] == mid), None)


def handle(req) -> Response:
    s, path = req.state, req.path.rstrip("/") or "/"
    if req.method == "GET":
        if path == "/":
            return _list("Inbox", [e for e in s["emails"] if not e["archived"]])
        if path == "/starred":
            return _list("Starred", [e for e in s["emails"] if e["starred"]])
        if path == "/archived":
            return _list("Archived", [e for e in s["emails"] if e["archived"]])
        if path == "/search":
            q = req.query.get("q", "")
            tokens = norm(q).split()
            found = [e for e in s["emails"] if all(t in norm(" ".join((e["from_name"], e["subject"], e["body"])))
                                                   for t in tokens)]
            return _list(f"Search results for {q}" if q else "Search results", found, q)
        if path == "/sent":
            rows = "".join(f"<tr><td>To {esc(m['to'])}</td><td>{esc(m['subject'])}</td></tr>" for m in s["sent"])
            return _page("Sent", "<h1>Sent</h1>" + (f"<table>{rows}</table>" if rows else "<p>No sent messages.</p>"),
                         flash=req.query.get("msg"))
        if path.startswith("/m/"):
            e = _email(s, path.split("/")[-1])
            if not e:
                return not_found("Message not found")
            actions = (form(f"/mail/m/{e['id']}/star", button("Unstar" if e["starred"] else "Star", secondary=True))
                       + form(f"/mail/m/{e['id']}/archive",
                              button("Move to inbox" if e["archived"] else "Archive", secondary=True))
                       + f'<p><a href="/mail/compose?reply={e["id"]}">Reply</a></p>')
            body = (f"<div class=card><h1>{esc(e['subject'])}</h1><p class=muted>From {esc(e['from_name'])} "
                    f"&lt;{esc(e['from_addr'])}&gt; · {esc(e['date'])}{' · Archived' if e['archived'] else ''}"
                    f"</p><p>{esc(e['body'])}</p>{actions}</div>")
            return _page(e["subject"], body, flash=req.query.get("msg"))
        if path == "/compose":
            to = subject = ""
            original = _email(s, req.query.get("reply", ""))
            if original:
                to, subject = original["from_addr"], "Re: " + original["subject"]
            fields = (text_input("To", "to", to, kind="email") + text_input("Subject", "subject", subject)
                      + textarea("Message", "body") + button("Send"))
            return _page("Compose", "<h1>New message</h1><div class=card>" + form("/mail/send", fields) + "</div>")
        return not_found()
    if path == "/send":
        to, subject, body = (req.form.get(k, "").strip() for k in ("to", "subject", "body"))
        if not to or "@" not in to or not subject:
            fields = (text_input("To", "to", to, kind="email") + text_input("Subject", "subject", subject)
                      + textarea("Message", "body", body) + button("Send"))
            return _page("Compose", "<h1>New message</h1><div class=card>" + form("/mail/send", fields) + "</div>",
                         error="A valid recipient address and a subject are required.")
        s["sent"].append({"to": to, "subject": subject, "body": body})
        return redirect("/mail/sent?msg=Message+sent")
    parts = path.split("/")
    if len(parts) == 4 and parts[1] == "m":
        e = _email(s, parts[2])
        if not e:
            return not_found("Message not found")
        if parts[3] == "star":
            e["starred"] = not e["starred"]
            return redirect(f"/mail/m/{e['id']}?msg={'Starred' if e['starred'] else 'Unstarred'}")
        if parts[3] == "archive":
            e["archived"] = not e["archived"]
            return redirect(f"/mail/m/{e['id']}?msg={'Archived' if e['archived'] else 'Moved+to+inbox'}")
    return not_found()
