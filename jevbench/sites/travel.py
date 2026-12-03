"""SkyBound: flight search form, results with filters/sorting, passenger details, booking confirmation."""

import hashlib
import re

from .common import (
    Response,
    button,
    checkbox,
    esc,
    form,
    hidden,
    layout,
    norm,
    not_found,
    radios,
    redirect,
    select,
    text_input,
)

SITE = "SkyBound"
CITIES = {"BOS": "Boston", "ORD": "Chicago", "DEN": "Denver", "SEA": "Seattle", "MIA": "Miami", "AUS": "Austin",
          "JFK": "New York", "SFO": "San Francisco"}
CABINS = ["Economy", "Premium economy", "Business"]
CABIN_FACTOR = {"Economy": 1.0, "Premium economy": 1.6, "Business": 3.1}
NAV = [("New search", "/travel/"), ("My trips", "/travel/trips")]


def city_code(text):
    t = norm(text)
    for code, name in CITIES.items():
        if t in (code.lower(), name.lower()) or t == f"{name.lower()} ({code.lower()})":
            return code
    return None


def flights(origin, dest, date):
    """Deterministic schedule: 6 flights, unique prices and departure times, at least two nonstop."""
    seed = hashlib.sha256(f"{origin}{dest}{date}".encode()).digest()
    out, used_prices, used_deps = [], set(), set()
    for i in range(6):
        hour = 6 + (seed[i] % 3) + i * 2
        minute = (seed[i + 6] % 4) * 15
        stops = 0 if i in (seed[12] % 6, (seed[12] + 3) % 6) else 1
        duration = 150 + seed[i + 13] % 120 + stops * 70
        price = 129 + (seed[i + 20] % 40) * 7 + i * 3 + (0 if stops else -35)
        dep = hour * 60 + minute
        while dep in used_deps:
            dep += 5
        while price in used_prices:
            price += 1
        used_deps.add(dep)
        used_prices.add(price)
        arr = dep + duration
        out.append({"flight": f"SB{100 + (seed[i + 26] % 9) * 100 + i * 11}", "dep": f"{dep // 60:02d}:{dep % 60:02d}",
                    "arr": f"{(arr // 60) % 24:02d}:{arr % 60:02d}", "stops": stops, "base": price})
    return out


def initial_state(variant):
    return {"searches": [], "last_search": None, "bookings": [], "next_ref": 501}


def _page(title, body, **kw):
    return layout(SITE, NAV, title, body, **kw)


def search_form(v=None):
    v = v or {}
    return form("/travel/search", (
        text_input("From", "from", v.get("from", ""), placeholder="City or airport code")
        + text_input("To", "to", v.get("to", ""), placeholder="City or airport code")
        + text_input("Departure date", "date", v.get("date", ""), placeholder="YYYY-MM-DD")
        + select("Passengers", "passengers", [(i, i) for i in range(1, 7)], v.get("passengers", "1"))
        + radios("Cabin", "cabin", [(c, c) for c in CABINS], v.get("cabin", "Economy"))
        + button("Search flights")), method="get")


def results(req):
    q = {k: req.query.get(k, "") for k in ("from", "to", "date", "passengers", "cabin", "nonstop", "sort")}
    origin, dest = city_code(q["from"]), city_code(q["to"])
    errors = []
    if not origin:
        errors.append("Choose a valid departure city.")
    if not dest:
        errors.append("Choose a valid destination city.")
    if origin and origin == dest:
        errors.append("Departure and destination must differ.")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", q["date"]):
        errors.append("Enter the date as YYYY-MM-DD.")
    cabin = q["cabin"] if q["cabin"] in CABINS else "Economy"
    try:
        passengers = min(6, max(1, int(q["passengers"] or 1)))
    except ValueError:
        passengers = 1
    if errors:
        return _page("Search flights", "<h1>Search flights</h1><div class=card>" + search_form(q) + "</div>",
                     error=" ".join(errors))
    search = {"from": origin, "to": dest, "date": q["date"], "passengers": passengers, "cabin": cabin,
              "nonstop": q["nonstop"] == "1", "sort": q["sort"] or "price"}
    req.state["searches"].append(search)
    req.state["last_search"] = search
    items = [f for f in flights(origin, dest, q["date"]) if not search["nonstop"] or f["stops"] == 0]
    items.sort(key=(lambda f: f["dep"]) if search["sort"] == "departure" else (lambda f: f["base"]))
    keep = "".join(hidden(k, v) for k, v in (("from", origin), ("to", dest), ("date", q["date"]),
                                             ("passengers", passengers), ("cabin", cabin)))
    refine = form("/travel/search", keep + "<div class=row>" + checkbox("Nonstop only", "nonstop", search["nonstop"])
                  + select("Sort by", "sort", [("price", "Lowest price"), ("departure", "Departure time")],
                           search["sort"]) + "</div>" + button("Update results"), method="get")
    rows = ""
    for f in items:
        price = round(f["base"] * CABIN_FACTOR[cabin]) * passengers
        pick = form("/travel/book", keep + hidden("flight", f["flight"]) + button(f"Select {f['flight']}"),
                    method="get")
        rows += (f"<tr><td>{f['flight']}</td><td>{f['dep']} → {f['arr']}</td>"
                 f"<td>{'Nonstop' if f['stops'] == 0 else '1 stop'}</td><td>${price}</td><td>{pick}</td></tr>")
    body = (f"<h1>{CITIES[origin]} to {CITIES[dest]} · {esc(q['date'])}</h1><p class=muted>{passengers} "
            f"passenger{'s' if passengers > 1 else ''} · {cabin}</p><div class=card>{refine}</div>"
            + (f"<table>{rows}</table>" if rows else "<p>No flights match these filters.</p>"))
    return _page("Results", body)


def book_form(req, error=None, values=None):
    q = {k: req.query.get(k, req.form.get(k, "")) for k in ("from", "to", "date", "passengers", "cabin", "flight")}
    f = next((x for x in flights(q["from"], q["to"], q["date"]) if x["flight"] == q["flight"]), None)
    if not f or q["from"] not in CITIES or q["to"] not in CITIES:
        return not_found("Flight not found")
    v = values or {}
    keep = "".join(hidden(k, q[k]) for k in q)
    body = (f"<h1>Passenger details</h1><p>{f['flight']} · {CITIES[q['from']]} to {CITIES[q['to']]} · {esc(q['date'])}"
            f" · departs {f['dep']} · {esc(q['cabin'])}</p><div class=card>" + form("/travel/book", keep + (
                text_input("First name", "first", v.get("first", "")) + text_input("Last name", "last", v.get("last", ""))
                + text_input("Email", "email", v.get("email", ""), kind="email") + button("Confirm booking"))) + "</div>")
    return _page("Passenger details", body, error=error)


def handle(req) -> Response:
    s, path = req.state, req.path.rstrip("/") or "/"
    if req.method == "GET":
        if path == "/":
            return _page("Search flights", "<h1>Search flights</h1><div class=card>" + search_form() + "</div>")
        if path == "/search":
            return results(req)
        if path == "/book":
            return book_form(req)
        if path == "/trips":
            rows = "".join(f"<li>Booking {b['ref']}: {b['flight']} {b['from']}→{b['to']} {b['date']}</li>"
                           for b in s["bookings"])
            return _page("My trips", f"<h1>My trips</h1><ul>{rows or '<li>No trips booked.</li>'}</ul>")
        if path.startswith("/booking/"):
            b = next((b for b in s["bookings"] if b["ref"] == path.split("/")[-1]), None)
            if not b:
                return not_found("Booking not found")
            body = (f"<h1>Booking {b['ref']} confirmed</h1><div class=card><p>{b['flight']} · {CITIES[b['from']]} to "
                    f"{CITIES[b['to']]} · {b['date']} · {esc(b['cabin'])}</p><p>Passenger: {esc(b['first'])} "
                    f"{esc(b['last'])} ({esc(b['email'])})</p></div>")
            return _page("Booking confirmed", body)
        return not_found()
    if path == "/book":
        v = {k: req.form.get(k, "").strip() for k in ("first", "last", "email")}
        if not v["first"] or not v["last"] or "@" not in v["email"]:
            return book_form(req, error="Enter first name, last name and a valid email.", values=v)
        q = {k: req.form.get(k, "") for k in ("from", "to", "date", "passengers", "cabin", "flight")}
        if not any(x["flight"] == q["flight"] for x in flights(q["from"], q["to"], q["date"])):
            return not_found("Flight not found")
        booking = {"ref": f"SKY{s['next_ref']}", **q, "passengers": int(q["passengers"] or 1), **v}
        s["next_ref"] += 1
        s["bookings"].append(booking)
        return redirect(f"/travel/booking/{booking['ref']}")
    return not_found()
