"""The built-in `core` suite: 19 task templates over 5 self-hosted apps.

Design (mirrors WebArena's template/instantiation structure):
* Each template is a workflow ("add N of product X to cart"); instantiations vary the values.
* SEEN templates: 8 instantiations -> 2 train, 2 dev, 4 test. UNSEEN templates appear ONLY in test (4 each),
  so retrieval/memorization techniques are also measured on workflows they never saw.
* Every task has state-based checks (the WebArena "functional correctness" style, never the agent's DONE),
  side-effect checks (nothing else changed), and a scripted oracle solution expressed in Jev's own action
  space, which `jevbench validate` executes to prove the task is solvable and the checker accepts a solution.
"""

from ..sites import mail, shop, tracker, travel, wiki

SEEN_SPLITS = ["train", "train", "dev", "dev", "test", "test", "test", "test"]


def _task(template, app, index, goal, start, checks, oracle, *, unseen=False, variant=None):
    split = "test" if unseen else SEEN_SPLITS[index]
    ops = {step[0] for step in oracle}
    return {
        "id": f"{template}.{index:02d}",
        "suite": "core",
        "app": app,
        "template": template,
        "split": split,
        "generalization": "unseen_template" if unseen else "seen_template",
        "goal": goal,
        "start_path": start,
        "variant": variant or {},
        "eval": {"checks": checks},
        "oracle": oracle,
        "oracle_steps": len(oracle),
        "difficulty": "easy" if len(oracle) <= 3 else "medium" if len(oracle) <= 6 else "hard",
        "tags": sorted(ops),
    }


def _qty(qty):
    return [] if qty == 1 else [["select", "Quantity", str(qty)]]


# ----------------------------------------------------------------------------------------------- shop
def shop_tasks():
    out = []
    P = shop.BY_SKU
    for i, (sku, qty) in enumerate([("KT-303", 1), ("BK-402", 2), ("HP-203", 1), ("OD-503", 3), ("LP-104", 1),
                                    ("KT-301", 2), ("BK-403", 1), ("HP-202", 4)]):
        name = P[sku]["name"]
        out.append(_task("shop.add_to_cart", "shop", i, f'Add {qty} of the product "{name}" to my shopping cart.',
                         "/shop/", [
                             {"type": "state", "path": "cart", "op": "contains", "value": {"sku": sku, "qty": qty}},
                             {"type": "state", "path": "cart", "op": "length", "value": 1}],
                         [["fill", "Search products", name], ["click", "Search"], ["click", name], *_qty(qty),
                          ["click", "Add to cart"]]))
    for i, (mode, cat, qty) in enumerate([("cheapest", "Books", 1), ("most expensive", "Kitchen", 1),
                                          ("cheapest", "Outdoor", 1), ("most expensive", "Headphones", 1),
                                          ("cheapest", "Laptops", 1), ("most expensive", "Books", 2),
                                          ("cheapest", "Kitchen", 2), ("most expensive", "Outdoor", 1)]):
        items = sorted((p for p in P.values() if p["category"] == cat), key=lambda p: p["price"])
        target = items[0] if mode == "cheapest" else items[-1]
        sort = "Price: low to high" if mode == "cheapest" else "Price: high to low"
        out.append(_task("shop.extreme_price", "shop", i,
                         f"Find the {mode} product in the {cat} category and add {qty} of it to my cart.", "/shop/", [
                             {"type": "state", "path": "cart", "op": "contains", "value": {"sku": target["sku"], "qty": qty}},
                             {"type": "state", "path": "cart", "op": "length", "value": 1}],
                         [["click", cat], ["select", "Sort by", sort], ["click", "Apply"], ["click", target["name"]],
                          *_qty(qty), ["click", "Add to cart"]]))
    people = [("Jordan Avery", "12 Birch Lane", "Springfield", "62704", "Express", False),
              ("Mei Tanaka", "480 Harbor Road", "Portland", "97205", "Standard", True),
              ("Luis Ramirez", "9 Elm Court", "Austin", "73301", "Overnight", False),
              ("Sara Novak", "77 Hill Street", "Denver", "80203", "Standard", False),
              ("Omar Haddad", "301 Pine Avenue", "Seattle", "98101", "Express", True),
              ("Ingrid Larsen", "5 Maple Drive", "Boston", "02108", "Overnight", True),
              ("Kwame Mensah", "64 Cedar Way", "Atlanta", "30303", "Standard", True),
              ("Elena Petrova", "18 Lake View", "Chicago", "60601", "Express", False)]
    carts = [[("BK-401", 1)], [("KT-304", 1), ("BK-405", 2)], [("HP-204", 1)], [("OD-504", 1), ("KT-303", 1)],
             [("LP-101", 1)], [("BK-404", 1), ("HP-202", 1)], [("OD-501", 2)], [("KT-302", 1)]]
    for i, ((name, street, city, zip_code, ship, gift), cart) in enumerate(zip(people, carts)):
        items = [{"sku": s, "qty": q} for s, q in cart]
        goal = (f"Check out the items in my cart. Ship to {name}, {street}, {city} {zip_code} using {ship} shipping, "
                + ("with gift wrap." if gift else "without gift wrap."))
        oracle = [["click", "Proceed to checkout"], ["fill", "Full name", name], ["fill", "Street address", street],
                  ["fill", "City", city], ["fill", "ZIP code", zip_code]]
        if ship != "Standard":
            oracle.append(["select", "Shipping method", ship])
        if gift:
            oracle.append(["check", "Gift wrap"])
        oracle.append(["click", "Place order"])
        out.append(_task("shop.checkout", "shop", i, goal, "/shop/cart", [
            {"type": "state", "path": "orders", "op": "length", "value": 1},
            {"type": "state", "path": "orders[0]", "op": "subset",
             "value": {"name": name, "street": street, "city": city, "zip": zip_code, "shipping": ship,
                       "gift": gift, "items": items}}], oracle, variant={"cart": items}))
    removals = [(["BK-401", "KT-303", "HP-204"], "KT-303"), (["LP-104", "OD-503", "BK-402"], "LP-104"),
                (["HP-201", "KT-305", "OD-505"], "OD-505"), (["BK-403", "BK-405", "KT-301"], "BK-405"),
                (["OD-502", "HP-205", "LP-103"], "HP-205"), (["KT-302", "BK-404", "OD-501"], "OD-501"),
                (["HP-203", "LP-105", "KT-304"], "HP-203"), (["BK-401", "OD-504", "HP-202"], "OD-504")]
    for i, (skus, target) in enumerate(removals):
        cart = [{"sku": s, "qty": 1} for s in skus]
        keep = [c for c in cart if c["sku"] != target]
        out.append(_task("shop.remove_item", "shop", i,
                         f'Remove "{P[target]["name"]}" from my cart but keep everything else.', "/shop/cart", [
                             {"type": "state", "path": "cart", "op": "not_contains", "value": {"sku": target}},
                             *({"type": "state", "path": "cart", "op": "contains", "value": k} for k in keep),
                             {"type": "state", "path": "cart", "op": "length", "value": 2}],
                         [["click", f"Remove {P[target]['name']}"]], variant={"cart": cart}))
    for i, cat in enumerate(["Laptops", "Kitchen", "Outdoor", "Headphones"]):
        best = max((p for p in P.values() if p["category"] == cat), key=lambda p: p["rating"])
        out.append(_task("shop.top_rated_wishlist", "shop", i,
                         f"Add the highest-rated product in the {cat} category to my wishlist.", "/shop/", [
                             {"type": "state", "path": "wishlist", "op": "equals", "value": [best["sku"]]},
                             {"type": "state", "path": "cart", "op": "length", "value": 0}],
                         [["click", cat], ["select", "Sort by", "Customer rating"], ["click", "Apply"],
                          ["click", best["name"]], ["click", "Add to wishlist"]], unseen=True))
    return out


# ----------------------------------------------------------------------------------------------- mail
def mail_tasks():
    out = []
    E = {e[0]: {"name": e[1], "addr": e[2], "subject": e[3]} for e in mail.EMAILS}
    for i, (to, subject, body) in enumerate([
            ("tom@becker.example", "Saturday plans", "Count me in for the hike."),
            ("priya@acme.example", "Budget review", "Thursday works for me."),
            ("ana@souza.example", "Dinner", "See you at 7pm on Friday."),
            ("grace@kimlaw.example", "Lease papers", "I will sign the papers tomorrow."),
            ("marcus@lee-design.example", "Invoice received", "Thanks, the invoice is approved."),
            ("helen@cityclinic.example", "Appointment", "Please confirm my appointment time."),
            ("helpdesk@acme.example", "Password help", "I need help resetting my password."),
            ("notices@library.example", "Renewal request", "Please renew my book for two weeks.")]):
        out.append(_task("mail.compose", "mail", i,
                         f'Send an email to {to} with the subject "{subject}" and the message "{body}"', "/mail/", [
                             {"type": "state", "path": "sent", "op": "contains",
                              "value": {"to": to, "subject": subject, "body": body}},
                             {"type": "state", "path": "sent", "op": "length", "value": 1}],
                         [["click", "Compose"], ["fill", "To", to], ["fill", "Subject", subject],
                          ["fill", "Message", body], ["click", "Send"]]))
    topics = {"m05": "the vendor contract", "m02": "the logo concepts", "m10": "the password expiry",
              "m06": "the book that is due", "m11": "the lake photos", "m09": "dinner on Friday",
              "m13": "the lab results", "m07": "the lease renewal", "m04": "the weekend hike", "m01": "the budget review"}
    for i, mid in enumerate(["m05", "m02", "m10", "m06", "m11", "m09", "m13", "m07"]):
        out.append(_task("mail.archive", "mail", i, f"Archive the email from {E[mid]['name']} about {topics[mid]}.",
                         "/mail/", [
                             {"type": "state", "path": f"emails[id={mid}].archived", "op": "equals", "value": True},
                             {"type": "state", "path": "emails", "op": "count",
                              "value": {"where": {"archived": True}, "equals": 2}}],
                         [["click", E[mid]["subject"]], ["click", "Archive"]]))
    for i, mid in enumerate(["m01", "m04", "m08", "m14", "m02", "m07", "m10", "m13"]):
        out.append(_task("mail.star", "mail", i, f'Star the email with the subject "{E[mid]["subject"]}".', "/mail/", [
            {"type": "state", "path": f"emails[id={mid}].starred", "op": "equals", "value": True},
            {"type": "state", "path": "emails", "op": "count", "value": {"where": {"starred": True}, "equals": 2}}],
            [["click", E[mid]["subject"]], ["click", "Star"]]))
    for i, (mid, text) in enumerate([("m04", "Yes, I will be there on Saturday."), ("m09", "7pm at Lucia's works for me."),
                                     ("m07", "I can sign the lease on Monday."), ("m01", "Thursday is fine for the review.")]):
        out.append(_task("mail.reply", "mail", i,
                         f"Reply to {E[mid]['name']}'s email about {topics[mid]} with the message \"{text}\"", "/mail/", [
                             {"type": "state", "path": "sent", "op": "contains",
                              "value": {"to": E[mid]["addr"], "subject": "Re: " + E[mid]["subject"], "body": text}},
                             {"type": "state", "path": "sent", "op": "length", "value": 1}],
                         [["click", E[mid]["subject"]], ["click", "Reply"], ["fill", "Message", text], ["click", "Send"]],
                         unseen=True))
    return out


# ----------------------------------------------------------------------------------------------- travel
def travel_tasks():
    out = []
    code = {v: k for k, v in travel.CITIES.items()}
    for i, (frm, to, date, n, cabin) in enumerate([
            ("Boston", "Seattle", "2026-12-14", 2, "Economy"), ("Chicago", "Miami", "2026-12-03", 1, "Business"),
            ("Denver", "New York", "2027-01-09", 3, "Premium economy"), ("Austin", "San Francisco", "2026-12-20", 1, "Economy"),
            ("Seattle", "Chicago", "2027-01-15", 4, "Business"), ("Miami", "Denver", "2026-12-28", 2, "Premium economy"),
            ("New York", "Austin", "2027-02-02", 1, "Business"), ("San Francisco", "Boston", "2026-12-11", 2, "Economy")]):
        oracle = [["fill", "From", frm], ["fill", "To", to], ["fill", "Departure date", date]]
        if n > 1:
            oracle.append(["select", "Passengers", str(n)])
        if cabin != "Economy":
            oracle.append(["click", cabin])
        oracle.append(["click", "Search flights"])
        out.append(_task("travel.search", "travel", i,
                         f"Search for {cabin} class flights from {frm} to {to} on {date} for {n} "
                         f"passenger{'s' if n > 1 else ''}.", "/travel/", [
                             {"type": "state", "path": "last_search", "op": "subset",
                              "value": {"from": code[frm], "to": code[to], "date": date, "passengers": n, "cabin": cabin}},
                             {"type": "state", "path": "bookings", "op": "length", "value": 0}], oracle))
    travellers = [("Nina", "Brooks", "nina.brooks@example.com"), ("Owen", "Clarke", "owen.clarke@example.com"),
                  ("Priya", "Desai", "priya.desai@example.com"), ("Rafael", "Lima", "rafael.lima@example.com"),
                  ("Sofia", "Rossi", "sofia.rossi@example.com"), ("Theo", "Martin", "theo.martin@example.com"),
                  ("Uma", "Patel", "uma.patel@example.com"), ("Victor", "Hugo", "victor.hugo@example.com")]
    routes = [("Boston", "Chicago", "2026-12-05"), ("Seattle", "Denver", "2026-12-09"), ("Miami", "New York", "2027-01-12"),
              ("Austin", "Boston", "2026-12-18"), ("San Francisco", "Seattle", "2027-01-20"),
              ("Chicago", "Austin", "2026-12-22"), ("Denver", "Miami", "2027-02-06"), ("New York", "San Francisco", "2026-12-30")]
    for i, ((frm, to, date), (first, last, email)) in enumerate(zip(routes, travellers)):
        flight = min((f for f in travel.flights(code[frm], code[to], date) if f["stops"] == 0),
                     key=lambda f: f["base"])["flight"]
        out.append(_task("travel.book_cheapest_nonstop", "travel", i,
                         f"Book the cheapest nonstop flight from {frm} to {to} on {date} for one passenger: "
                         f"{first} {last}, email {email}.", "/travel/", [
                             {"type": "state", "path": "bookings", "op": "length", "value": 1},
                             {"type": "state", "path": "bookings[0]", "op": "subset",
                              "value": {"flight": flight, "from": code[frm], "to": code[to], "date": date,
                                        "passengers": 1, "first": first, "last": last, "email": email}}],
                         [["fill", "From", frm], ["fill", "To", to], ["fill", "Departure date", date],
                          ["click", "Search flights"], ["check", "Nonstop only"], ["click", "Update results"],
                          ["click", f"Select {flight}"], ["fill", "First name", first], ["fill", "Last name", last],
                          ["fill", "Email", email], ["click", "Confirm booking"]]))
    for i, ((frm, to, date), (first, last, email)) in enumerate(zip(
            [("Boston", "Miami", "2027-01-04"), ("Seattle", "New York", "2026-12-16"),
             ("Chicago", "Denver", "2027-02-10"), ("Austin", "Seattle", "2026-12-26")],
            [("Ava", "Chen", "ava.chen@example.com"), ("Ben", "Okafor", "ben.okafor@example.com"),
             ("Cara", "Silva", "cara.silva@example.com"), ("Dan", "Weber", "dan.weber@example.com")])):
        flight = min(travel.flights(code[frm], code[to], date), key=lambda f: f["dep"])["flight"]
        out.append(_task("travel.book_earliest_business", "travel", i,
                         f"Book the earliest departing Business class flight from {frm} to {to} on {date} for "
                         f"{first} {last} ({email}).", "/travel/", [
                             {"type": "state", "path": "bookings", "op": "length", "value": 1},
                             {"type": "state", "path": "bookings[0]", "op": "subset",
                              "value": {"flight": flight, "cabin": "Business", "date": date, "from": code[frm],
                                        "to": code[to], "first": first, "last": last, "email": email}}],
                         [["fill", "From", frm], ["fill", "To", to], ["fill", "Departure date", date],
                          ["click", "Business"], ["click", "Search flights"], ["select", "Sort by", "Departure time"],
                          ["click", "Update results"], ["click", f"Select {flight}"], ["fill", "First name", first],
                          ["fill", "Last name", last], ["fill", "Email", email], ["click", "Confirm booking"]],
                         unseen=True))
    return out


# ----------------------------------------------------------------------------------------------- tracker
def tracker_tasks():
    out = []
    T = {n: title for n, title, *_ in tracker.ISSUES}
    total = len(tracker.ISSUES)
    for i, (title, label, prio) in enumerate([
            ("Add export to PDF", "feature", "high"), ("Fix crash on empty cart", "bug", "high"),
            ("Document webhook retries", "docs", "low"), ("Remove legacy cron jobs", "chore", "medium"),
            ("Support SSO login", "feature", "medium"), ("Header overlaps menu on tablets", "bug", "low"),
            ("Explain billing cycles in FAQ", "docs", "medium"), ("Rotate API signing keys", "chore", "high")]):
        oracle = [["click", "New issue"], ["fill", "Title", title]]
        if label != "bug":
            oracle.append(["select", "Label", label])
        if prio != "medium":
            oracle.append(["select", "Priority", prio])
        oracle.append(["click", "Create issue"])
        out.append(_task("tracker.create", "tracker", i,
                         f'Create a new issue titled "{title}" with the label {label} and {prio} priority.',
                         "/tracker/", [
                             {"type": "state", "path": "issues", "op": "contains",
                              "value": {"title": title, "label": label, "priority": prio, "status": "open"}},
                             {"type": "state", "path": "issues", "op": "length", "value": total + 1}], oracle))

    def find(n):
        return [["fill", "Search issues", T[n]], ["click", "Filter"], ["click", f"#{n} {T[n]}"]]

    for i, n in enumerate([4, 13, 21, 7, 18, 10, 2, 15]):
        out.append(_task("tracker.close", "tracker", i, f'Close the issue "{T[n]}".', "/tracker/", [
            {"type": "state", "path": f"issues[number={n}].status", "op": "equals", "value": "closed"},
            {"type": "state", "path": "issues", "op": "count", "value": {"where": {"status": "closed"}, "equals": 3}}],
            find(n) + [["click", "Close issue"]]))
    for i, (n, who) in enumerate([(8, "Ben"), (12, "Chloe"), (2, "Dev"), (18, "Ana"), (11, "Chloe"), (19, "Ben"),
                                  (15, "Ana"), (22, "Dev")]):
        out.append(_task("tracker.assign", "tracker", i, f'Assign the issue "{T[n]}" to {who}.', "/tracker/", [
            {"type": "state", "path": f"issues[number={n}].assignee", "op": "equals", "value": who},
            {"type": "state", "path": "issues", "op": "count", "value": {"where": {"assignee": who},
                                                                          "equals": _assigned(who) + 1}}],
            find(n) + [["select", "Assignee", who], ["click", "Update assignee"]]))
    for i, (n, text) in enumerate([(13, "Reproduced on Android 14."), (21, "Profiling shows slow queries."),
                                   (6, "CSV should include headers."), (17, "Spanish review is scheduled.")]):
        out.append(_task("tracker.comment", "tracker", i, f'Add the comment "{text}" to the issue "{T[n]}".', "/tracker/", [
            {"type": "state", "path": f"issues[number={n}].comments", "op": "equals", "value": [text]}],
            find(n) + [["fill", "Comment", text], ["click", "Add comment"]], unseen=True))
    return out


def _assigned(who):
    return sum(1 for issue in tracker.ISSUES if issue[4] == who)


# ----------------------------------------------------------------------------------------------- wiki
def wiki_tasks():
    out = []
    for i, title in enumerate(["Port Amsel", "Kestrel Isles", "Lake Venn", "Saint Orel", "Marenthia",
                               "Sirrah Mountains", "Fennwick", "Taskari Republic"]):
        out.append(_task("wiki.open_article", "wiki", i, f"Open the OpenAtlas article about {title}.", "/wiki/", [
            {"type": "url", "op": "path_equals", "value": f"/wiki/article/{wiki.slug(title)}"}],
            [["fill", "Search OpenAtlas", title], ["click", "Search"], ["click", title]]))
    for i, (title, section) in enumerate([("Veloria", "Economy"), ("Harrowgate", "Transport"), ("Amber Coast", "Culture"),
                                          ("Lowen", "Geography"), ("Duvania", "Transport"), ("New Brannock", "Economy"),
                                          ("Oskaland", "Culture"), ("Lake Venn", "Geography")]):
        visible = ("(() => { const h = document.getElementById(%r); if (!h) return 'missing';"
                   " const r = h.getBoundingClientRect(); return (r.bottom > 0 && r.top < innerHeight) ?"
                   " 'visible' : 'offscreen'; })()" % section.lower())
        out.append(_task("wiki.section", "wiki", i,
                         f"Go to the {section} section of the OpenAtlas article about {title}.", "/wiki/", [
                             {"type": "url", "op": "path_equals", "value": f"/wiki/article/{wiki.slug(title)}"},
                             {"type": "page", "locator": visible, "op": "equals", "value": "visible"}],
                         [["fill", "Search OpenAtlas", title], ["click", "Search"], ["click", title],
                          ["click", section]]))
    for i, country in enumerate(["Veloria", "Duvania", "Oskaland", "Taskari Republic"]):
        capital = wiki.COUNTRIES[country]
        out.append(_task("wiki.capital", "wiki", i, f"Open the OpenAtlas article about the capital city of {country}.",
                         "/wiki/", [{"type": "url", "op": "path_equals", "value": f"/wiki/article/{wiki.slug(capital)}"}],
                         [["fill", "Search OpenAtlas", country], ["click", "Search"], ["click", country],
                          ["click", capital]], unseen=True))
    return out


def tasks():
    return shop_tasks() + mail_tasks() + travel_tasks() + tracker_tasks() + wiki_tasks()
