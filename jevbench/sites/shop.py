"""Northwind Market: catalog search, filters, sorting, pagination, cart, wishlist and checkout."""

from .common import Response, button, checkbox, esc, form, hidden, layout, norm, not_found, redirect, select, text_input

SITE = "Northwind Market"
CATEGORIES = ["Laptops", "Headphones", "Kitchen", "Books", "Outdoor"]
# sku, name, category, price (cents), rating (tenths). Prices and ratings are unique within each category.
PRODUCTS = [
    ("LP-101", "Aero 13 Ultrabook", "Laptops", 89900, 44), ("LP-102", "Forge 15 Gaming Laptop", "Laptops", 149900, 46),
    ("LP-103", "Slate 14 Business Laptop", "Laptops", 109900, 41), ("LP-104", "Pocket 11 Chromebook", "Laptops", 32900, 38),
    ("LP-105", "Studio 16 Creator Laptop", "Laptops", 189900, 48),
    ("HP-201", "Quiet Comfort Headphones", "Headphones", 24900, 47), ("HP-202", "Bassline Wireless Earbuds", "Headphones", 7900, 39),
    ("HP-203", "Studio Monitor Headphones", "Headphones", 14900, 45), ("HP-204", "Runner Sport Earbuds", "Headphones", 4900, 36),
    ("HP-205", "Voyager Travel Headset", "Headphones", 18900, 43),
    ("KT-301", "Copper Chef Frying Pan", "Kitchen", 3900, 42), ("KT-302", "Barista Espresso Machine", "Kitchen", 42900, 46),
    ("KT-303", "Precision Kitchen Scale", "Kitchen", 2400, 44), ("KT-304", "Cast Iron Dutch Oven", "Kitchen", 7900, 49),
    ("KT-305", "Turbo Blender Pro", "Kitchen", 12900, 40),
    ("BK-401", "The Quiet Algorithm", "Books", 1800, 45), ("BK-402", "Gardens of the North", "Books", 2200, 41),
    ("BK-403", "A Field Guide to Rivers", "Books", 2900, 47), ("BK-404", "Practical Statistics Handbook", "Books", 4400, 43),
    ("BK-405", "Midnight at the Observatory", "Books", 1500, 39),
    ("OD-501", "Summit Trekking Backpack", "Outdoor", 13900, 46), ("OD-502", "Lakeside Camping Tent", "Outdoor", 25900, 44),
    ("OD-503", "Trailblazer Hiking Poles", "Outdoor", 5900, 42), ("OD-504", "Ember Camp Stove", "Outdoor", 8900, 48),
    ("OD-505", "Glacier Sleeping Bag", "Outdoor", 16900, 40),
]
BY_SKU = {p[0]: {"sku": p[0], "name": p[1], "category": p[2], "price": p[3], "rating": p[4]} for p in PRODUCTS}
SORTS = [("relevance", "Relevance"), ("price_asc", "Price: low to high"), ("price_desc", "Price: high to low"),
         ("rating", "Customer rating")]
SHIPPING = ["Standard", "Express", "Overnight"]
PER_PAGE = 5


def money(cents):
    return f"${cents / 100:,.2f}"


def initial_state(variant):
    return {"cart": [dict(item) for item in variant.get("cart", [])], "wishlist": [], "orders": [],
            "next_order": 1001}


def _nav(state):
    count = sum(i["qty"] for i in state["cart"])
    return [("Home", "/shop/"), (f"Cart ({count})", "/shop/cart"), ("Wishlist", "/shop/wishlist"),
            ("Orders", "/shop/orders")]


def _page(state, title, body, **kw):
    return layout(SITE, _nav(state), title, body, **kw)


def _search_box(q=""):
    return form("/shop/search", text_input("Search products", "q", q) + button("Search"), method="get")


def home(req):
    cats = "".join(f'<li><a href="/shop/search?category={esc(c)}">{esc(c)}</a></li>' for c in CATEGORIES)
    body = (f"<h1>Welcome to {SITE}</h1><div class=card>{_search_box()}</div>"
            f"<div class=card><h2>Browse categories</h2><ul>{cats}</ul></div>")
    return _page(req.state, "Home", body)


def search(req):
    q, category = req.query.get("q", ""), req.query.get("category", "")
    sort = req.query.get("sort", "relevance")
    try:
        page = max(1, int(req.query.get("page", "1")))
    except ValueError:
        page = 1
    tokens = norm(q).split()
    items = [p for p in BY_SKU.values()
             if (not category or p["category"] == category)
             and all(t in norm(p["name"] + " " + p["category"]) for t in tokens)]
    if sort == "price_asc":
        items.sort(key=lambda p: p["price"])
    elif sort == "price_desc":
        items.sort(key=lambda p: -p["price"])
    elif sort == "rating":
        items.sort(key=lambda p: -p["rating"])
    pages = max(1, -(-len(items) // PER_PAGE))
    page = min(page, pages)
    shown = items[(page - 1) * PER_PAGE: page * PER_PAGE]
    filters = form("/shop/search", (
        text_input("Search products", "q", q)
        + select("Category", "category", [("", "All categories")] + [(c, c) for c in CATEGORIES], category)
        + select("Sort by", "sort", SORTS, sort) + button("Apply")), method="get")
    rows = "".join(
        f'<tr><td><a href="/shop/product/{p["sku"]}">{esc(p["name"])}</a></td><td>{money(p["price"])}</td>'
        f'<td>{p["rating"] / 10:.1f} ★</td><td class=muted>{esc(p["category"])}</td></tr>' for p in shown)
    base = f"/shop/search?q={esc(q)}&category={esc(category)}&sort={esc(sort)}"
    pager = ""
    if page > 1:
        pager += f'<a href="{base}&page={page - 1}">Previous page</a> '
    if page < pages:
        pager += f'<a href="{base}&page={page + 1}">Next page</a>'
    heading = f"{len(items)} results" + (f" in {category}" if category else "")
    body = (f"<div class=card>{filters}</div><h1>{esc(heading)}</h1>"
            + (f"<table>{rows}</table>" if rows else "<p>No products match your search.</p>")
            + f"<p>Page {page} of {pages} {pager}</p>")
    return _page(req.state, "Search", body)


def product(req, sku):
    p = BY_SKU.get(sku)
    if not p:
        return not_found("Product not found")
    qty = select("Quantity", "qty", [(i, i) for i in range(1, 6)], "1")
    body = (f'<div class=card><h1>{esc(p["name"])}</h1><p>{money(p["price"])} · {p["rating"] / 10:.1f} ★ · '
            f'{esc(p["category"])}</p><p class=muted>SKU {p["sku"]}</p>'
            + form("/shop/cart/add", hidden("sku", sku) + qty + button("Add to cart"))
            + form("/shop/wishlist/add", hidden("sku", sku) + button("Add to wishlist", secondary=True))
            + "</div>")
    return _page(req.state, p["name"], body, flash=req.query.get("msg"))


def cart(req):
    items = req.state["cart"]
    if not items:
        return _page(req.state, "Cart", "<h1>Your cart</h1><p>Your cart is empty.</p>", flash=req.query.get("msg"))
    rows, total = "", 0
    for item in items:
        p = BY_SKU[item["sku"]]
        total += p["price"] * item["qty"]
        remove = form("/shop/cart/remove", hidden("sku", p["sku"]) + button("Remove", secondary=True,
                                                                           aria=f"Remove {p['name']}"))
        rows += (f'<tr><td>{esc(p["name"])}</td><td>Qty {item["qty"]}</td><td>{money(p["price"] * item["qty"])}</td>'
                 f"<td>{remove}</td></tr>")
    body = (f"<h1>Your cart</h1><table>{rows}</table><p><strong>Total {money(total)}</strong></p>"
            '<p><a href="/shop/checkout">Proceed to checkout</a></p>')
    return _page(req.state, "Cart", body, flash=req.query.get("msg"))


def checkout(req, values=None, error=None):
    if not req.state["cart"]:
        return _page(req.state, "Checkout", "<h1>Checkout</h1><p>Your cart is empty.</p>")
    v = values or {}
    body = "<h1>Checkout</h1><div class=card>" + form("/shop/checkout", (
        text_input("Full name", "name", v.get("name", "")) + text_input("Street address", "street", v.get("street", ""))
        + text_input("City", "city", v.get("city", "")) + text_input("ZIP code", "zip", v.get("zip", ""))
        + select("Shipping method", "shipping", [(s, s) for s in SHIPPING], v.get("shipping", "Standard"))
        + "<p>" + checkbox("Gift wrap", "gift", v.get("gift") == "1") + "</p>" + button("Place order"))) + "</div>"
    return _page(req.state, "Checkout", body, error=error)


def handle(req) -> Response:
    s, path = req.state, req.path.rstrip("/") or "/"
    if req.method == "GET":
        if path == "/":
            return home(req)
        if path == "/search":
            return search(req)
        if path.startswith("/product/"):
            return product(req, path.split("/")[-1])
        if path == "/cart":
            return cart(req)
        if path == "/checkout":
            return checkout(req)
        if path == "/wishlist":
            rows = "".join(f'<li><a href="/shop/product/{k}">{esc(BY_SKU[k]["name"])}</a></li>' for k in s["wishlist"])
            return _page(s, "Wishlist", f"<h1>Wishlist</h1><ul>{rows or '<li>Your wishlist is empty.</li>'}</ul>")
        if path == "/orders":
            rows = "".join(f'<li><a href="/shop/orders/{o["id"]}">Order {o["id"]}</a> · {esc(o["shipping"])}</li>'
                           for o in s["orders"])
            return _page(s, "Orders", f"<h1>Your orders</h1><ul>{rows or '<li>No orders yet.</li>'}</ul>")
        if path.startswith("/orders/"):
            order = next((o for o in s["orders"] if o["id"] == path.split("/")[-1]), None)
            if not order:
                return not_found("Order not found")
            lines = "".join(f"<li>{esc(BY_SKU[i['sku']]['name'])} × {i['qty']}</li>" for i in order["items"])
            body = (f"<h1>Order {order['id']} confirmed</h1><div class=card><p>Ship to {esc(order['name'])}, "
                    f"{esc(order['street'])}, {esc(order['city'])} {esc(order['zip'])}</p><p>Shipping: "
                    f"{esc(order['shipping'])}{' · Gift wrapped' if order['gift'] else ''}</p><ul>{lines}</ul></div>")
            return _page(s, f"Order {order['id']}", body)
        return not_found()
    # POST
    sku = req.form.get("sku", "")
    if path == "/cart/add" and sku in BY_SKU:
        try:
            qty = min(5, max(1, int(req.form.get("qty", "1"))))
        except ValueError:
            qty = 1
        existing = next((i for i in s["cart"] if i["sku"] == sku), None)
        if existing:
            existing["qty"] = min(5, existing["qty"] + qty)
        else:
            s["cart"].append({"sku": sku, "qty": qty})
        return redirect(f"/shop/cart?msg=Added+{qty}+×+{BY_SKU[sku]['name'].replace(' ', '+')}+to+your+cart")
    if path == "/cart/remove":
        s["cart"] = [i for i in s["cart"] if i["sku"] != sku]
        return redirect("/shop/cart?msg=Item+removed")
    if path == "/wishlist/add" and sku in BY_SKU:
        if sku not in s["wishlist"]:
            s["wishlist"].append(sku)
        return redirect(f"/shop/product/{sku}?msg=Added+to+your+wishlist")
    if path == "/checkout":
        v = {k: req.form.get(k, "").strip() for k in ("name", "street", "city", "zip", "shipping", "gift")}
        if not s["cart"]:
            return redirect("/shop/cart")
        if not all(v[k] for k in ("name", "street", "city", "zip")) or v["shipping"] not in SHIPPING:
            return checkout(req, v, error="Please fill in your name, street address, city and ZIP code.")
        order = {"id": f"NW-{s['next_order']}", "items": [dict(i) for i in s["cart"]], "name": v["name"],
                 "street": v["street"], "city": v["city"], "zip": v["zip"], "shipping": v["shipping"],
                 "gift": v["gift"] == "1"}
        s["next_order"] += 1
        s["orders"].append(order)
        s["cart"] = []
        return redirect(f"/shop/orders/{order['id']}")
    return not_found()
