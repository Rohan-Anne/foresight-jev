"""OpenAtlas: a small fictional encyclopedia with search, long articles, contents links and cross-links.

Fictional places so that a model cannot shortcut navigation from prior knowledge (e.g. capitals).
"""

import hashlib

from .common import Response, button, esc, form, layout, norm, not_found, text_input

SITE = "OpenAtlas"
SECTIONS = ["History", "Geography", "Economy", "Culture", "Transport"]
# title -> (kind, capital-or-country, short description)
COUNTRIES = {
    "Veloria": "Port Amsel", "Kestrel Isles": "Harrowgate", "Duvania": "Saint Orel", "Marenthia": "Lowen",
    "Taskari Republic": "New Brannock", "Oskaland": "Fennwick",
}
OTHER = ["Amber Coast", "Sirrah Mountains", "Lake Venn"]
WORDS = ("river valley harbor market council trade festival railway granite orchard canal bridge museum archive "
         "shipyard plateau monsoon textile ferry citadel dialect choir lantern copper vineyard tramway").split()


def slug(title):
    return title.lower().replace(" ", "-")


def _articles():
    arts = {}
    for country, capital in COUNTRIES.items():
        arts[slug(country)] = {"title": country, "kind": "country", "capital": capital}
        arts[slug(capital)] = {"title": capital, "kind": "city", "country": country}
    for title in OTHER:
        arts[slug(title)] = {"title": title, "kind": "region"}
    return arts


ARTICLES = _articles()


def paragraph(title, section, n):
    seed = hashlib.sha256(f"{title}|{section}|{n}".encode()).digest()
    words = [WORDS[b % len(WORDS)] for b in seed[:18]]
    return (f"The {section.lower()} of {title} is often described through its {words[0]}s and {words[1]}s. "
            f"Records mention a {words[2]} near the {words[3]}, later joined by a {words[4]} and a {words[5]}. "
            f"Visitors today notice the {words[6]} district, the old {words[7]}, and the {words[8]} that "
            f"connects the {words[9]} to the {words[10]}. Local accounts also describe a {words[11]} beside the "
            f"{words[12]}, a {words[13]} by the {words[14]}, and seasonal {words[15]}s that shape everyday life.")


def initial_state(variant):
    return {"visits": []}


NAV = [("Main page", "/wiki/"), ("All articles", "/wiki/all")]


def _page(title, body):
    return layout(SITE, NAV, title, body)


def _search_box(q=""):
    return form("/wiki/search", text_input("Search OpenAtlas", "q", q) + button("Search"), method="get")


def article(req, key):
    art = ARTICLES.get(key)
    if not art:
        return not_found("Article not found")
    req.state["visits"].append(key)
    if art["kind"] == "country":
        info = f'<p>Capital: <a href="/wiki/article/{slug(art["capital"])}">{esc(art["capital"])}</a></p>'
        lead = f"{art['title']} is a country in the OpenAtlas world. Its capital is {art['capital']}."
    elif art["kind"] == "city":
        info = f'<p>Country: <a href="/wiki/article/{slug(art["country"])}">{esc(art["country"])}</a></p>'
        lead = f"{art['title']} is the capital city of {art['country']}."
    else:
        info, lead = "", f"{art['title']} is a region described in OpenAtlas."
    toc = "".join(f'<li><a href="#{s.lower()}">{s}</a></li>' for s in SECTIONS)
    sections = "".join(
        f'<h2 id="{s.lower()}">{s}</h2>' + "".join(f"<p>{paragraph(art['title'], s, n)}</p>" for n in range(4))
        for s in SECTIONS)
    body = (f"<div class=card><h1>{esc(art['title'])}</h1><p>{esc(lead)}</p>{info}"
            f"<nav aria-label=Contents><strong>Contents</strong><ol>{toc}</ol></nav></div>"
            f"<div class=card>{sections}</div>")
    return _page(art["title"], body)


def handle(req) -> Response:
    path = req.path.rstrip("/") or "/"
    if req.method != "GET":
        return not_found()
    if path == "/":
        featured = "".join(f'<li><a href="/wiki/article/{slug(t)}">{esc(t)}</a></li>' for t in OTHER)
        return _page("Main page", f"<h1>Welcome to {SITE}</h1><div class=card>{_search_box()}</div>"
                                  f"<div class=card><h2>Featured articles</h2><ul>{featured}</ul></div>")
    if path == "/all":
        items = "".join(f'<li><a href="/wiki/article/{k}">{esc(a["title"])}</a></li>'
                        for k, a in sorted(ARTICLES.items()))
        return _page("All articles", f"<h1>All articles</h1><ul>{items}</ul>")
    if path == "/search":
        q = req.query.get("q", "")
        tokens = norm(q).split()
        found = [(k, a) for k, a in sorted(ARTICLES.items()) if tokens and all(t in norm(a["title"]) for t in tokens)]
        rows = "".join(f'<li><a href="/wiki/article/{k}">{esc(a["title"])}</a></li>' for k, a in found)
        return _page("Search", f"<div class=card>{_search_box(q)}</div><h1>Search results</h1>"
                               + (f"<ul>{rows}</ul>" if rows else "<p>No articles found.</p>"))
    if path.startswith("/article/"):
        return article(req, path.split("/")[-1])
    return not_found()
