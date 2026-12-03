"""Tiny server-rendered HTML toolkit shared by the benchmark web apps.

Accessible names matter: the Jev observation names controls from <label for>, aria-label and text, so every
control gets an explicit label. Apps use POST -> redirect -> GET so reloads never repeat a mutation.
"""

import html
from dataclasses import dataclass, field

CSS = """
*{box-sizing:border-box} body{font:15px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;color:#1d2330;background:#f6f7f9}
header{background:#1f3a5f;color:#fff;padding:10px 24px;display:flex;gap:18px;align-items:center}
header a{color:#dfe9f7;text-decoration:none} header strong{font-size:18px;margin-right:12px}
main{max-width:980px;margin:18px auto;padding:0 20px} .card{background:#fff;border:1px solid #dde2ea;border-radius:8px;padding:14px 18px;margin:10px 0}
label{display:block;font-weight:600;margin:8px 0 3px} input[type=text],input[type=email],textarea,select{width:100%;max-width:440px;padding:6px 8px;border:1px solid #b9c2cf;border-radius:5px;font:inherit}
textarea{height:80px} .inline label{display:inline;font-weight:400;margin-right:12px} .row{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
button{background:#2c6bd6;color:#fff;border:0;border-radius:5px;padding:7px 14px;font:inherit;cursor:pointer;margin:8px 6px 0 0}
button.secondary{background:#e7ecf3;color:#1d2330} .flash{background:#e8f6ec;border:1px solid #9fd4ad;padding:8px 12px;border-radius:6px}
.error{background:#fdecec;border:1px solid #f0a5a5;padding:8px 12px;border-radius:6px} table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:6px 8px;border-bottom:1px solid #e3e7ee} .muted{color:#667085;font-size:13px} h1{font-size:24px;margin:8px 0}
"""


def esc(value) -> str:
    return html.escape(str(value), quote=True)


@dataclass
class Request:
    method: str
    path: str
    query: dict
    form: dict
    state: dict
    episode: str


@dataclass
class Response:
    status: int = 200
    body: str = ""
    headers: dict = field(default_factory=dict)


def redirect(location: str) -> Response:
    return Response(status=303, headers={"Location": location})


def not_found(message="Page not found") -> Response:
    return Response(status=404, body=f"<!doctype html><title>Not found</title><main><h1>{esc(message)}</h1></main>")


def layout(site: str, nav: list[tuple[str, str]], title: str, body: str, flash: str | None = None,
           error: str | None = None) -> Response:
    links = "".join(f'<a href="{esc(href)}">{esc(text)}</a>' for text, href in nav)
    notes = (f'<p class="flash" role="status">{esc(flash)}</p>' if flash else "") + (
        f'<p class="error" role="alert">{esc(error)}</p>' if error else "")
    return Response(body=(
        f"<!doctype html><html lang=en><head><meta charset=utf-8><title>{esc(title)} · {esc(site)}</title>"
        f"<style>{CSS}</style></head><body><header><strong>{esc(site)}</strong>{links}</header>"
        f"<main>{notes}{body}</main></body></html>"))


def text_input(label: str, name: str, value="", *, kind="text", placeholder="") -> str:
    ph = f' placeholder="{esc(placeholder)}"' if placeholder else ""
    return (f'<label for="f-{esc(name)}">{esc(label)}</label>'
            f'<input type="{kind}" id="f-{esc(name)}" name="{esc(name)}" value="{esc(value)}"{ph}>')


def textarea(label: str, name: str, value="") -> str:
    return (f'<label for="f-{esc(name)}">{esc(label)}</label>'
            f'<textarea id="f-{esc(name)}" name="{esc(name)}">{esc(value)}</textarea>')


def select(label: str, name: str, options, selected="") -> str:
    opts = "".join(
        f'<option value="{esc(v)}"{" selected" if str(v) == str(selected) else ""}>{esc(t)}</option>'
        for v, t in options)
    return f'<label for="f-{esc(name)}">{esc(label)}</label><select id="f-{esc(name)}" name="{esc(name)}">{opts}</select>'


def checkbox(label: str, name: str, checked=False) -> str:
    return (f'<span class="inline"><input type="checkbox" id="f-{esc(name)}" name="{esc(name)}" value="1"'
            f'{" checked" if checked else ""}><label for="f-{esc(name)}">{esc(label)}</label></span>')


def radios(legend: str, name: str, options, selected="") -> str:
    items = "".join(
        f'<input type="radio" id="f-{esc(name)}-{i}" name="{esc(name)}" value="{esc(v)}"'
        f'{" checked" if str(v) == str(selected) else ""}><label for="f-{esc(name)}-{i}">{esc(t)}</label>'
        for i, (v, t) in enumerate(options))
    return f'<fieldset class="inline"><legend>{esc(legend)}</legend>{items}</fieldset>'


def hidden(name: str, value) -> str:
    return f'<input type="hidden" name="{esc(name)}" value="{esc(value)}">'


def button(text: str, *, secondary=False, aria=None) -> str:
    cls = ' class="secondary"' if secondary else ""
    label = f' aria-label="{esc(aria)}"' if aria else ""
    return f'<button type="submit"{cls}{label}>{esc(text)}</button>'


def form(action: str, inner: str, method="post") -> str:
    return f'<form action="{esc(action)}" method="{method}">{inner}</form>'


def norm(text) -> str:
    return " ".join(str(text or "").lower().split())
