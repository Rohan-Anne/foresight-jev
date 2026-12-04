"""Paths, settings and the environment every process (CLI, workers, daemon) shares.

Settings come from the process environment, then `.env` (never overriding the environment).
"""

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "jevbench"
RUNTIME = ROOT / ".runtime"
RESULTS = ROOT / "results"

JEV_DEFAULT_URL = "https://api.typesafe.ai"
CHROME_DEFAULT = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


load_dotenv()


def setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def cdp_port() -> int:
    return int(setting("JEVBENCH_CDP_PORT", "9333"))


def sites_port() -> int:
    return int(setting("JEVBENCH_SITES_PORT", "8900"))


def mock_port() -> int:
    return int(setting("JEVBENCH_MOCK_PORT", "8930"))


def browser_env() -> dict:
    """Browser Harness settings. Must be in os.environ BEFORE browser_harness is imported."""
    return {
        "BU_NAME": "jevbench",
        "BU_CDP_URL": f"http://127.0.0.1:{cdp_port()}",
        "BH_HOME": str(RUNTIME / "browser-harness"),
        "BH_TELEMETRY": "0",
        "BH_TAB_MARKER": "0",
        "BH_UPDATE_CHECK": "0",
        "BH_OPEN_LIVE_URL": "0",
    }


def apply_browser_env() -> None:
    os.environ.update(browser_env())


def backend_env(backend: str) -> dict:
    """Model endpoints for a backend. `jev` = real TypeSafe Jev. `mock` = free local stand-in (plumbing only)."""
    if backend == "mock":
        base = f"http://127.0.0.1:{mock_port()}"
        return {
            "JEVBENCH_JEV_URL": base,
            "TYPESAFE_API_KEY": "mock",
            "TYPESAFE_MODEL": "mock-jev",
            "TEXT_MODEL_BASE_URL": base + "/v1",
            "TEXT_MODEL_API_KEY": "mock",
            "TEXT_MODEL": "mock-text",
            "TEXT_MODEL_EXTRA_JSON": "{}",
        }
    if backend == "jev":
        return {"JEVBENCH_JEV_URL": setting("JEVBENCH_JEV_URL", JEV_DEFAULT_URL)}
    if backend == "laya":
        return {"JEVBENCH_JEV_URL": laya_url(), "TYPESAFE_API_KEY": "local", "TYPESAFE_MODEL": "laya-browser"}
    raise ValueError(f"Unknown backend {backend!r}")


BACKENDS = ("jev", "laya", "mock")
BACKEND_WARNINGS = {
    "mock": "MOCK backend: plumbing test only. These numbers are not Jev results and must not be reported.",
    "laya": "LAYA backend: development only. Laya answered instead of Jev, so accuracy and agreement are Laya's; "
            "token costs are Jev's estimated bill for the same requests. Re-tune on Jev before any final run.",
}


def laya_url() -> str:
    return setting("JEVBENCH_LAYA_URL", "http://127.0.0.1:8791").rstrip("/")


def check_backend(backend: str) -> None:
    """Fail fast with setup instructions when a local backend is not running."""
    if backend != "laya":
        return
    import urllib.request

    try:
        with urllib.request.urlopen(laya_url(), timeout=5) as response:
            response.read()
    except OSError as error:
        raise SystemExit(f"Laya is not answering at {laya_url()} ({error}). Start it with "
                         "`python laya_browser.py serve --port 8791` from the laya-model folder, or set "
                         "JEVBENCH_LAYA_URL.") from error


def file_hash(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        digest.update(str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


PRESENTATION_ONLY = {"report.py", "cli.py", "replay.py", "validate.py"}


def package_hash() -> str:
    """Hash of the code that defines MEASUREMENT (episode execution, metering, sites, tasks, evaluation).
    Techniques are hashed separately; report/CLI code is excluded because reports can be regenerated."""
    files = [p for p in PACKAGE.rglob("*") if p.is_file() and p.suffix in {".py", ".js", ".css", ".html"}
             and "techniques" not in p.relative_to(PACKAGE).parts and "__pycache__" not in p.parts
             and p.name not in PRESENTATION_ONLY]
    return file_hash(files)
