"""Dedicated Chrome + Browser Harness daemon, and per-episode isolated browser contexts.

Every episode runs in a brand-new incognito-like browser context (no cookies, storage or cache shared with other
episodes or with your personal Chrome). Import this module only after `config.apply_browser_env()`.
"""

import json
import os
import signal
import subprocess
import time
import urllib.request

from . import config

PROFILE = config.RUNTIME / "chrome-profile"
RECORD = config.RUNTIME / "chrome.json"


def chrome_version():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{config.cdp_port()}/json/version", timeout=2) as response:
            return json.loads(response.read()).get("Browser")
    except OSError:
        return None


def start_chrome(headless=True):
    if chrome_version():
        return "already running"
    chrome = config.setting("JEVBENCH_CHROME", config.CHROME_DEFAULT)
    if not os.path.exists(chrome):
        raise RuntimeError(f"Chrome not found at {chrome}; set JEVBENCH_CHROME in .env")
    config.RUNTIME.mkdir(parents=True, exist_ok=True)
    cmd = [chrome, f"--user-data-dir={PROFILE}", f"--remote-debugging-port={config.cdp_port()}",
           "--remote-debugging-address=127.0.0.1", "--no-first-run", "--no-default-browser-check",
           "--disable-background-networking", "--disable-component-update", "--disable-sync",
           "--disable-features=Translate,OptimizationHints,MediaRouter", "--password-store=basic",
           "--use-mock-keychain", "--window-size=1280,900", "about:blank"]
    if headless:
        cmd.insert(1, "--headless=new")
    log = (config.RUNTIME / "chrome.log").open("ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
    started = subprocess.check_output(["ps", "-p", str(proc.pid), "-o", "lstart="], text=True).strip()
    RECORD.write_text(json.dumps({"pid": proc.pid, "started": started, "headless": headless}))
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if chrome_version():
            return "started"
        if proc.poll() is not None:
            raise RuntimeError(f"Chrome exited; see {config.RUNTIME / 'chrome.log'}")
        time.sleep(0.25)
    raise RuntimeError("Chrome did not open its debugging port")


def running_headless():
    if not (chrome_version() and RECORD.exists()):
        return False
    return bool(json.loads(RECORD.read_text()).get("headless"))


def ensure_daemon():
    from browser_harness.admin import ensure_daemon as ensure

    ensure()


def stop_all():
    messages = []
    try:
        from browser_harness.admin import restart_daemon

        restart_daemon()
        messages.append("daemon: stopped")
    except Exception as error:  # noqa: BLE001
        messages.append(f"daemon: {error}")
    if RECORD.exists():
        data = json.loads(RECORD.read_text())
        current = subprocess.run(["ps", "-p", str(data["pid"]), "-o", "lstart="], capture_output=True,
                                 text=True).stdout.strip()
        if current and current == data["started"]:
            os.kill(data["pid"], signal.SIGTERM)
            messages.append("chrome: stopped")
        RECORD.unlink()
    return messages


def isolated_browser_class(cookies=None):
    """Subclass of the UNMODIFIED upstream Browser that opens its tab inside a fresh browser context.

    It also counts failed freshness checks and stale actions by reason in `self.stale`, because upstream retries
    them silently and an episode can spend its whole budget re-choosing an action that never executes.
    """
    from jev_ultrafast import browser as module

    class IsolatedBrowser(module.Browser):
        def fresh(self, page, action=None):
            ok = super().fresh(page, action)
            if not ok:
                key = f"fresh_failed:{action['kind'] if action else 'page'}"
                self.stale[key] = self.stale.get(key, 0) + 1
            return ok

        def act(self, action, page, text=None):
            try:
                return super().act(action, page, text=text)
            except module.StalePage as error:
                key = f"act_stale:{action['kind']}:{error}"
                self.stale[key] = self.stale.get(key, 0) + 1
                raise

        def __init__(self, url):
            self.stale = {}
            ensure_daemon()
            original = module.cdp
            self.context_id = original("Target.createBrowserContext")["browserContextId"]
            if cookies:
                original("Storage.setCookies", cookies=cookies, browserContextId=self.context_id)

            def contextual(method, **kwargs):
                if method == "Target.createTarget":
                    kwargs["browserContextId"] = self.context_id
                return original(method, **kwargs)

            module.cdp = contextual
            try:
                super().__init__(url)
            except Exception:
                original("Target.disposeBrowserContext", browserContextId=self.context_id)
                raise
            finally:
                module.cdp = original

        def close(self):
            try:
                super().close()
            finally:
                module.cdp("Target.disposeBrowserContext", browserContextId=self.context_id)

    return IsolatedBrowser


class EvalPage:
    """Read-only access to the episode's final browser state for page/url checks."""

    def __init__(self, browser):
        self.browser = browser

    def url(self):
        return self.browser.evaluate("location.href")

    def run(self, js):
        response = self.browser.call("Runtime.evaluate", expression=js, returnByValue=True, awaitPromise=True)
        if response.get("exceptionDetails"):
            raise RuntimeError(f"locator raised: {response['exceptionDetails'].get('text')}")
        return response.get("result", {}).get("value")

    def run_at(self, url, js):
        from browser_harness.helpers import cdp

        target = cdp("Target.createTarget", url="about:blank", background=True,
                     browserContextId=self.browser.context_id)["targetId"]
        try:
            session = cdp("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
            cdp("Page.navigate", session_id=session, url=url)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                state = cdp("Runtime.evaluate", session_id=session, expression="document.readyState",
                            returnByValue=True)
                if state.get("result", {}).get("value") == "complete":
                    break
                time.sleep(0.1)
            response = cdp("Runtime.evaluate", session_id=session, expression=js, returnByValue=True,
                           awaitPromise=True)
            if response.get("exceptionDetails"):
                raise RuntimeError(f"locator raised: {response['exceptionDetails'].get('text')}")
            return response.get("result", {}).get("value")
        finally:
            cdp("Target.closeTarget", targetId=target)


def ensure_text_model():
    """Start local Ollama if the configured text helper is a local Ollama endpoint that is not running."""
    from urllib.parse import urlsplit

    base = config.setting("TEXT_MODEL_BASE_URL") or ""
    parts = urlsplit(base)
    if parts.hostname not in ("127.0.0.1", "localhost") or not base.rstrip("/").endswith("/v1"):
        return "remote"
    tags = base.rstrip("/")[:-3] + "/api/tags"
    try:
        with urllib.request.urlopen(tags, timeout=2):
            return "running"
    except OSError:
        pass
    import shutil

    ollama = shutil.which("ollama") or "/opt/homebrew/bin/ollama"
    if not os.path.exists(ollama):
        raise RuntimeError(f"Text model at {base} is not running and Ollama is not installed")
    log = (config.RUNTIME / "ollama.log").open("ab")
    env = {**os.environ, "OLLAMA_HOST": f"{parts.hostname}:{parts.port}", "OLLAMA_NO_CLOUD": "1"}
    subprocess.Popen([ollama, "serve"], stdout=log, stderr=log, env=env, start_new_session=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(tags, timeout=2):
                return "started"
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("Ollama did not start; see .runtime/ollama.log")
