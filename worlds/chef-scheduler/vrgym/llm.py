"""Minimal OpenAI-compatible chat client used by the simulator (and by cascade agents).

Configuration is via environment variables only (see .env.example); nothing is read from files and no keys are
stored. Every call is appended to a usage log with an estimated cost, and a spend cap stops runs that go over budget.
Simulator calls are cached on disk by the exact request, so re-running an episode replays identically and for free.
"""
import fcntl
import hashlib
import json
import os
import random
import threading
import time
from urllib.parse import urlparse

import requests

HOME = os.path.expanduser(os.environ.get("VRGYM_HOME", "~/.cache/vrgym"))
USAGE = os.path.join(HOME, "usage.jsonl")
# USD per token (input, output). Estimates for budgeting only; unknown models count as 0.
PRICE = {
    "gpt-5.4": (2.5e-6, 1.5e-5), "gpt-5.4-mini": (7.5e-7, 4.5e-6), "gpt-5.1": (1.25e-6, 1e-5),
    "gpt-6-luna": (2e-7, 7.5e-7), "gpt-4o-mini": (1.5e-7, 6e-7),
    # Gemini list prices (audio input billed at the text rate here: a slight underestimate for Flash)
    "gemini-3.1-pro-preview": (2e-6, 1.2e-5), "gemini-2.5-pro": (1.25e-6, 1e-5), "gemini-3.8-flash": (1e-6, 3e-6),
    "gemini-2.5-flash": (1e-6, 2.5e-6),
}


class BudgetExceeded(RuntimeError):
    pass


class BadRequest(RuntimeError):
    """A 4xx the server will give again on retry (bad request, auth, unknown model): fail fast with its message."""


class RateLimited(RuntimeError):
    pass


def rate_gate(base_url):
    """Shared request budget for a rate-limited API (e.g. a gateway with a per-user requests/minute limit).

    Set VRGYM_RPM to the limit; every process on this machine then waits for a slot in a shared sliding 60 s window
    (a lock-protected file in VRGYM_HOME), so parallel runs share the limit instead of failing with 429s. Local
    endpoints (localhost, 127.0.0.1) are not counted. Unset = no limit.
    """
    rpm = int(os.environ.get("VRGYM_RPM") or 0)
    if rpm <= 0 or (urlparse(base_url).hostname or "") in ("localhost", "127.0.0.1", "0.0.0.0"):
        return
    os.makedirs(HOME, exist_ok=True)
    path = os.path.join(HOME, "rate_gate.json")
    while True:
        with open(path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                ts = json.loads(f.read() or "[]")
            except ValueError:
                ts = []
            now = time.time()
            ts = [t for t in ts if now - t < 60]
            if len(ts) < rpm:
                ts.append(now)
                f.seek(0), f.truncate(), f.write(json.dumps(ts))
                return
            wait = 60 - (now - min(ts)) + random.uniform(0.05, 0.5)
        time.sleep(wait)


def is_rate_limit(e):
    s = str(e)
    return "429" in s or "Too Many Requests" in s or "Rate limit" in s


class Endpoint:
    """An OpenAI-compatible endpoint from env vars {PREFIX}_BASE_URL, {PREFIX}_API_KEY, {PREFIX}_MODEL, {PREFIX}_CAP."""

    def __init__(self, prefix, model=None, base_url=None, api_key=None, cap=None, tag=None):
        e = os.environ.get
        self.base_url = (base_url or e(f"{prefix}_BASE_URL") or e("OPENAI_BASE_URL") or "https://api.openai.com/v1")
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.api_key = api_key or e(f"{prefix}_API_KEY") or e("OPENAI_API_KEY") or "EMPTY"
        self.model = model or e(f"{prefix}_MODEL")
        self.cap = float(cap if cap is not None else e(f"{prefix}_CAP", "inf"))
        self.tag = tag or prefix.lower()

    def spend(self):
        if not os.path.exists(USAGE):
            return 0.0
        return sum(d.get("usd_est", 0) for d in map(json.loads, open(USAGE)) if d.get("tag") == self.tag)

    def log(self, model, secs, usage):
        pi, po = PRICE.get(model, (0, 0))
        usd = (usage.get("prompt_tokens") or 0) * pi + (usage.get("completion_tokens") or 0) * po
        os.makedirs(HOME, exist_ok=True)
        with open(USAGE, "a") as f:
            f.write(json.dumps(dict(ts=time.time(), model=model, tag=self.tag, secs=round(secs, 1),
                                    prompt_tokens=usage.get("prompt_tokens"),
                                    completion_tokens=usage.get("completion_tokens"), usd_est=round(usd, 6))) + "\n")
        return usd

    def chat(self, retries=8, timeout=180, **body):
        """POST /chat/completions with backoff; returns the parsed JSON response."""
        if self.spend() >= self.cap:
            raise BudgetExceeded(f"{self.tag} spend reached its cap ${self.cap:.2f}")
        body.setdefault("model", self.model)
        t0 = time.time()
        attempt = limited = 0
        while True:
            rate_gate(self.base_url)
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=timeout,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
                if 400 <= r.status_code < 500 and r.status_code not in (408, 409, 429):
                    raise BadRequest(f"{r.status_code} from {body['model']}: {r.text[:800]}")
                r.raise_for_status()
                d = r.json()
                break
            except BadRequest:
                raise
            except Exception as e:
                if is_rate_limit(e) and limited < 30:     # wait out the rate window instead of failing the episode
                    limited += 1
                    time.sleep(random.uniform(20, 40))
                    continue
                attempt += 1
                if attempt >= retries:
                    raise
                time.sleep(min(60, 3 * 2 ** attempt))
        self.log(body["model"], time.time() - t0, d.get("usage") or {})
        return d


class JsonCache:
    """Append-only jsonl cache {k, v}."""

    def __init__(self, path):
        self.path, self.mem, self.lock = path, None, threading.Lock()

    def _load(self):
        if self.mem is None:
            self.mem = {}
            if os.path.exists(self.path):
                for line in open(self.path):
                    try:
                        d = json.loads(line)
                        self.mem[d["k"]] = d["v"]
                    except Exception:
                        pass
        return self.mem

    @staticmethod
    def key(*parts):
        return hashlib.sha256(json.dumps(list(parts)).encode()).hexdigest()

    def get(self, k):
        with self.lock:
            return self._load().get(k)

    def put(self, k, v):
        with self.lock:
            self._load()[k] = v
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(k=k, v=v)) + "\n")
