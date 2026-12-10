"""Network side of data sourcing. This is the only sourcing module that imports urllib, and it is listed in
tests/test_provider_transport_gate.py as a gated network module. Nothing here runs unless the CLI has checked
privacy.network_allowed and the domain is on the approved list. Robots.txt is checked before every page."""
from __future__ import annotations

import datetime as _dt
import hashlib
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from typing import Callable

from aistudio.sourcing import SourceRefused, RateLimiter

DEFAULT_UA = "aistudio-sourcing/1.0 (+approved-sources-only)"


def host_of(url: str) -> str | None:
    return urllib.parse.urlsplit(url).hostname


def check_url(url: str, approved: list[str]) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SourceRefused(f"not an http(s) URL: {url}")
    host = parts.hostname.lower()
    if host not in {d.lower() for d in approved}:
        raise SourceRefused(f"{host} is not on the approved list; approve it in config first")
    return host


def robots_allowed(robots_txt: str, user_agent: str, url: str) -> bool:
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(robots_txt.splitlines())
    return rp.can_fetch(user_agent, url)


def robots_url(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    return f"{p.scheme}://{p.netloc}/robots.txt"



# ---- fetch -----------------------------------------------------------------------
@dataclass
class Fetched:
    url: str
    status: int
    body: str
    sha256: str
    fetched_at: str


Opener = Callable[[str, float], tuple[int, str]]  # (url, timeout) -> (status, body)


def _robots_text(url: str, opener: Opener) -> str | None:
    """Returns robots.txt text, "" when there is none (404), or None when it could not be read."""
    try:
        status, body = opener(robots_url(url), 10.0)
    except urllib.error.HTTPError as exc:
        return "" if exc.code == 404 else None
    except Exception:  # noqa: BLE001 - any failure to read robots means do not fetch
        return None
    if status == 404:
        return ""
    if status != 200:
        return None
    return body


def fetch(url: str, *, approved: list[str], opener: Opener, limiter: RateLimiter | None = None,
          user_agent: str = DEFAULT_UA, timeout: float = 15.0) -> Fetched:
    domain = check_url(url, approved)
    robots = _robots_text(url, opener)
    if robots is None:
        raise SourceRefused(f"robots.txt for {domain} could not be read; not fetching")
    if not robots_allowed(robots, user_agent, url):
        raise SourceRefused(f"robots.txt for {domain} disallows this path")
    (limiter or RateLimiter()).wait(domain)
    status, body = opener(url, timeout)
    if status != 200:
        raise SourceRefused(f"{url} returned status {status}")
    return Fetched(url=url, status=status, body=body, sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
                   fetched_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))


def open_url(url: str, timeout: float) -> tuple[int, str]:
    """The real opener. Callers must check privacy.network_allowed before using it."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")
