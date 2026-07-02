"""Web search backend.

Uses DuckDuckGo via the `duckduckgo-search` / `ddgs` package — no API key
required, which is the closest analog to Claude Code's built-in WebSearch
tool that we can ship in a standalone agent.

Proxy handling: ddgs inherits HTTPS_PROXY/HTTP_PROXY from the environment.
The agent's .env often points those at a mihomo/clash instance for routing
LLM-related traffic through CN-friendly upstreams. That proxy is frequently
broken for the search engines ddgs scrapes (Brave / DuckDuckGo / Bing all
fail TLS handshake through it), even when *direct* access from the same
host works fine. So we explicitly clear the proxy env vars around ddgs
calls by default. Set WEB_SEARCH_PROXY in .env to opt back into a proxy.

Retry behavior: ddgs' Rust HTTP backend (primp) intermittently fails with
Rustls errors like `SelectedUnofferedKxGroup` or `tls handshake eof` when
CDNs flare up against the emulated TLS fingerprint. The success rate on a
single call is ~60-70%; three attempts with a fresh DDGS instance each
time gets us to ~95%. Each retry creates a new DDGS to get a fresh
connection pool and cookie jar.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, List

from config import settings

logger = logging.getLogger(__name__)


# How many times to retry a single ddgs call before giving up. Each retry
# builds a fresh DDGS() instance so the underlying primp connection pool,
# cookie jar, and TLS state are reset.
SEARCH_RETRIES = int(os.getenv("WEB_SEARCH_RETRIES", "3"))
SEARCH_RETRY_BACKOFF_S = float(os.getenv("WEB_SEARCH_RETRY_BACKOFF_S", "1.5"))

# DDG is GFW-blocked from CN networks and the local mihomo proxy typically
# doesn't route duckduckgo.com through a working upstream. Each failed query
# burns ~12s × SEARCH_RETRIES before Bing fallback kicks in. Set this to skip
# DDG entirely — image search goes straight to Bing (0.2s direct), web text
# search returns [] (no Bing web fallback implemented; image-edit prompts
# don't need it).
DISABLE_DDG = os.getenv("WEB_SEARCH_DISABLE_DDG", "").lower() in ("1", "true", "yes", "on")


_PROXY_ENV_KEYS = (
    "HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy",
    "ALL_PROXY", "all_proxy",
)


@contextmanager
def _scoped_proxy(proxy: str | None) -> Iterator[None]:
    """Within the block, set HTTPS_PROXY etc. to `proxy` (or clear them if
    proxy is None). Restores the previous values on exit."""
    saved: dict[str, str] = {}
    try:
        for key in _PROXY_ENV_KEYS:
            if key in os.environ:
                saved[key] = os.environ.pop(key)
        if proxy:
            os.environ["HTTPS_PROXY"] = proxy
            os.environ["HTTP_PROXY"] = proxy
            os.environ["https_proxy"] = proxy
            os.environ["http_proxy"] = proxy
        yield
    finally:
        for key in _PROXY_ENV_KEYS:
            os.environ.pop(key, None)
        for key, value in saved.items():
            os.environ[key] = value


def _resolve_proxy() -> str | None:
    """Return the proxy ddgs should use, or None to disable proxying entirely.

    Priority:
      1. WEB_SEARCH_PROXY if set (including WEB_SEARCH_PROXY="" to disable)
      2. None — direct connection (bypasses the broken system proxy)
    """
    val = os.getenv("WEB_SEARCH_PROXY")
    if val is None:
        return None  # default: direct
    return val.strip() or None


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


@dataclass
class ImageResult:
    title: str
    url: str           # page URL
    image_url: str     # direct image URL


class WebSearchBackend:
    """DuckDuckGo-backed web/image search. Swap implementations here to plug in
    Tavily / SerpAPI / Brave / Google CSE without touching the rest of the agent."""

    def __init__(self, web_limit: int | None = None, image_limit: int | None = None):
        self.web_limit = web_limit or settings.web_search_limit
        self.image_limit = image_limit or settings.image_search_limit

    def web(self, query: str) -> List[WebResult]:
        if DISABLE_DDG:
            logger.debug(f"DDG disabled (WEB_SEARCH_DISABLE_DDG=1); web search skipped for {query!r}")
            return []
        results: List[WebResult] = []
        last_err: Exception | None = None
        for attempt in range(1, SEARCH_RETRIES + 1):
            try:
                raw = self._web_once(query)
                if raw:
                    # Dedup by URL across attempts; keep first occurrence.
                    seen = {r.url for r in results}
                    for r in raw:
                        if r.url not in seen:
                            results.append(r)
                            seen.add(r.url)
                # Even an empty list means the call succeeded — don't retry.
                if results or raw is not None:
                    return results
            except Exception as e:
                last_err = e
                logger.debug(f"web search attempt {attempt}/{SEARCH_RETRIES} for {query!r} failed: {e}")
                if attempt < SEARCH_RETRIES:
                    time.sleep(SEARCH_RETRY_BACKOFF_S * attempt)
        if last_err is not None:
            logger.warning(
                f"DuckDuckGo web search failed for query={query!r} after {SEARCH_RETRIES} attempts: {last_err}"
            )
        return results

    def _web_once(self, query: str) -> List[WebResult]:
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS
            except ImportError as e:
                raise RuntimeError(
                    "Install with: pip install duckduckgo-search"
                ) from e
        out: List[WebResult] = []
        with _scoped_proxy(_resolve_proxy()):
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=self.web_limit):
                    out.append(
                        WebResult(
                            title=r.get("title", ""),
                            url=r.get("href") or r.get("url") or "",
                            snippet=r.get("body") or r.get("snippet") or "",
                        )
                    )
        return out

    def images(self, query: str) -> List[ImageResult]:
        if DISABLE_DDG:
            # Skip DDG retries entirely — go straight to Bing (proven direct
            # reachable in CN). Saves ~12s × SEARCH_RETRIES per query.
            bing = self._bing_images_once(query)
            if bing:
                logger.info(
                    f"Bing (DDG disabled) returned {len(bing)} results for {query!r}"
                )
            else:
                logger.warning(f"Bing returned no results for {query!r} (DDG disabled)")
            return bing
        results: List[ImageResult] = []
        last_err: Exception | None = None
        for attempt in range(1, SEARCH_RETRIES + 1):
            try:
                raw = self._images_once(query)
                if raw:
                    seen = {r.image_url for r in results}
                    for r in raw:
                        if r.image_url not in seen:
                            results.append(r)
                            seen.add(r.image_url)
                if results or raw is not None:
                    return results
            except Exception as e:
                last_err = e
                logger.debug(f"image search attempt {attempt}/{SEARCH_RETRIES} for {query!r} failed: {e}")
                if attempt < SEARCH_RETRIES:
                    time.sleep(SEARCH_RETRY_BACKOFF_S * attempt)
        if last_err is not None:
            logger.warning(
                f"DuckDuckGo image search failed for query={query!r} after {SEARCH_RETRIES} attempts: {last_err}"
            )
        # Bing fallback: in CN, DuckDuckGo is GFW-blocked and the mihomo proxy
        # at :7890 fails TLS handshake for DDG endpoints. Bing is reachable
        # directly from CN networks, so we scrape it as a last-resort backend
        # before declaring image search broken.
        if not results:
            bing_results = self._bing_images_once(query)
            if bing_results:
                logger.info(
                    f"Bing fallback image search returned {len(bing_results)} results for {query!r}"
                )
                results = bing_results
        return results

    def _images_once(self, query: str) -> List[ImageResult]:
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS
            except ImportError as e:
                raise RuntimeError(
                    "Install with: pip install duckduckgo-search"
                ) from e
        out: List[ImageResult] = []
        with _scoped_proxy(_resolve_proxy()):
            with DDGS() as ddgs:
                for r in ddgs.images(query, max_results=self.image_limit):
                    # Prefer Bing thumbnail CDN (`tse*-mm.cn.bing.net`,
                    # `tse*-mm.bing.net`) over the original `image` URL.
                    # Originals frequently live on hosts that are unreachable
                    # from CN networks (image.uniqlo.com, m.media-amazon.com,
                    # upload.wikimedia.org) — the Bing thumbnail is hosted on
                    # the same CDN as the search page itself, which we just
                    # proved reachable.
                    image_url = r.get("thumbnail") or r.get("image") or ""
                    out.append(
                        ImageResult(
                            title=r.get("title", ""),
                            url=r.get("source") or r.get("url") or "",
                            image_url=image_url,
                        )
                    )
        return out

    def _bing_images_once(self, query: str) -> List[ImageResult]:
        """Scrape Bing image search as a fallback when DDG is blocked.
        Bing is reachable directly from CN networks; DDG is not.
        Returns thumbnails hosted on ts*.mm.bing.net (always reachable).
        """
        import re
        import urllib.parse

        try:
            import httpx
        except ImportError as e:
            raise RuntimeError("httpx required for Bing fallback") from e

        # CN Bing redirects to cn.bing.com; we hit that directly to skip the
        # 302 detour. en-US forces English results regardless of region.
        url = (
            "https://cn.bing.com/images/search?"
            + urllib.parse.urlencode({
                "q": query,
                "form": "HDRSC2",
                "setlang": "en-US",
                "cc": "US",
            })
        )
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        # Bing is reachable directly; force no proxy even when HTTPS_PROXY is
        # set, because the system mihomo proxy fails TLS for Bing too.
        out: List[ImageResult] = []
        try:
            with httpx.Client(timeout=15, follow_redirects=True, trust_env=False, headers=headers) as client:
                r = client.get(url)
                if r.status_code != 200:
                    logger.warning(f"Bing image search returned {r.status_code}")
                    return out
                html = r.text
        except Exception as e:
            logger.warning(f"Bing image search request failed: {e}")
            return out

        # Each result is serialized as `m="{...&quot;murl&quot;:&quot;<URL>&quot;...}"`
        # inside the .iusc anchor. The `murl` field is the original image; we
        # prefer the Bing thumbnail `turl` since original hosts are often
        # unreachable from CN.
        # Regex is HTML-safe enough here because the attribute value is
        # entity-encoded; quotes are &quot; not real ".
        murl_re = re.compile(r"murl&quot;:&quot;([^&]+)&")
        turl_re = re.compile(r"turl&quot;:&quot;([^&]+)&")

        murls = murl_re.findall(html)
        turls = turl_re.findall(html)
        if not murls:
            return out

        # Pair thumbnails with originals by index (they appear in the same
        # order in the serialized `m` attribute).
        for i, murl in enumerate(murls[: self.image_limit]):
            thumb = turls[i] if i < len(turls) else ""
            image_url = thumb or murl
            out.append(
                ImageResult(
                    title="",
                    url="",
                    image_url=image_url,
                )
            )
        return out
