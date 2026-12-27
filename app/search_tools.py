"""Web search (multi-backend ddgs + httpx fallback + anti-decoy filter) and page extraction."""
import asyncio
import base64
import logging
import re
import urllib.parse
from typing import Dict, List, Optional

import httpx
from bs4 import BeautifulSoup

from app.cross_encoder import (
    STOPWORDS,
    count_stem_matches,
    extract_meaningful_stems,
    tokenize,
)

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "uk-UA,uk;q=0.9,en-US;q=0.8,en;q=0.7",
}

DDGS_BACKENDS = ["duckduckgo", "yahoo", "startpage", "brave", "mojeek"]


def _has_cyrillic(text: str) -> bool:
    return bool(re.search(r"[\u0400-\u04FF]", text or ""))


def _clean_ddg_url(raw_url: str) -> str:
    """Extract destination URL from DuckDuckGo redirect link."""
    if not raw_url:
        return ""
    if "uddg=" in raw_url:
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(raw_url).query)
        return parsed.get("uddg", [raw_url])[0]
    return raw_url


def _filter_relevant_results(query: str, results: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Drop anti-bot decoy results (e.g. Bing returning unrelated encyclopedia entries
    for question words or 'Make.com' for 'how to make pancakes') by requiring at least
    one meaningful stemmed token match.
    """
    if not results:
        return []

    stems = extract_meaningful_stems(query)
    if not stems:
        return results

    kept: List[Dict[str, str]] = []
    for item in results:
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        decoded_url = urllib.parse.unquote(item.get("url", ""))
        haystack_words = tokenize(f"{title} {snippet} {decoded_url}")
        if any(count_stem_matches(haystack_words, stem) > 0 for stem in stems):
            kept.append(item)

    return kept


def _search_ddgs_sync(query: str, backend: str, region: str, max_results: int) -> List[Dict[str, str]]:
    from ddgs import DDGS

    results: List[Dict[str, str]] = []
    with DDGS(timeout=10) as ddgs:
        raw_items = ddgs.text(query, region=region, backend=backend, max_results=max_results)
        for r in raw_items or []:
            url = (r.get("href") or "").strip()
            if url.startswith("http"):
                results.append({
                    "title": (r.get("title") or "").strip(),
                    "url": url,
                    "snippet": (r.get("body") or "").strip(),
                })
    return results


async def _search_ddgs_backend(
    query: str,
    backend: str,
    region: str,
    max_results: int,
) -> List[Dict[str, str]]:
    """Run a single ddgs backend in a worker thread with graceful error handling."""
    try:
        return await asyncio.to_thread(_search_ddgs_sync, query, backend, region, max_results)
    except Exception as e:
        logger.debug("ddgs backend '%s' failed for '%s': %s", backend, query, e)
        return []


async def _search_ddg_html_post(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
    kl: str = "wt-wt",
) -> List[Dict[str, str]]:
    """Try DuckDuckGo HTML endpoint via POST."""
    results = []
    try:
        resp = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query, "b": "", "kl": kl},
            headers={**HEADERS, "Referer": "https://html.duckduckgo.com/"}
        )
        if resp.status_code == 200 and "bots use DuckDuckGo too" not in resp.text:
            soup = BeautifulSoup(resp.text, "html.parser")
            for div in soup.select(".result")[:max_results]:
                title_tag = div.select_one(".result__title a, .result__a")
                snippet_tag = div.select_one(".result__snippet")
                if title_tag:
                    url = _clean_ddg_url(title_tag.get("href", ""))
                    if url.startswith("http"):
                        results.append({
                            "title": title_tag.get_text(strip=True),
                            "url": url,
                            "snippet": snippet_tag.get_text(strip=True) if snippet_tag else ""
                        })
    except Exception as e:
        logger.debug("DDG HTML POST error: %s", e)
    return results


async def _search_ddg_html_get(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
    kl: str = "wt-wt",
) -> List[Dict[str, str]]:
    """Try DuckDuckGo HTML endpoint via GET."""
    results = []
    try:
        resp = await client.get(
            f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}&kl={kl}",
            headers={**HEADERS, "Referer": "https://html.duckduckgo.com/"}
        )
        if resp.status_code == 200 and "bots use DuckDuckGo too" not in resp.text:
            soup = BeautifulSoup(resp.text, "html.parser")
            for div in soup.select(".result")[:max_results]:
                title_tag = div.select_one(".result__title a, .result__a")
                snippet_tag = div.select_one(".result__snippet")
                if title_tag:
                    url = _clean_ddg_url(title_tag.get("href", ""))
                    if url.startswith("http"):
                        results.append({
                            "title": title_tag.get_text(strip=True),
                            "url": url,
                            "snippet": snippet_tag.get_text(strip=True) if snippet_tag else ""
                        })
    except Exception as e:
        logger.debug("DDG HTML GET error: %s", e)
    return results


async def _search_ddg_lite(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
    kl: str = "wt-wt",
) -> List[Dict[str, str]]:
    """Try DuckDuckGo Lite endpoint via POST and GET."""
    results = []
    # 1. Try POST
    try:
        resp = await client.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": query, "kl": kl},
            headers={**HEADERS, "Referer": "https://lite.duckduckgo.com/"}
        )
        if resp.status_code == 200 and "bots use DuckDuckGo too" not in resp.text:
            soup = BeautifulSoup(resp.text, "html.parser")
            for link_tag in soup.select(".result-link")[:max_results]:
                url = _clean_ddg_url(link_tag.get("href", ""))
                tr = link_tag.find_parent("tr")
                snippet = ""
                if tr:
                    next_tr = tr.find_next_sibling("tr")
                    if next_tr:
                        snippet = next_tr.get_text(strip=True)
                if url.startswith("http"):
                    results.append({
                        "title": link_tag.get_text(strip=True),
                        "url": url,
                        "snippet": snippet
                    })
            if results:
                return results
    except Exception as e:
        logger.debug("DDG Lite POST error: %s", e)

    # 2. Try GET
    try:
        resp = await client.get(
            f"https://lite.duckduckgo.com/lite/?q={urllib.parse.quote(query)}&kl={kl}",
            headers={**HEADERS, "Referer": "https://lite.duckduckgo.com/"}
        )
        if resp.status_code == 200 and "bots use DuckDuckGo too" not in resp.text:
            soup = BeautifulSoup(resp.text, "html.parser")
            for link_tag in soup.select(".result-link")[:max_results]:
                url = _clean_ddg_url(link_tag.get("href", ""))
                tr = link_tag.find_parent("tr")
                snippet = ""
                if tr:
                    next_tr = tr.find_next_sibling("tr")
                    if next_tr:
                        snippet = next_tr.get_text(strip=True)
                if url.startswith("http"):
                    results.append({
                        "title": link_tag.get_text(strip=True),
                        "url": url,
                        "snippet": snippet
                    })
    except Exception as e:
        logger.debug("DDG Lite GET error: %s", e)
    return results


async def _search_bing(client: httpx.AsyncClient, query: str, max_results: int) -> List[Dict[str, str]]:
    """Fallback search using Bing."""
    results = []
    try:
        resp = await client.get(
            f"https://www.bing.com/search?q={urllib.parse.quote(query)}",
            headers={**HEADERS, "Referer": "https://www.bing.com/"}
        )
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for li in soup.select("li.b_algo")[:max_results]:
                a = li.select_one("h2 a")
                if not a or not a.get("href"):
                    continue
                href = a["href"]
                # Decode Bing redirect if applicable
                if "/ck/a?!" in href and "u=" in href:
                    parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                    u = parsed.get("u", [""])[0]
                    if u.startswith("a1"):
                        try:
                            padding = "=" * (-len(u[2:]) % 4)
                            decoded = base64.b64decode(u[2:] + padding).decode("utf-8", errors="ignore")
                            if decoded.startswith("http"):
                                href = decoded
                        except Exception:
                            pass
                snippet_elem = li.select_one(".b_caption p, p")
                snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""
                title = a.get_text(strip=True)
                if href.startswith("http") and "bing.com" not in href:
                    results.append({
                        "title": title,
                        "url": href,
                        "snippet": snippet
                    })
    except Exception as e:
        logger.debug("Bing search error: %s", e)
    return results


async def _wiki_query_domain(
    client: httpx.AsyncClient,
    domain: str,
    query: str,
    max_results: int,
) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    wiki_headers = {"User-Agent": "FastSearchAgent/1.0 (web-assistant@mail.com)"}
    url = f"https://{domain}/w/rest.php/v1/search/page?q={urllib.parse.quote(query)}&limit={max_results}"
    resp = await client.get(url, headers=wiki_headers)
    if resp.status_code != 200:
        return results
    data = resp.json()
    for page in data.get("pages", []):
        title = page.get("title", "")
        key = page.get("key", "")
        description = page.get("description", "") or page.get("excerpt", "")
        description = re.sub(r"<[^>]+>", "", description)
        page_url = f"https://{domain}/wiki/{urllib.parse.quote(key)}"
        results.append({
            "title": f"{title} - Wikipedia",
            "url": page_url,
            "snippet": description
        })
        if len(results) >= max_results:
            break
    return results


async def _search_wikipedia(client: httpx.AsyncClient, query: str, max_results: int) -> List[Dict[str, str]]:
    """Fallback search using Wikipedia REST API with stopword-stripped retry."""
    has_cyrillic = _has_cyrillic(query)
    domains = ["uk.wikipedia.org", "en.wikipedia.org"] if has_cyrillic else ["en.wikipedia.org"]

    meaningful_tokens = [t for t in tokenize(query) if len(t) > 1 and t not in STOPWORDS]
    candidate_queries = [query]
    if meaningful_tokens:
        joined = " ".join(meaningful_tokens)
        if joined.lower() != query.lower():
            candidate_queries.append(joined)
        longest = max(meaningful_tokens, key=len)
        if longest not in candidate_queries:
            candidate_queries.append(longest)

    for domain in domains:
        for cq in candidate_queries:
            try:
                results = await _wiki_query_domain(client, domain, cq, max_results)
                if results:
                    return results
            except Exception as e:
                logger.debug("Wikipedia search error (%s, %s): %s", domain, cq, e)
    return []


async def search_duckduckgo(query: str, max_results: int = 10) -> List[Dict[str, str]]:
    """
    Search the web with TLS-impersonated ddgs backends, anti-decoy relevance filtering,
    and httpx/Wikipedia fallbacks:
    1. ddgs backends sequentially: duckduckgo -> brave -> yahoo -> mojeek -> bing
    2. httpx DuckDuckGo HTML POST -> GET -> Lite (with kl region)
    3. httpx Bing (filtered against decoy results)
    4. Wikipedia REST API (uk -> en for Cyrillic, with stopword-stripped retry)
    """
    if not query or not query.strip():
        return []

    region = "ua-uk" if _has_cyrillic(query) else "wt-wt"

    # 1. Primary: ddgs multi-backend search with anti-decoy filtering
    for backend in DDGS_BACKENDS:
        raw = await _search_ddgs_backend(query, backend, region, max_results)
        if not raw:
            continue
        filtered = _filter_relevant_results(query, raw)
        if filtered:
            logger.info(
                "Search via ddgs '%s' returned %d/%d relevant results for '%s'",
                backend, len(filtered), len(raw), query
            )
            return filtered
        logger.info(
            "ddgs '%s' returned %d results for '%s', but all were rejected as irrelevant/decoy",
            backend, len(raw), query
        )

    # 2. Fallback: direct httpx DuckDuckGo / Bing / Wikipedia
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        for label, coro in [
            ("DDG HTML POST", _search_ddg_html_post(client, query, max_results, kl=region)),
            ("DDG HTML GET", _search_ddg_html_get(client, query, max_results, kl=region)),
            ("DDG Lite", _search_ddg_lite(client, query, max_results, kl=region)),
            ("Bing httpx", _search_bing(client, query, max_results)),
        ]:
            raw = await coro
            if not raw:
                continue
            filtered = _filter_relevant_results(query, raw)
            if filtered:
                logger.info(
                    "Fallback %s returned %d/%d relevant results for '%s'",
                    label, len(filtered), len(raw), query
                )
                return filtered
            logger.info(
                "Fallback %s returned %d decoy/irrelevant results for '%s'; continuing",
                label, len(raw), query
            )

        logger.info("All web search engines exhausted for '%s'; falling back to Wikipedia REST API", query)
        wiki_results = await _search_wikipedia(client, query, max_results)
        if wiki_results:
            return wiki_results

    return []


def _extract_readable_text(html: str, max_chars: int = 5000) -> str:
    """Strip boilerplate HTML tags and return cleaned main text truncated to max_chars."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    main_content = soup.select_one("main, article, .content, #content, .post-content, #bodyContent")
    if main_content:
        text = main_content.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text[:max_chars]


def _fetch_with_primp_sync(url: str) -> str:
    import primp

    client = primp.Client(impersonate="random", follow_redirects=True, timeout=10)
    resp = client.get(url, headers={"Accept-Language": HEADERS["Accept-Language"]})
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}")
    return resp.text


async def fetch_page_content(
    url: str,
    max_chars: int = 5000,
    client: Optional[httpx.AsyncClient] = None,
) -> str:
    """Fetch and extract main text content from a URL, falling back to primp on WAF/403/429."""
    async def _do_fetch(http_client: httpx.AsyncClient) -> str:
        response = await http_client.get(url, headers=HEADERS)
        if response.status_code in (403, 406, 429):
            raise httpx.HTTPStatusError(
                f"Blocked with HTTP {response.status_code}",
                request=response.request,
                response=response,
            )
        response.raise_for_status()
        return _extract_readable_text(response.text, max_chars=max_chars)

    try:
        if client is not None:
            return await _do_fetch(client)
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as local_client:
            return await _do_fetch(local_client)
    except httpx.HTTPStatusError as status_err:
        code = status_err.response.status_code
        if code in (403, 406, 429):
            try:
                html = await asyncio.to_thread(_fetch_with_primp_sync, url)
                return _extract_readable_text(html, max_chars=max_chars)
            except Exception as primp_err:
                logger.warning("primp fallback failed for %s: %s", url, primp_err)
                return f"[Error fetching page: {primp_err}]"
        logger.warning("Error fetching %s: %s", url, status_err)
        return f"[Error fetching page: {status_err}]"
    except Exception as e:
        logger.warning("Error fetching %s: %s", url, e)
        return f"[Error fetching page: {e}]"
