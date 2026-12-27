"""Lightweight lexical reranker with Ukrainian/English stopwords and suffix stemming."""
import logging
import re
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Common stopwords that carry little topical signal (especially question words)
STOPWORDS = {
    # Ukrainian
    "як", "що", "де", "хто", "коли", "чому", "чи", "та", "і", "й", "в", "у",
    "на", "до", "з", "із", "зі", "за", "по", "про", "від", "для", "при", "без",
    "над", "під", "між", "це", "цей", "ця", "ці", "той", "такий", "який", "яка",
    "які", "можна", "треба", "бути", "або", "але", "ще", "вже", "дуже", "тільки",
    "через", "після", "перед",
    # Russian
    "как", "что", "где", "кто", "почему", "или", "это",
    # English
    "how", "what", "why", "where", "when", "who", "which", "the", "and", "for",
    "with", "from", "that", "this", "are", "was", "were", "can", "does", "into",
    "about", "your", "make", "get", "to", "of", "in", "on", "at", "is", "be",
    "an", "as", "by", "or", "it", "do", "my", "if", "so", "up", "no", "we",
    "he", "me", "vs",
}

# Ordered longest-first so compound inflectional suffixes match before short endings
CYRILLIC_SUFFIXES = (
    "ування", "ювання", "увати", "ювати", "ання", "ення", "тися",
    "ати", "яти", "ити", "іти", "ями", "ами", "ові", "еві",
    "ими", "іми", "ого", "его", "ою", "ею",
    "ів", "їв", "ей", "ої", "ій", "их", "іх", "ий",
    "а", "я", "у", "ю", "о", "е", "є", "и", "і", "ї", "ь",
)

LATIN_SUFFIXES = ("ing", "ed", "es", "s")


def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens including Ukrainian letters."""
    if not text:
        return []
    return re.findall(r"[0-9a-zа-яёіїєґ]+", text.lower())


def stem_token(token: str) -> str:
    """Lightweight suffix stemmer for Cyrillic (Ukrainian/Russian) and Latin tokens."""
    if len(token) < 5:
        return token

    if re.search(r"[а-яёіїєґ]", token):
        for suffix in CYRILLIC_SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                return token[: -len(suffix)]
        return token

    for suffix in LATIN_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def extract_meaningful_stems(query: str) -> List[str]:
    """Return deduplicated stemmed topical keywords for a query (stopwords removed)."""
    raw_tokens = tokenize(query)
    filtered = [t for t in raw_tokens if len(t) > 1 and t not in STOPWORDS]

    if not filtered:
        filtered = [t for t in raw_tokens if len(t) > 1]
    if not filtered:
        filtered = query.lower().split()

    stems: List[str] = []
    seen = set()
    for token in filtered:
        stem = stem_token(token)
        if stem and stem not in seen:
            seen.add(stem)
            stems.append(stem)
    return stems


def count_stem_matches(words: List[str], stem: str) -> int:
    """Count word-boundary matches (exact for short stems, prefix for longer stems)."""
    if not words or not stem:
        return 0
    if len(stem) <= 3:
        return sum(1 for w in words if w == stem)
    return sum(1 for w in words if w.startswith(stem))


def lexical_rerank(
    query: str,
    results: List[Dict[str, str]],
    top_k: int = 3
) -> List[Dict[str, str]]:
    """
    Lightweight, fast lexical reranker using stopwords, suffix stemming, word-boundary
    matching, TF caps, unique-term coverage bonus, and Ukrainian source preference.
    Consumes ~0 MB RAM, avoiding OOM errors on 512 MB environments.
    """
    if not results:
        return []

    stems = extract_meaningful_stems(query)
    clean_tokens = [t for t in tokenize(query) if len(t) > 1]
    clean_query = " ".join(clean_tokens)
    is_cyrillic_query = bool(re.search(r"[а-яёіїєґ]", query.lower()))

    scored = []
    for idx, item in enumerate(results):
        title = item.get("title", "").lower()
        snippet = item.get("snippet", "").lower()
        url = item.get("url", "").lower()

        score = 0.0

        # Exact query phrase bonuses
        if clean_query and clean_query in title:
            score += 15.0
        elif clean_query and clean_query in snippet:
            score += 8.0

        title_words = tokenize(title)
        snippet_words = tokenize(snippet)

        matched_stems = 0
        for stem in stems:
            t_hits = count_stem_matches(title_words, stem)
            s_hits = count_stem_matches(snippet_words, stem)
            if t_hits or s_hits:
                matched_stems += 1
            score += 3.0 * min(t_hits, 3)
            score += 1.0 * min(s_hits, 4)

        # Reward documents covering more distinct query concepts
        score += 4.0 * matched_stems

        # Gentle language preference for Cyrillic queries: favor Ukrainian, demote Russian domains
        if is_cyrillic_query:
            combined_text = f"{title} {snippet}"
            has_uk_chars = bool(re.search(r"[іїєґ]", combined_text))
            is_ua_domain = bool(re.search(r"https?://([^/]*\.)?ua(/|$)", url)) or "uk.wikipedia.org" in url
            is_ru_domain = bool(re.search(r"https?://([^/]*\.)?ru(/|$)", url)) or "ru.wikipedia.org" in url

            if has_uk_chars or is_ua_domain:
                score += 2.5
            if is_ru_domain:
                score -= 2.0

        # Use -idx as tie-breaker to preserve original search engine ranking order
        scored.append((score, -idx, item))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item for _, _, item in scored[:top_k]]


def rerank_results(
    query: str,
    results: List[Dict[str, str]],
    model_name: Optional[str] = None,
    top_k: int = 3
) -> List[Dict[str, str]]:
    """
    Rerank search results to save LLM tokens and select the top relevant pages.
    Uses lightweight lexical reranker to guarantee low memory footprint (~0 MB RAM).
    """
    if not results:
        return []

    reranked = lexical_rerank(query, results, top_k=top_k)
    logger.info(
        "Reranked %d results to top %d using lightweight lexical reranker.",
        len(results), len(reranked)
    )
    return reranked
