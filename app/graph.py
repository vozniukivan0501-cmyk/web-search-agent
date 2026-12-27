import asyncio
import json
import logging
import re
from typing import TypedDict, Annotated, Literal, Any, List

import httpx
from langgraph.graph import StateGraph, START, END
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import BaseModel, Field, ValidationError

from app.search_tools import search_duckduckgo, fetch_page_content
from app.cross_encoder import rerank_results
from app.config import settings

logger = logging.getLogger(__name__)


class PlanResponse(BaseModel):
    sub_queries: List[str] = Field(default_factory=list)
    reasoning: str = "Direct search"


class EvaluateResponse(BaseModel):
    is_complete: bool = True
    missing: str = ""


def merge_lists(a: list, b: list) -> list:
    return a + b


def replace_value(a: Any, b: Any) -> Any:
    return b


class AgentState(TypedDict):
    original_query: Annotated[str, replace_value]
    sub_queries: Annotated[list[str], replace_value]
    search_results: Annotated[list[dict], merge_lists]
    reranked_results: Annotated[list[dict], replace_value]
    page_contents: Annotated[list[dict], merge_lists]
    answer: Annotated[str, replace_value]
    reasoning_steps: Annotated[list[str], merge_lists]
    step_count: Annotated[int, replace_value]
    is_complete: Annotated[bool, replace_value]
    api_key: Annotated[str, replace_value]
    status: Annotated[str, replace_value]


def get_llm(api_key: str) -> GoogleGenAI:
    model_name = settings.model_name.removeprefix("models/")
    return GoogleGenAI(
        api_key=api_key,
        model=model_name,
    )


async def llm_generate(api_key: str, system_prompt: str, user_prompt: str, max_retries: int = 4) -> str:
    # GoogleGenAI.__init__ performs a synchronous model metadata lookup, so run it off the event loop
    llm = await asyncio.to_thread(get_llm, api_key)
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
        ChatMessage(role=MessageRole.USER, content=user_prompt),
    ]
    for attempt in range(max_retries):
        try:
            response = await llm.achat(messages)
            return response.message.content
        except Exception as e:
            err = str(e).lower()
            # Free tier hits 5 req/min quickly, so back off slightly
            if any(k in err for k in ("429", "quota", "resourceexhausted", "rate")) and attempt < max_retries - 1:
                delay = (attempt + 1) * 3
                logger.warning("Hit Gemini rate limit, sleeping %ss before retry (%d/%d)...", delay, attempt + 1, max_retries)
                await asyncio.sleep(delay)
            else:
                raise


def detect_query_language(query: str) -> str:
    """
    Lightweight, zero-memory language detector based on unicode character scripts.
    Strictly preserves memory quotas (no ML models or external NLP libraries loaded into RAM).
    Returns target language string, defaulting to English when ambiguous or undetected.
    """
    if not query or not query.strip():
        return "English"

    # Count unicode script characters
    cyrillic = len(re.findall(r"[\u0400-\u04FF]", query))
    latin = len(re.findall(r"[a-zA-Z]", query))
    cjk = len(re.findall(r"[\u4E00-\u9FFF]", query))
    japanese = len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF]", query))
    korean = len(re.findall(r"[\uAC00-\uD7AF]", query))
    arabic = len(re.findall(r"[\u0600-\u06FF]", query))

    if cyrillic > 0 and cyrillic >= latin:
        # Strictly map all Cyrillic queries (including Ukrainian and Russian) to Ukrainian.
        # The assistant must never respond in Russian.
        return "Ukrainian"
    if cjk > 0 and cjk >= latin:
        return "Chinese"
    if japanese > 0:
        return "Japanese"
    if korean > 0:
        return "Korean"
    if arabic > 0:
        return "Arabic"
    if latin > 0:
        return "the same language as the user query (strictly English if the query is in English, and fallback to English if ambiguous)"

    # Fallback to English if symbols, numbers, or ambiguous
    return "English"


async def plan_node(state: AgentState) -> dict:
    step = state.get("step_count", 0) + 1
    logger.info("Planning search step %d for query: %s", step, state["original_query"])
    
    prev_steps = state.get("reasoning_steps", [])
    context = ""
    if prev_steps:
        context = "\n\nPrevious steps:\n" + "\n".join(f"- {s}" for s in prev_steps)
        if state.get("answer"):
            context += f"\n\nIncomplete answer so far:\n{state['answer']}"
    
    target_lang = detect_query_language(state["original_query"])
    system_prompt = (
        "You are a search planning agent. Break down the user question into 1-3 targeted web search queries.\n"
        f"Generate search queries in the appropriate language matching the user question (target: {target_lang}).\n"
        "NEVER generate search queries or reasoning in Russian; if the user question is in Ukrainian or Russian (any Cyrillic), use Ukrainian.\n"
        "Return ONLY valid JSON without markdown wrapping.\n"
        'Format: {"sub_queries": ["query1", "query2"], "reasoning": "brief explanation"}'
    )
    user_prompt = f"User question: {state['original_query']}{context}"
    
    result = await llm_generate(state["api_key"], system_prompt, user_prompt)
    
    try:
        clean = result.strip()
        if clean.startswith("```"):
            clean = clean.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        if clean.startswith("json"):
            clean = clean[4:].strip()
            
        parsed = PlanResponse.model_validate_json(clean)
        sub_queries = parsed.sub_queries or [state["original_query"]]
        reasoning = parsed.reasoning
    except (ValidationError, ValueError) as err:
        logger.warning("Failed to validate plan output (%s), using fallback", err)
        sub_queries = [state["original_query"]]
        reasoning = "Fallback to original query"
    
    return {
        "sub_queries": sub_queries[:3],
        "reasoning_steps": [f"[Step {step} - Plan] {reasoning}"],
        "step_count": step,
        "status": f"Planning search strategy (step {step})..."
    }


async def search_node(state: AgentState) -> dict:
    # Always search original query first alongside LLM-planned sub-queries
    raw_queries = [state["original_query"]] + list(state.get("sub_queries", []))
    queries = []
    for q in raw_queries:
        cleaned = (q or "").strip()
        if cleaned and cleaned not in queries:
            queries.append(cleaned)

    # Deduplicate against already collected results from prior iterations
    existing_urls = {
        item.get("url") for item in state.get("search_results", []) if item.get("url")
    }
    seen = set(existing_urls)
    deduped = []

    logger.info("Running sequential web search for %d queries", len(queries))
    for i, q in enumerate(queries):
        if i > 0:
            await asyncio.sleep(0.6)
        items = await search_duckduckgo(q, max_results=settings.max_search_results)
        for item in items:
            url = item.get("url")
            if url and url not in seen:
                seen.add(url)
                deduped.append(item)
        has_non_wiki = any("wikipedia.org" not in (it.get("url") or "") for it in deduped)
        if len(deduped) >= settings.max_search_results and has_non_wiki:
            logger.info("Collected %d unique results; stopping remaining sub-queries", len(deduped))
            break

    status_msg = f"Found {len(deduped)} search results, reranking..." if deduped else "No search results found."
    return {
        "search_results": deduped,
        "status": status_msg
    }


async def rerank_node(state: AgentState) -> dict:
    items = state.get("search_results", [])
    if not items:
        logger.warning("No search results to rerank")
        return {
            "reranked_results": [],
            "reasoning_steps": ["[Rerank] No search results to rerank"],
            "status": "No search results found to fetch."
        }
    
    logger.info("Reranking %d results", len(items))
    ranked = rerank_results(
        query=state["original_query"],
        results=items,
        top_k=settings.top_k_reranked
    )
    
    # Ensure we keep up to top_k valid tabs
    if not ranked and items:
        ranked = items[:settings.top_k_reranked]
    elif len(ranked) < settings.top_k_reranked and len(items) > len(ranked):
        for it in items:
            if it not in ranked:
                ranked.append(it)
            if len(ranked) >= settings.top_k_reranked:
                break
    
    reasoning_steps = [f"[Rerank] Selected top {len(ranked)} most relevant sources."]
    return {
        "reranked_results": ranked,
        "reasoning_steps": reasoning_steps,
        "status": f"Fetching content from top {len(ranked)} pages..."
    }


async def fetch_node(state: AgentState) -> dict:
    targets = state.get("reranked_results", [])
    if not targets:
        items = state.get("search_results", [])
        if items:
            targets = items[:settings.top_k_reranked]
            
    # Cap to top_k sources
    targets = targets[:settings.top_k_reranked]

    if not targets:
        logger.info("No URLs to fetch")
        return {
            "page_contents": [],
            "status": "Synthesizing answer..."
        }
    
    logger.info("Fetching raw content for %d URLs", len(targets))
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        tasks = [fetch_page_content(item["url"], client=client) for item in targets]
        pages = await asyncio.gather(*tasks)
    
    page_contents = []
    for item, content in zip(targets, pages):
        text = content
        # Fall back to snippet if page cannot be loaded
        if not text or text.startswith("[Error fetching page"):
            snippet = item.get("snippet", "")
            text = f"{snippet}\n{text}" if snippet else (item.get("title", "") or "No content available")
        page_contents.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": text
        })
    
    return {
        "page_contents": page_contents,
        "status": "Synthesizing answer from gathered information..."
    }


async def synthesize_node(state: AgentState) -> dict:
    logger.info("Synthesizing answer from sources")
    pages = state.get("page_contents", [])
    
    # If pages is somehow empty, attempt immediate search
    if not pages:
        logger.warning("Empty page_contents in synthesize_node; executing emergency search")
        emergency_items = await search_duckduckgo(state["original_query"], max_results=3)
        for item in emergency_items[:3]:
            pages.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("snippet", "")
            })

    target_language = detect_query_language(state["original_query"])

    # Select the top_k most recently fetched unique pages so step-2 refinements are not ignored
    recent_pages = []
    seen_page_urls = set()
    for page in reversed(pages):
        p_url = page.get("url", "")
        if p_url and p_url in seen_page_urls:
            continue
        if p_url:
            seen_page_urls.add(p_url)
        recent_pages.append(page)
        if len(recent_pages) >= settings.top_k_reranked:
            break
    recent_pages.reverse()

    sources = []
    for idx, page in enumerate(recent_pages, start=1):
        sources.append(
            f"=== Source {idx}: {page['title']} ===\n"
            f"URL: {page['url']}\n"
            f"Content:\n{page['content']}\n"
        )

    system_prompt = (
        "You are an intelligent web research assistant that synthesizes accurate, factual answers "
        "STRICTLY based on the provided internet sources.\n"
        "MANDATORY LANGUAGE DIRECTIVE:\n"
        "1. NEVER respond in Russian under any circumstances.\n"
        "   - If the user's query is in Ukrainian, Russian, or any Cyrillic script, you MUST write your ENTIRE response in Ukrainian.\n"
        "   - Even if some or all retrieved web sources are in Russian, translate and synthesize the answer strictly in Ukrainian.\n"
        "   - If the user's query is in English, respond entirely in English.\n"
        "   - If the user's query is in any other non-Russian language, respond in that language.\n"
        "2. FALLBACK TO ENGLISH:\n"
        "   - If the language of the user query cannot be identified with certainty, or is ambiguous or mixed, "
        "you MUST ALWAYS respond in English (or Ukrainian if it contains Cyrillic).\n"
        "3. GROUNDING & CITATION RULES:\n"
        "   - Rely strictly on facts and details from the provided sources.\n"
        "   - Always include Markdown links [Source Title](URL) for the sources cited.\n"
        "   - Include a 'Sources' (or 'Джерела' in Ukrainian) section at the end with direct links.\n"
        "   - Never state that web search is unavailable."
    )
    user_prompt = (
        f"User Query: {state['original_query']}\n\n"
        f"Target Response Language: {target_language}\n\n"
        f"Verified Internet Sources (top {len(sources)}):\n\n{''.join(sources)}\n\n"
        "Response Requirements:\n"
        f"1. CRITICAL: The entire answer MUST be in {target_language}. NEVER respond in Russian; if Cyrillic/Russian/Ukrainian is involved, respond strictly in Ukrainian.\n"
        "2. Synthesize a comprehensive, well-structured answer relying directly on the facts from the sources.\n"
        "3. Provide direct Markdown links [Source Title](URL) in the body and list the cited sources at the end.\n"
        "4. If the sources do not provide all required facts, state objectively what was found in the target language."
    )

    answer = await llm_generate(state["api_key"], system_prompt, user_prompt)
    return {
        "answer": answer,
        "status": "Evaluating answer completeness..."
    }


async def evaluate_node(state: AgentState) -> dict:
    step = state.get("step_count", 1)
    logger.info("Evaluating answer quality (step %d/%d)", step, settings.max_reasoning_steps)
    
    # Stop early if there are no sources to refine from, or once max_reasoning_steps is reached
    if not state.get("page_contents"):
        return {
            "is_complete": True,
            "reasoning_steps": [f"[Evaluate] Step {step} complete (no page contents to refine). Finalizing answer."],
            "status": "Answer complete."
        }

    if step >= settings.max_reasoning_steps:
        return {
            "is_complete": True,
            "reasoning_steps": [f"[Evaluate] Hit max steps ({settings.max_reasoning_steps}), wrapping up"],
            "status": "Answer complete (max steps reached)."
        }
    
    system_prompt = (
        "You evaluate whether the provided answer thoroughly addresses the original question.\n"
        "Return ONLY JSON: {\"is_complete\": true/false, \"missing\": \"what is missing if incomplete\"}"
    )
    user_prompt = f"Question: {state['original_query']}\n\nCurrent answer:\n{state['answer']}"

    result = await llm_generate(state["api_key"], system_prompt, user_prompt)
    
    try:
        clean = result.strip()
        if clean.startswith("```"):
            clean = clean.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        if clean.startswith("json"):
            clean = clean[4:].strip()
            
        parsed = EvaluateResponse.model_validate_json(clean)
        is_complete = parsed.is_complete
        missing = parsed.missing
    except (ValidationError, ValueError):
        # If evaluation output format breaks, assume done to prevent infinite loops
        is_complete = True
        missing = ""
    
    note = f"[Evaluate Step {step}] " + ("Answer is complete." if is_complete else f"Needs refinement: {missing}")
    
    return {
        "is_complete": is_complete,
        "reasoning_steps": [note],
        "status": "Answer complete!" if is_complete else f"Answer incomplete, refining (step {step})..."
    }


def should_continue(state: AgentState) -> Literal["plan", "end"]:
    return "end" if state.get("is_complete", False) else "plan"


def build_agent_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    
    graph.add_node("plan", plan_node)
    graph.add_node("search", search_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("fetch", fetch_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("evaluate", evaluate_node)
    
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "rerank")
    graph.add_edge("rerank", "fetch")
    graph.add_edge("fetch", "synthesize")
    graph.add_edge("synthesize", "evaluate")
    
    graph.add_conditional_edges(
        "evaluate",
        should_continue,
        {
            "plan": "plan",
            "end": END
        }
    )
    
    return graph.compile()
