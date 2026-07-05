"""Context Grounding (paper §3.4).

Four grounding strategies, each consuming a subset of the questions raised by
the Information-level Planner:

  Reason    commonsense / logical / visual          (LLM, with VLM for visual)
  Search    web search + image search               (DuckDuckGo + LLM summary + VLM rerank)
  Memory    conversation history + user profile      (JSON store)
  Feedback  VLM checklist evaluation of generated    (VLM only — skipped when no VLM)
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from agent.memory_store import MemoryStore
from agent.qwen_client import QwenClient
from agent.state import (
    AgentState,
    ContextQuestion,
    FeedbackContext,
    FeedbackItem,
    MemoryContext,
    ReasonContext,
    Route,
    SearchContext,
)
from agent.web_search import WebSearchBackend
from config import settings

logger = logging.getLogger(__name__)


class VLMNotConfigured(RuntimeError):
    """Raised when a VLM-mandatory step is invoked but no VLM endpoint is configured."""


# How many of the top reranked image results to actually download and pass
# to the multi-image renderer. ComfyUI's TextEncodeQwenImageEditPlus accepts
# up to 2 extras (image2, image3; image1 is the source). Keep this ≤ 2 —
# the renderer's role-aware router in core.run() reads `images_by_role`
# directly; this list is a flat cap for backward-compat callers.
MAX_DOWNLOADED_REFS = int(os.getenv("MAX_DOWNLOADED_REFS", "4"))
# How many images to keep PER image_search question (after per-question rerank).
# 1 gives clean role routing: one subject + one attribute. Set higher only
# when you want fallback candidates inside a single role.
MAX_DOWNLOADED_REFS_PER_QUESTION = int(os.getenv("MAX_DOWNLOADED_REFS_PER_QUESTION", "1"))
REF_DOWNLOAD_TIMEOUT_S = float(os.getenv("REF_DOWNLOAD_TIMEOUT_S", "15"))


def _download_image(url: str, dest: Path, proxy: Optional[str] = None) -> bool:
    """Download a single image to `dest`. Returns True on success.

    Skips HTML-error-page responses (some hosts serve text/html to scrapers
    when the image is gone).

    Connection policy: by default we use a DIRECT connection (no proxy). The
    system mihomo proxy at :7890 breaks TLS handshake for Python's httpx
    (works for ddgs' primp Rust backend but not for OpenSSL). Direct works
    for Bing thumbnail CDN and most hosts that aren't GFW-blocked. Pass
    `proxy=...` only when an explicit forward proxy is required.
    """
    headers = {
        # A believable browser UA; some CDNs reject Python-urllib signatures.
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "image/*,*/*;q=0.8",
    }
    # trust_env=False prevents httpx from silently picking up HTTPS_PROXY/
    # HTTP_PROXY from the environment when we asked for a direct connection.
    # Without this, `proxy=None` is overridden by env vars on Python 3.11+.
    client_kwargs: dict = {
        "timeout": REF_DOWNLOAD_TIMEOUT_S,
        "follow_redirects": True,
        "trust_env": proxy is not None,
    }
    if proxy is not None:
        client_kwargs["proxy"] = proxy
    try:
        with httpx.Client(**client_kwargs) as client:
            r = client.get(url, headers=headers)
            if r.status_code != 200:
                return False
            ctype = r.headers.get("content-type", "").lower()
            if ctype and not ctype.startswith("image/"):
                logger.debug(f"ref {url} returned non-image content-type {ctype}; skipping")
                return False
            dest.write_bytes(r.content)
            return True
    except Exception as e:
        logger.debug(f"ref download failed for {url}: {e}")
        return False


# =====================================================================
# Reason Grounding
# =====================================================================

REASON_SYSTEM = """\
You answer ONE question as the reasoning backbone of an image generation agent.

Classify the question yourself as one of:
  - commonsense   (well-known facts, everyday physics, social conventions)
  - logical       (math, sequences, counting, layout reasoning)
  - visual        (requires looking at a reference image to answer)

Then answer in 1-3 sentences. Be concrete and image-actionable. If the question
is best answered by external retrieval (current events, stock prices, IP likenesses),
output {"answer": "", "kind": "search_needed"} instead.

Return JSON: {"kind": str, "answer": str}
"""

REASON_VISUAL_SYSTEM = """\
You answer ONE visual reasoning question using the reference image(s).
Be concrete and image-actionable. Return JSON: {"answer": str}.
"""


class ReasonGrounding:
    def __init__(self, llm: QwenClient, vlm: QwenClient):
        self.llm = llm
        self.vlm = vlm

    def ground(self, state: AgentState) -> ReasonContext:
        reason_questions = [q for q in state.questions if q.route == Route.REASON]
        ctx = ReasonContext()
        for q in reason_questions:
            try:
                data = self.llm.chat_json(
                    system=REASON_SYSTEM,
                    user=q.question,
                    temperature=0.1,
                    max_tokens=400,
                )
                kind = (data.get("kind") or "commonsense").lower()
                answer = (data.get("answer") or "").strip()
                if not answer:
                    continue
                if kind == "visual" and state.user_context.reference_images:
                    if self.vlm.enabled:
                        vlm_answer = self.vlm.chat_sync(
                            system=REASON_VISUAL_SYSTEM,
                            prompt=q.question + "\n\nAnswer as JSON: {\"answer\": str}.",
                            images=state.user_context.reference_images,
                        )
                        if vlm_answer:
                            answer = vlm_answer
                            ctx.visual.append(f"{q.question} -> {answer}")
                            continue
                    else:
                        logger.warning(
                            f"Visual reasoning needed for {q.question!r} but VLM disabled; "
                            "falling back to LLM-only answer"
                        )
                if kind == "logical":
                    ctx.logical.append(f"{q.question} -> {answer}")
                else:
                    ctx.commonsense.append(f"{q.question} -> {answer}")
            except Exception as e:
                logger.warning(f"reason grounding failed on {q.question!r}: {e}")

        state.reason = ctx
        state.trajectory.add(
            action="grounding.reason",
            description=f"answered {len(reason_questions)} reasoning questions",
            outputs={
                "commonsense": ctx.commonsense,
                "logical": ctx.logical,
                "visual": ctx.visual,
            },
        )
        return ctx


# =====================================================================
# Search Grounding
# =====================================================================

WEB_SUMMARY_SYSTEM = """\
You summarize raw search snippets into a single concise answer for an image
generation agent. Preserve all numbers, dates, names, and quoted text verbatim.
"""

KEYWORD_SYSTEM = """\
Extract 1-3 web-search keyword queries from the user question. Return JSON:
{"queries": [str, ...]}.

ALWAYS produce English queries, regardless of the input language. Translate
non-English concepts to their canonical English search terms. For branded /
IP / collab products, include the brand + IP name verbatim (e.g. "Uniqlo UT
Gojo Satoru Shueisha 100th anniversary"). Prefer specific queries over vague
ones.
"""

IMAGE_RERANK_SYSTEM = """\
You see N candidate images at once, shown in index order 0..N-1. Your job is
to RANK them by usefulness as a visual reference for the target query.

CRITICAL: Score by whether the image ACTUALLY SHOWS what the target query asks
about — not by aesthetic quality or "design feel". A polished official artwork
of an unrelated character is NOT a useful reference for a t-shirt query, even
if it looks pretty. Be strict about visual content match.

Step 1 — Identify what the query is asking for. Examples:
  - "design of the Uniqlo Gojo Satoru t-shirt"       → must SHOW a t-shirt with Gojo on it
  - "appearance of Link in Tears of the Kingdom"     → must SHOW Link (TOTK version)
  - "Van Gogh's Starry Night"                        → must SHOW the actual painting
If the query mentions a NAMED ENTITY (character, brand, person, landmark),
the image must visibly contain that entity. Do not give high scores to images
that depict a DIFFERENT entity even if they look stylish.

Step 2 — Score each candidate (each 0-10):
  relevance   10 = image visibly shows the exact named entity / item asked for;
              5 = related but wrong entity (e.g. Link image when asked for Gojo t-shirt);
              0 = totally unrelated.
              STRICT: a polished image of the WRONG character scores ≤ 3.
  cleanliness 10 = clean product shot / clear solo subject on neutral bg;
              lower if cluttered, small, or has unrelated people's faces.
              For garment queries, prefer flat-lay / mannequin / model-in-product-shot.
              For character queries, prefer official art or clean solo render.
  clarity     10 = sharp, high-res, unobstructed; lower for blurry / watermarked.

Final score = min(relevance, cleanliness, clarity). HARD RULE: if relevance ≤ 3,
final score caps at 3 regardless of cleanliness/clarity (a clean image of the
wrong thing is still the wrong thing).

Return JSON:
{
  "ranking": [
    {"index": 0, "score": <int 0-10>, "reason": "<short str — mention if the image shows the named entity or NOT>"},
    {"index": 1, "score": <int 0-10>, "reason": "<short str>"},
    ... one entry per candidate, ordered by score descending ...
  ]
}

Output exactly N entries — one per candidate. Use the original 0-based index.
"""


class SearchGrounding:
    def __init__(
        self,
        llm: QwenClient,
        vlm: QwenClient,
        backend: Optional[WebSearchBackend] = None,
    ):
        self.llm = llm
        self.vlm = vlm
        self.backend = backend or WebSearchBackend()

    def ground(self, state: AgentState) -> SearchContext:
        ctx = SearchContext()
        web_qs = [q for q in state.questions if q.route == Route.WEB_SEARCH]
        img_qs = [q for q in state.questions if q.route == Route.IMAGE_SEARCH]

        # Web search
        for q in web_qs:
            try:
                queries = self._extract_keywords(q.question)
                for query in queries:
                    raw = self.backend.web(query)
                    if not raw:
                        continue
                    snippets = [r.snippet for r in raw if r.snippet]
                    summary = self.llm.chat(
                        system=WEB_SUMMARY_SYSTEM,
                        user=(
                            f"Question: {q.question}\n\n"
                            f"Snippets:\n" + "\n".join(f"- {s}" for s in snippets)
                        ),
                        temperature=0.1,
                        max_tokens=300,
                    ).strip()
                    if summary:
                        ctx.web_summaries.append(f"[{query}] {summary}")
            except Exception as e:
                logger.warning(f"web search grounding failed on {q.question!r}: {e}")

        # Image search: rerank PER QUESTION so role information survives.
        # Each image_search question produces its own best image; we then
        # expose them via images_by_question / images_by_role for the
        # scenario-aware router in core.run(). Pooling all questions into
        # one global rerank (the old behaviour) loses role info — top-2
        # might both be the subject, leaving no attribute slot filled.
        seen_url: set[str] = set()  # global dedup across questions
        cap_per_question = MAX_DOWNLOADED_REFS_PER_QUESTION * 3 + 3
        for q in img_qs:
            try:
                urls_for_q: List[str] = []
                queries = self._extract_keywords(q.question)
                for query in queries:
                    candidates = self.backend.images(query)
                    if not candidates:
                        continue
                    for c in candidates:
                        u = c.image_url
                        if not u or u in seen_url:
                            continue
                        seen_url.add(u)
                        urls_for_q.append(u)
                if not urls_for_q:
                    continue
                local_by_url = self._download_candidates(urls_for_q[:cap_per_question])
                if not local_by_url:
                    continue
                selected = self._rerank(q.question, local_by_url)
                if not selected:
                    continue
                # Keep the top-N per question (default 1).
                keep = selected[:MAX_DOWNLOADED_REFS_PER_QUESTION]
                for u in keep:
                    if u not in local_by_url:
                        continue
                    local_path = local_by_url[u]
                    ctx.image_refs.append(u)
                    ctx.images_by_question[q.question] = local_path
                    if q.image_role.value != "none":
                        ctx.images_by_role[q.image_role.value] = local_path
                    # Append to the flat list too, in role-priority order
                    # (subject first, attribute next) — caller fills this
                    # in chronological order, then core.run reorders.
                    ctx.image_paths.append(local_path)
            except Exception as e:
                logger.warning(f"image search failed for {q.question!r}: {e}")

        # Reorder the flat list: subjects first, then attributes, then untagged.
        def _sort_key(p: str) -> int:
            for role, path in ctx.images_by_role.items():
                if path == p:
                    return 0 if role == "subject" else (1 if role == "attribute" else 2)
            return 3
        ctx.image_paths.sort(key=_sort_key)

        # Hard cap the total at MAX_DOWNLOADED_REFS for renderer safety.
        ctx.image_paths = ctx.image_paths[:MAX_DOWNLOADED_REFS]

        state.search = ctx
        state.trajectory.add(
            action="grounding.search",
            description=(
                f"{len(web_qs)} web queries, {len(img_qs)} image queries, "
                f"{len(ctx.image_paths)} refs selected "
                f"(roles: {dict(ctx.images_by_role)})"
            ),
            outputs={
                "web_summaries": ctx.web_summaries,
                "image_refs": ctx.image_refs,
                "image_paths": ctx.image_paths,
                "images_by_role": ctx.images_by_role,
                "images_by_question": ctx.images_by_question,
            },
        )
        return ctx

    def _download_candidates(self, urls: List[str]) -> Dict[str, str]:
        """Download candidate images to data/search_refs/.

        Returns a {url: local_path} dict, preserving input order. Skips URLs
        that 404, time out, return HTML, or fail TLS handshake (common for
        hosts that the network can't reach directly).
        """
        if not urls:
            return {}
        out_dir = Path("data/search_refs")
        out_dir.mkdir(parents=True, exist_ok=True)
        local_by_url: Dict[str, str] = {}
        # Direct connection — the system mihomo proxy at :7890 breaks TLS
        # handshake for httpx (works for ddgs' primp but not for Python's
        # ssl module). Direct works for Bing thumbnail CDN and most hosts
        # that aren't GFW-blocked.
        proxy = None
        for url in urls:
            ext = ".jpg"
            for candidate in (".jpg", ".jpeg", ".png", ".webp"):
                if candidate in url.lower():
                    ext = candidate
                    break
            # Hash-based filename: each URL gets a unique stable path. Earlier
            # versions used enumerate(idx) which collided across questions and
            # silently overwrote earlier downloads — the renderer would then
            # see the same file in both subject and attribute slots.
            url_hash = hashlib.blake2b(url.encode("utf-8"), digest_size=8).hexdigest()
            dest = out_dir / f"ref_{url_hash}{ext}"
            if _download_image(url, dest, proxy=proxy):
                local_by_url[url] = str(dest)
                logger.info(f"Downloaded candidate {len(local_by_url)}: {url[:80]} -> {dest}")
        return local_by_url

    def _extract_keywords(self, question: str) -> List[str]:
        try:
            data = self.llm.chat_json(
                system=KEYWORD_SYSTEM,
                user=question,
                temperature=0.0,
                max_tokens=200,
            )
            qs = data.get("queries") or []
            if qs:
                return [str(x) for x in qs][:3]
        except Exception as e:
            logger.warning(f"keyword extraction failed ({e}); using raw question")
        return [question]

    def _rerank(self, question: str, local_by_url: Dict[str, str]) -> List[str]:
        """One multi-image VLM call to rank all candidates comparatively.

        `local_by_url` maps each candidate URL to a downloaded local path.
        Returns up to MAX_DOWNLOADED_REFS URLs in priority order.

        ComfyUI + Qwen3.5 caps practical batch sizes around 5-8 images per
        call (more than that and the OpenAI vision payload gets huge / model
        attention degrades). When we have more candidates than the cap, send
        only the first N (they're already in search-rank order from Bing).
        """
        if not local_by_url:
            return []
        urls = list(local_by_url.keys())

        if not self.vlm.enabled:
            logger.warning(
                f"Image search rerank for {question!r}: VLM disabled, returning top results without judging relevance"
            )
            return urls[:MAX_DOWNLOADED_REFS]

        # Cap candidates per VLM call. Higher = better recall but slower + the
        # model loses attention on each image as N grows.
        RERANK_BATCH = int(os.getenv("RERANK_BATCH", "5"))
        urls_to_score = urls[:RERANK_BATCH]
        local_paths = [local_by_url[u] for u in urls_to_score]

        try:
            data = self.vlm.chat_json_sync(
                system=IMAGE_RERANK_SYSTEM,
                prompt=(
                    f"Target reference: {question}\n\n"
                    f"Rank these {len(urls_to_score)} candidate images. "
                    f"Indices are 0..{len(urls_to_score)-1} in the order shown."
                ),
                images=local_paths,
                temperature=0.0,
                max_tokens=400,
            )
        except Exception as e:
            logger.warning(f"VLM comparative rerank failed ({e}); falling back to top by search rank")
            return urls_to_score[:MAX_DOWNLOADED_REFS]

        # Parse the ranking: a list of {index, score, reason} entries.
        ranking = data.get("ranking") or []
        scored: List[tuple[int, int]] = []  # (score, original_index)
        seen_indices: set[int] = set()
        for entry in ranking:
            try:
                idx = int(entry.get("index", -1))
                score = int(entry.get("score", 0))
            except (TypeError, ValueError):
                continue
            if not (0 <= idx < len(urls_to_score)) or idx in seen_indices:
                continue
            seen_indices.add(idx)
            scored.append((score, idx))
            logger.debug(
                f"rerank candidate[{idx}] {urls_to_score[idx][:80]} -> score {score}"
            )

        # Sort by score desc, take top-N. If the model returned no parseable
        # entries, fall back to top by search rank.
        if not scored:
            logger.warning("rerank: no parseable entries; falling back to search rank")
            return urls_to_score[:MAX_DOWNLOADED_REFS]

        scored.sort(reverse=True)
        return [urls_to_score[idx] for _, idx in scored[:MAX_DOWNLOADED_REFS]]


# =====================================================================
# Memory Grounding
# =====================================================================

PROFILE_EXTRACT_SYSTEM = """\
You extract persistent user attributes (name, profession, preferences, recurring
style cues) from a single user message. Return JSON: {"updates": {key: value}}.
Only include items that are likely to remain true across future turns.
"""


class MemoryGrounding:
    def __init__(self, llm: QwenClient, store: Optional[MemoryStore] = None):
        self.llm = llm
        self.store = store or MemoryStore()

    def ground(self, state: AgentState) -> MemoryContext:
        user_id = state.user_context.user_id
        history = self.store.get_history(user_id, limit=6)
        profile = self.store.get_profile(user_id)
        kb_excerpt = self.store.select_relevant(user_id, state.user_context.prompt, max_items=5)

        ctx = MemoryContext(
            history_snippets=[f"({t.role}) {t.content[:160]}" for t in history[:-1]],
            user_profile=profile.attributes,
            kb_excerpts=kb_excerpt,
        )
        state.memory = ctx
        state.trajectory.add(
            action="grounding.memory",
            description=f"loaded {len(history)} history turns, {len(profile.attributes)} profile attrs",
            outputs={
                "history_count": len(history),
                "profile": profile.attributes,
                "kb_keys": list(kb_excerpt.keys()),
            },
        )

        # Asynchronously extract profile updates from the current user message.
        try:
            data = self.llm.chat_json(
                system=PROFILE_EXTRACT_SYSTEM,
                user=state.user_context.prompt,
                temperature=0.0,
                max_tokens=200,
            )
            updates = data.get("updates") or {}
            if isinstance(updates, dict) and updates:
                self.store.update_profile(user_id, {str(k): str(v) for k, v in updates.items()})
        except Exception as e:
            logger.warning(f"profile extraction failed ({e})")

        return ctx

    def append_turn(self, user_id: str, role: str, content: str, image_refs: Optional[List[str]] = None):
        from agent.memory_store import ConversationTurn
        self.store.append_turn(
            user_id,
            ConversationTurn(role=role, content=content, image_refs=list(image_refs or [])),
        )


# =====================================================================
# Feedback Grounding
# =====================================================================

CHECKLIST_SYSTEM = """\
You are the Feedback Planner of an image generation agent.

Given the final generation prompt, output a checklist of 3-6 observable binary
criteria that any faithful generation should satisfy. Each item should be checkable
by a vision-language model looking at the rendered image.

Return JSON: {"checklist": [str, ...]}
"""

EVAL_SYSTEM = """\
You evaluate a generated image against a checklist.

The images you receive are organized as:
  - The FIRST image is the GENERATED output (the one being judged).
  - Subsequent images (if any) are the ORIGINAL references, in their
    original order. When a checklist item mentions "image 1", "image 2",
    "the reference outfit", "the attribute image", etc., it refers to
    one of these references — NOT to the generated output.

For each checklist item, decide PASS or FAIL by comparing the GENERATED
output against the relevant reference. Be strict about counts, exact
text, and presence/absence. Describe each reference image exactly as
you observe it — do NOT guess what it contains.

If a checklist item references an image that was not provided, mark it
PASS with note "reference not provided — cannot evaluate".

Return JSON: {"items": [{"item": str, "passed": bool, "note": str}]}
"""


class FeedbackGrounding:
    """Iterative VLM-based feedback loop. Requires VLM. If VLM is disabled,
    `evaluate` raises VLMNotConfigured and the orchestrator skips it."""

    def __init__(self, vlm: QwenClient, llm: QwenClient, max_rounds: Optional[int] = None):
        self.vlm = vlm
        self.llm = llm
        self.max_rounds = max_rounds or settings.max_feedback_rounds

    def build_checklist(self, prompt: str) -> tuple[List[str], str]:
        """Return (checklist_items, error_message).

        error_message is empty on success; on failure it carries the
        underlying exception so the caller can surface it in the UI
        instead of a generic "no checklist produced".
        """
        try:
            data = self.llm.chat_json(
                system=CHECKLIST_SYSTEM,
                user=prompt,
                temperature=0.0,
                max_tokens=400,
            )
            return list(data.get("checklist") or []), ""
        except Exception as e:
            msg = f"checklist build failed: {e}"
            logger.warning(msg)
            return [], msg

    def evaluate(
        self,
        prompt: str,
        image_path: str,
        round_index: int,
        reference_images: Optional[List[str]] = None,
    ) -> FeedbackContext:
        if not self.vlm.enabled:
            raise VLMNotConfigured("Feedback grounding requires VLM")

        checklist, err = self.build_checklist(prompt)
        if not checklist:
            return FeedbackContext(
                round_index=round_index,
                summary=f"no checklist produced ({err})" if err else "no checklist produced",
            )

        # Filter reference_images to existing local paths only. URLs / missing
        # files would either fail at the workflow side or silently be ignored
        # by the VLM, neither of which helps the eval.
        ref_paths: List[str] = []
        for p in reference_images or []:
            if not p:
                continue
            try:
                if Path(p).exists():
                    ref_paths.append(p)
            except Exception:
                continue

        # Image order passed to the VLM: [GENERATED, ref1, ref2, ...].
        # See EVAL_SYSTEM for how the model is told to interpret positions.
        eval_images = [image_path] + ref_paths
        if ref_paths:
            ref_label = (
                f"\n\nImages attached (in order):\n"
                f"  - Position 1: GENERATED output (being judged).\n"
                f"  - Positions 2..{1 + len(ref_paths)}: original references.\n"
                f"Treat checklist mentions of \"image 1\", \"image 2\", "
                f"\"reference outfit\", \"attribute image\", etc. as referring "
                f"to these references (Position 2 = \"image 1\" in the "
                f"checklist's numbering, Position 3 = \"image 2\", ...)."
            )
        else:
            ref_label = (
                "\n\nNo reference images attached. For any checklist item "
                "that references an image the user provided, mark PASS "
                "with note \"reference not provided\"."
            )

        try:
            data = self.vlm.chat_json_sync(
                system=EVAL_SYSTEM,
                prompt=(
                    f"Generation prompt:\n\"\"\"{prompt}\"\"\"\n\n"
                    f"Checklist:\n" + "\n".join(f"- {c}" for c in checklist)
                    + ref_label
                ),
                images=eval_images,
                temperature=0.0,
                max_tokens=600,
            )
        except Exception as e:
            logger.warning(f"VLM evaluation failed ({e})")
            return FeedbackContext(round_index=round_index, checklist=checklist, summary=f"eval error: {e}")

        items = [
            FeedbackItem(
                checklist_item=it.get("item", ""),
                passed=bool(it.get("passed", False)),
                note=it.get("note", ""),
            )
            for it in (data.get("items") or [])
        ]
        n_pass = sum(1 for i in items if i.passed)
        summary = (
            f"round {round_index}: {n_pass}/{len(items)} passed; "
            + "; ".join(f"[{'PASS' if i.passed else 'FAIL'}] {i.checklist_item}" for i in items)
        )
        return FeedbackContext(
            round_index=round_index,
            checklist=checklist,
            items=items,
            summary=summary,
        )

    def feedback_to_text(self, fb: FeedbackContext) -> str:
        """Convert feedback context to a content-planner-readable summary."""
        failures = [i for i in fb.items if not i.passed]
        if not failures:
            return "all checklist items passed"
        return "Failed items to correct: " + " | ".join(
            f"{i.checklist_item} ({i.note})" for i in failures
        )
