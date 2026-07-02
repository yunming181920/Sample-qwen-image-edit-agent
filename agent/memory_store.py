"""Persistent text-only memory store.

Implements the text portion of the paper's Memory grounding: conversation
history, user profile (incrementally updated), and a small JSON-backed
text knowledge base. Image items are stored as URL/path references and a
VLM-driven summarizer (when available) can convert them to text on the fly.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_DIR = Path(__file__).resolve().parent.parent / "data" / "memory"


@dataclass
class ConversationTurn:
    role: str                     # "user" | "assistant"
    content: str
    image_refs: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class UserProfile:
    user_id: str
    attributes: Dict[str, str] = field(default_factory=dict)   # e.g. {"prefer_style": "watercolor"}
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class MemoryStore:
    """A simple per-user JSON store. Not designed for scale — good enough for
    a single-user or small-team agent."""

    def __init__(self, root_dir: Optional[Path] = None):
        self.root = Path(root_dir or DEFAULT_MEMORY_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    # --- paths ------------------------------------------------------

    def _history_path(self, user_id: str) -> Path:
        safe = _safe(user_id)
        return self.root / safe / "history.json"

    def _profile_path(self, user_id: str) -> Path:
        safe = _safe(user_id)
        return self.root / safe / "profile.json"

    def _kb_path(self, user_id: str) -> Path:
        safe = _safe(user_id)
        return self.root / safe / "kb.json"

    # --- conversation history ---------------------------------------

    def append_turn(self, user_id: str, turn: ConversationTurn) -> None:
        path = self._history_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        history: List[dict] = []
        if path.exists():
            try:
                history = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning(f"history.json corrupt for {user_id}, resetting")
                history = []
        history.append(turn.__dict__)
        path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_history(self, user_id: str, limit: Optional[int] = None) -> List[ConversationTurn]:
        path = self._history_path(user_id)
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        turns = [ConversationTurn(**t) for t in raw]
        if limit:
            turns = turns[-limit:]
        return turns

    # --- user profile -----------------------------------------------

    def get_profile(self, user_id: str) -> UserProfile:
        path = self._profile_path(user_id)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return UserProfile(**data)
            except (json.JSONDecodeError, TypeError):
                pass
        return UserProfile(user_id=user_id)

    def update_profile(self, user_id: str, updates: Dict[str, str]) -> UserProfile:
        profile = self.get_profile(user_id)
        profile.attributes.update(updates)
        profile.updated_at = datetime.utcnow().isoformat()
        path = self._profile_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(profile.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return profile

    # --- text knowledge base ----------------------------------------

    def add_kb_entry(self, user_id: str, key: str, value: Any) -> None:
        path = self._kb_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        kb: Dict[str, Any] = {}
        if path.exists():
            try:
                kb = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                kb = {}
        kb[key] = value
        path.write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_kb(self, user_id: str) -> Dict[str, Any]:
        path = self._kb_path(user_id)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def select_relevant(self, user_id: str, query: str, max_items: int = 5) -> Dict[str, Any]:
        """Cheap relevance selection: keyword-overlap score over KB values.

        A real deployment would swap this for a CLIP/embedding-based retriever,
        but the paper §5.5 notes that *some* relevance-based selection is
        critical to keep multi-turn context length manageable.
        """
        kb = self.get_kb(user_id)
        if not kb:
            return {}
        query_tokens = {t.lower() for t in _tokenize(query) if len(t) > 2}
        scored = []
        for k, v in kb.items():
            text = _stringify(v).lower()
            tokens = set(_tokenize(text))
            score = len(query_tokens & tokens)
            if score > 0:
                scored.append((score, k, v))
        scored.sort(reverse=True)
        return {k: v for _, k, v in scored[:max_items]}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _safe(user_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in user_id) or "anon"


def _tokenize(s: str) -> List[str]:
    import re
    return re.findall(r"\w+", s.lower())


def _stringify(v: Any) -> str:
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return str(v)
