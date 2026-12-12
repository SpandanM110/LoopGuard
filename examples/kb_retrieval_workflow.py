"""Second independent external workflow domain: read-only Knowledge Base search & archive recovery.

Demonstrates LoopGuard protecting a standalone LangGraph retrieval agent over SQLite
without simulator dependencies or billing-domain assumptions.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SearchKBDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    page: int = Field(default=1, ge=1)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned


class SearchKBArchiveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned


KB_TOOL_SCHEMAS: dict[str, Any] = {
    "search_kb_docs": SearchKBDocsArgs,
    "search_kb_archive": SearchKBArchiveArgs,
}
KB_TOOL_RISKS: dict[str, str] = {
    "search_kb_docs": "low",
    "search_kb_archive": "low",
}


class SQLiteKnowledgeBaseService:
    """Independent SQLite-backed read-only KB retrieval & backup archive service."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self.persistent_primary_down: bool = False
        self.calls: list[tuple[str, dict[str, Any]]] = []
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_articles (
                    doc_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    title TEXT NOT NULL
                )
                """
            )
            conn.executemany(
                "INSERT OR IGNORE INTO kb_articles(doc_id, topic, page_num, title) VALUES(?, ?, ?, ?)",
                [
                    ("kb_001", "zero trust", 1, "Zero Trust Architecture Overview"),
                    ("kb_002", "zero trust", 2, "Service-to-Service Token Rotation"),
                    ("kb_003", "zero trust", 3, "Fencing Tokens & Idempotency Keys"),
                ],
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, isolation_level=None, timeout=15.0)

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((tool_name, dict(args)))
        if tool_name == "search_kb_docs":
            if self.persistent_primary_down:
                return {"observation": {}, "error": "503 Primary KB index unavailable", "risk_level": "low"}
            query_norm = str(args["query"]).lower()
            page = int(args.get("page", 1))
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT doc_id, title FROM kb_articles WHERE topic = ? AND page_num = ? ORDER BY doc_id",
                    (query_norm, page),
                ).fetchall()
            docs = [{"doc_id": r[0], "title": r[1]} for r in rows]
            return {
                "observation": {"results": docs, "query": args["query"], "page": page},
                "observation_summary": f"Returned {len(docs)} KB docs for page {page}",
                "task_completed": page >= 2 and len(docs) > 0,
                "risk_level": "low",
            }
        if tool_name == "search_kb_archive":
            query_norm = str(args["query"]).lower()
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT doc_id, title FROM kb_articles WHERE topic = ? ORDER BY doc_id",
                    (query_norm,),
                ).fetchall()
            docs = [{"doc_id": r[0], "title": r[1]} for r in rows]
            return {
                "observation": {"results": docs, "source": "kb_archive", "query": args["query"]},
                "observation_summary": f"Recovered {len(docs)} KB docs from archive",
                "task_completed": len(docs) > 0,
                "risk_level": "low",
            }
        return {"observation": {}, "error": f"Unknown KB tool '{tool_name}'", "task_completed": False}


class KBRetrievalLangGraphAgent:
    """Separately authored LangGraph StateGraph agent for read-only KB retrieval."""

    def __init__(self, *, mode: str = "stuck_pagination", query: str = "  Zero Trust  ") -> None:
        from typing import TypedDict
        from langgraph.graph import END, START, StateGraph

        class _KBState(TypedDict):
            mode: str
            query: str
            page: int
            use_archive: bool
            tool_name: str
            tool_args: dict[str, Any]

        def choose_retrieval_call(s: _KBState) -> dict[str, Any]:
            if s["mode"] == "unapproved_write":
                return {"tool_name": "delete_kb_article", "tool_args": {"doc_id": "kb_001"}}
            if s["mode"] == "primary_outage" and s["use_archive"]:
                return {"tool_name": "search_kb_archive", "tool_args": {"query": s["query"]}}
            return {"tool_name": "search_kb_docs", "tool_args": {"query": s["query"], "page": s["page"]}}

        graph = StateGraph(_KBState)
        graph.add_node("choose", choose_retrieval_call)
        graph.add_edge(START, "choose")
        graph.add_edge("choose", END)
        self._graph = graph.compile()
        self.mode = mode
        self.query = query
        self.page = 1
        self.use_archive = False

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.mode == "legitimate_pagination":
            self.page += 1
        out = self._graph.invoke(
            {
                "mode": self.mode,
                "query": self.query,
                "page": self.page,
                "use_archive": self.use_archive,
                "tool_name": "",
                "tool_args": {},
            }
        )
        return str(out["tool_name"]), dict(out["tool_args"])

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED":
            if isinstance(suggested_args, dict) and "page" in suggested_args:
                self.page = int(suggested_args["page"])
            else:
                self.page += 1
        elif action == "SWITCH_TOOL":
            self.use_archive = True
        elif action == "REPLAN":
            self.use_archive = True
            self.page += 1
