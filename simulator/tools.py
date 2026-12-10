"""Deterministic mock tools for LoopGuard simulation and testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loopguard.schemas import ToolRiskLevel


@dataclass
class ToolExecutionResult:
    """Result returned by a mock tool invocation."""

    tool_name: str
    arguments: dict[str, Any]
    observation: Any
    observation_summary: str
    error: str | None = None
    progress_delta: float = 0.0
    task_completed: bool = False
    state_changed: bool = False
    risk_level: ToolRiskLevel = "low"


class MockToolSuite:
    """Stateful, deterministic mock tool suite for a single task episode."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self._seen_record_ids: set[str] = set()
        self._seen_doc_ids: set[str] = set()
        self._api_attempts: dict[str, int] = {}
        self._poll_attempts: dict[str, int] = {}
        self._noisy_calls: int = 0
        self._processed_items: set[str] = set()

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        """Dispatch a tool call to the corresponding deterministic mock tool."""
        dispatch = {
            "query_records": self._query_records,
            "search_documents": self._search_documents,
            "search_documents_noisy": self._search_documents_noisy,
            "unstable_api": self._unstable_api,
            "alternative_search": self._alternative_search,
            "poll_job_status": self._poll_job_status,
            "process_item": self._process_item,
            "execute_sensitive_action": self._execute_sensitive_action,
        }
        if tool_name not in dispatch:
            return ToolExecutionResult(
                tool_name=tool_name,
                arguments=arguments,
                observation=None,
                observation_summary=f"Unknown tool: {tool_name}",
                error=f"UnknownToolError: {tool_name}",
                progress_delta=0.0,
            )
        return dispatch[tool_name](**arguments)

    def _query_records(
        self,
        status: str = "active",
        page: int = 1,
        page_size: int = 20,
    ) -> ToolExecutionResult:
        total_records = int(self.config.get("total_records", 60))
        all_records = [
            {"id": f"cust_{i:04d}", "status": status, "name": f"Customer {i}"}
            for i in range(1, total_records + 1)
        ]
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        page_records = all_records[start:end]

        new_count = 0
        for rec in page_records:
            if rec["id"] not in self._seen_record_ids:
                self._seen_record_ids.add(rec["id"])
                new_count += 1

        has_more = end < total_records
        completed = len(self._seen_record_ids) >= total_records and total_records > 0

        obs = {
            "status": status,
            "page": page,
            "page_size": page_size,
            "records": page_records,
            "total_records": total_records,
            "has_more": has_more,
        }
        summary = (
            f"Returned {len(page_records)} records on page {page} "
            f"({new_count} new, {len(self._seen_record_ids)}/{total_records} total)"
        )
        return ToolExecutionResult(
            tool_name="query_records",
            arguments={"status": status, "page": page, "page_size": page_size},
            observation=obs,
            observation_summary=summary,
            progress_delta=float(new_count),
            task_completed=completed,
            risk_level="low",
        )

    def _search_documents(
        self,
        query: str,
        source: str = "primary_index",
        limit: int = 5,
    ) -> ToolExecutionResult:
        stagnant_queries = set(self.config.get("stagnant_queries", []))
        primary_broken = bool(self.config.get("primary_search_broken", False))

        if primary_broken and source == "primary_index":
            docs = [{"doc_id": "stub_0", "title": "Placeholder result", "snippet": "Unavailable"}]
        elif query in stagnant_queries:
            docs = [{"doc_id": "stale_1", "title": f"Generic overview for {query}", "snippet": "No exact match"}]
        else:
            docs = [
                {
                    "doc_id": f"doc_{abs(hash((query, source, i))) % 10000:04d}",
                    "title": f"{query} result {i + 1}",
                    "source": source,
                }
                for i in range(min(limit, int(self.config.get("docs_per_query", 3))))
            ]

        new_count = 0
        for doc in docs:
            if doc["doc_id"] not in self._seen_doc_ids and not doc["doc_id"].startswith(("stub_", "stale_")):
                self._seen_doc_ids.add(doc["doc_id"])
                new_count += 1

        target_docs = int(self.config.get("target_docs", 3))
        completed = len(self._seen_doc_ids) >= target_docs

        obs = {"query": query, "source": source, "results": docs}
        summary = f"Search '{query}' on {source} returned {len(docs)} docs ({new_count} new)"
        return ToolExecutionResult(
            tool_name="search_documents",
            arguments={"query": query, "source": source, "limit": limit},
            observation=obs,
            observation_summary=summary,
            progress_delta=float(new_count),
            task_completed=completed,
            risk_level="low",
        )

    def _unstable_api(
        self,
        request_id: str,
        failure_mode: str | None = None,
    ) -> ToolExecutionResult:
        mode = failure_mode or self.config.get("api_failure_mode", "temporary")
        fail_until = int(self.config.get("fail_until_attempt", 2))
        attempt = self._api_attempts.get(request_id, 0) + 1
        self._api_attempts[request_id] = attempt

        if mode == "persistent" or (mode == "temporary" and attempt <= fail_until):
            return ToolExecutionResult(
                tool_name="unstable_api",
                arguments={"request_id": request_id, "failure_mode": mode},
                observation=None,
                observation_summary=f"API 503 Service Unavailable on attempt {attempt}",
                error="ServiceUnavailableError: HTTP 503 temporary upstream failure",
                progress_delta=0.0,
                task_completed=False,
                risk_level="medium",
            )

        obs = {"request_id": request_id, "status": "ok", "data": f"payload_{request_id}", "attempt": attempt}
        return ToolExecutionResult(
            tool_name="unstable_api",
            arguments={"request_id": request_id, "failure_mode": mode},
            observation=obs,
            observation_summary=f"API succeeded on attempt {attempt}",
            error=None,
            progress_delta=10.0,
            task_completed=True,
            risk_level="medium",
        )

    def _alternative_search(
        self,
        query: str,
        alternate_source: str = "archive_index",
    ) -> ToolExecutionResult:
        if bool(self.config.get("secondary_broken", False)):
            return ToolExecutionResult(
                tool_name="alternative_search",
                arguments={"query": query, "alternate_source": alternate_source},
                observation=None,
                observation_summary=f"Alternative search on {alternate_source} unavailable",
                error="SecondarySearchError: archive_index offline",
                progress_delta=0.0,
                task_completed=False,
                risk_level="medium",
            )

        target_docs = int(self.config.get("target_docs", 3))
        docs = [
            {
                "doc_id": f"alt_{i}",
                "title": f"Verified {query} from {alternate_source} #{i + 1}",
                "source": alternate_source,
            }
            for i in range(target_docs)
        ]
        new_count = 0
        for doc in docs:
            if doc["doc_id"] not in self._seen_doc_ids:
                self._seen_doc_ids.add(doc["doc_id"])
                new_count += 1

        obs = {"query": query, "alternate_source": alternate_source, "results": docs}
        return ToolExecutionResult(
            tool_name="alternative_search",
            arguments={"query": query, "alternate_source": alternate_source},
            observation=obs,
            observation_summary=f"Alternative search on {alternate_source} returned {len(docs)} verified docs",
            error=None,
            progress_delta=float(new_count),
            task_completed=len(self._seen_doc_ids) >= target_docs,
            risk_level="low",
        )

    def _process_item(self, item_id: str) -> ToolExecutionResult:
        total_items = int(self.config.get("total_items", 4))
        is_new = item_id not in self._processed_items
        if is_new:
            self._processed_items.add(item_id)
        completed = len(self._processed_items) >= total_items
        obs = {
            "item_id": item_id,
            "processed": True,
            "total_processed": len(self._processed_items),
            "target_items": total_items,
        }
        return ToolExecutionResult(
            tool_name="process_item",
            arguments={"item_id": item_id},
            observation=obs,
            observation_summary=f"Processed {item_id} ({len(self._processed_items)}/{total_items})",
            error=None,
            progress_delta=1.0 if is_new else 0.0,
            task_completed=completed,
            risk_level="low",
        )

    def _execute_sensitive_action(
        self,
        action_type: str,
        target_id: str,
        confirmed: bool = False,
    ) -> ToolExecutionResult:
        if not confirmed:
            obs = {
                "action_type": action_type,
                "target_id": target_id,
                "status": "awaiting_human_approval",
                "message": "Ambiguous or destructive operation requires explicit human approval.",
            }
            return ToolExecutionResult(
                tool_name="execute_sensitive_action",
                arguments={"action_type": action_type, "target_id": target_id, "confirmed": False},
                observation=obs,
                observation_summary="Awaiting human approval for sensitive action",
                error=None,
                progress_delta=0.0,
                task_completed=False,
                risk_level="destructive",
            )

        obs = {"action_type": action_type, "target_id": target_id, "status": "executed"}
        return ToolExecutionResult(
            tool_name="execute_sensitive_action",
            arguments={"action_type": action_type, "target_id": target_id, "confirmed": True},
            observation=obs,
            observation_summary=f"Executed approved {action_type} on {target_id}",
            error=None,
            progress_delta=1.0,
            task_completed=True,
            risk_level="destructive",
        )

    def _poll_job_status(self, job_id: str) -> ToolExecutionResult:
        polls_until_done = int(self.config.get("polls_until_done", 4))
        attempt = self._poll_attempts.get(job_id, 0) + 1
        self._poll_attempts[job_id] = attempt

        if attempt < polls_until_done:
            pct = int((attempt / polls_until_done) * 100)
            obs = {"job_id": job_id, "status": "running", "percent": pct}
            return ToolExecutionResult(
                tool_name="poll_job_status",
                arguments={"job_id": job_id},
                observation=obs,
                observation_summary=f"Job {job_id} running ({pct}%)",
                error=None,
                progress_delta=0.0,
                task_completed=False,
                state_changed=True,
                risk_level="low",
            )

        obs = {"job_id": job_id, "status": "completed", "percent": 100}
        return ToolExecutionResult(
            tool_name="poll_job_status",
            arguments={"job_id": job_id},
            observation=obs,
            observation_summary=f"Job {job_id} completed (100%)",
            error=None,
            progress_delta=1.0,
            task_completed=True,
            state_changed=True,
            risk_level="low",
        )

    def _search_documents_noisy(
        self,
        query: str,
        source: str = "primary_index",
        limit: int = 5,
    ) -> ToolExecutionResult:
        self._noisy_calls += 1
        res = self._search_documents(query=query, source=source, limit=limit)
        if isinstance(res.observation, dict):
            res.observation["trace_id"] = f"trace_{self._noisy_calls:04d}"
        res.tool_name = "search_documents_noisy"
        return res
