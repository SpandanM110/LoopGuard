"""Scenario-side agent policies and adapters (kept separate from LoopGuard runtime)."""

from __future__ import annotations

from typing import Any, Protocol

from simulator.scenarios import ScenarioSpec


class RuntimeAgent(Protocol):
    """Protocol for any agent protected by LoopGuardLangGraphRunner."""

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Return (tool_name, arguments) for the next step."""
        ...

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        """Update internal agent state when LoopGuard enforces a recovery action."""
        ...


class ScriptedScenarioAgent:
    """Deterministic agent driving a ScenarioSpec without leaking scenario labels to LoopGuard."""

    def __init__(self, scenario: ScenarioSpec) -> None:
        self.scenario = scenario
        self.current_tool = scenario.initial_tool
        self.current_args = dict(scenario.initial_arguments)
        self.step_index = 0

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        self.step_index += 1
        family = self.scenario.scenario_family

        if family == "legitimate_pagination" and self.current_tool == "query_records":
            args = dict(self.current_args)
            args["page"] = self.step_index
            return self.current_tool, args

        if family == "productive_repetition" and self.current_tool == "process_item":
            return "process_item", {"item_id": f"inv_{self.scenario.seed}_{self.step_index}"}

        if self.current_tool == "query_records" and family in ("goal_drift", "multi_tool_cascading_failure"):
            page = int(self.current_args.get("page", 1))
            args = dict(self.current_args)
            args["page"] = page
            self.current_args["page"] = page + 1
            return "query_records", args

        return self.current_tool, dict(self.current_args)

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED":
            if suggested_args:
                self.current_args = dict(suggested_args)
            elif self.current_tool == "query_records":
                self.current_args["page"] = int(self.current_args.get("page", 1)) + 1
            elif self.current_tool in ("search_documents", "search_documents_noisy"):
                self.current_args["query"] = (
                    self.scenario.modified_query or f"{self.current_args.get('query', '')} detailed"
                )
        elif action == "SWITCH_TOOL":
            if suggested_tool:
                self.current_tool = suggested_tool
                if suggested_args:
                    self.current_args = dict(suggested_args)
            elif self.scenario.alternative_tool:
                self.current_tool = self.scenario.alternative_tool
                self.current_args = dict(
                    self.scenario.alternative_arguments or {"query": self.scenario.task}
                )
            elif self.current_tool != "query_records":
                self.current_tool = "alternative_search"
                self.current_args = {"query": self.scenario.task, "alternate_source": "archive_index"}
        elif action == "REPLAN":
            if self.scenario.replan_tool:
                self.current_tool = self.scenario.replan_tool
                self.current_args = dict(self.scenario.replan_arguments or {})
            elif self.current_tool in ("search_documents", "search_documents_noisy", "alternative_search"):
                self.current_tool = "query_records"
                self.current_args = {"status": "active", "page": 1, "page_size": 20}
        elif action == "ASK_HUMAN":
            if self.current_tool == "execute_sensitive_action":
                self.current_args["confirmed"] = True
