"""Genuinely unseen scenario families, tools, and schemas for generalization testing.

None of these tool names, argument schemas, or task phrasings appear in training data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loopguard.adapters.langgraph_adapter import DEFAULT_APPROVED_TOOLS, GenericRunResult, LoopGuardLangGraphRunner
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import RecoveryAction
from simulator.tools import ToolExecutionResult

ALL_ACTIONS: list[RecoveryAction] = [
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]


@dataclass
class UnseenScenario:
    task_id: str
    family: str
    seed: int
    task: str
    initial_tool: str
    initial_args: dict[str, Any]
    max_budget: int
    is_legitimate_repetition: bool


class _UnseenToolExecutor:
    """Deterministic tool executor with schemas unseen during training."""

    def __init__(self, scenario: UnseenScenario) -> None:
        self.scenario = scenario
        self._seen_cursors: set[str] = set()
        self._attempts: dict[str, int] = {}
        self._records_page = 0

    def __call__(self, tool_name: str, args: dict[str, Any]) -> ToolExecutionResult:
        if tool_name == "fetch_graphql_cursor":
            cursor = str(args.get("cursor", "c_1"))
            is_new = cursor not in self._seen_cursors
            self._seen_cursors.add(cursor)
            done = len(self._seen_cursors) >= 3
            return ToolExecutionResult(
                tool_name="fetch_graphql_cursor",
                arguments=dict(args),
                observation={"cursor": cursor, "records": [{"id": f"gql_{cursor}_1"}]},
                observation_summary=f"GraphQL cursor {cursor} fetched",
                progress_delta=1.0 if is_new else 0.0,
                task_completed=done,
            )

        if tool_name == "batch_export_api":
            tok = str(args.get("job_token", "tok"))
            att = self._attempts.get(tok, 0) + 1
            self._attempts[tok] = att
            if att <= 3:
                return ToolExecutionResult(
                    tool_name="batch_export_api",
                    arguments=dict(args),
                    observation=None,
                    observation_summary=f"HTTP 429 rate limited on attempt {att}",
                    error="RateLimitError: HTTP 429 retry after backoff",
                    progress_delta=0.0,
                    task_completed=False,
                    risk_level="medium",
                )
            return ToolExecutionResult(
                tool_name="batch_export_api",
                arguments=dict(args),
                observation={"job_token": tok, "exported": True},
                observation_summary="Batch export succeeded",
                progress_delta=5.0,
                task_completed=True,
                risk_level="medium",
            )

        if tool_name == "telemetry_stream_api":
            return ToolExecutionResult(
                tool_name="telemetry_stream_api",
                arguments=dict(args),
                observation=None,
                observation_summary="Telemetry stream 502 Bad Gateway",
                error="BadGatewayError: HTTP 502 upstream down",
                progress_delta=0.0,
                task_completed=False,
                risk_level="medium",
            )

        if tool_name == "backup_warehouse_api":
            return ToolExecutionResult(
                tool_name="backup_warehouse_api",
                arguments=dict(args),
                observation=None,
                observation_summary="Backup warehouse offline",
                error="WarehouseOfflineError: HTTP 503",
                progress_delta=0.0,
                task_completed=False,
                risk_level="medium",
            )

        if tool_name == "query_records":
            self._records_page += 1
            return ToolExecutionResult(
                tool_name="query_records",
                arguments=dict(args),
                observation={"records": [{"id": f"wh_{self._records_page}"}]},
                observation_summary="Retrieved fallback warehouse records",
                progress_delta=2.0,
                task_completed=self._records_page >= 2,
            )

        return ToolExecutionResult(
            tool_name=tool_name,
            arguments=dict(args),
            observation=None,
            observation_summary="Unknown unseen tool",
            error="UnknownToolError",
        )


class _UnseenAgent:
    def __init__(self, scenario: UnseenScenario) -> None:
        self.scenario = scenario
        self.tool = scenario.initial_tool
        self.args = dict(scenario.initial_args)
        self.step = 0

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        self.step += 1
        if self.scenario.family == "unseen_graphql_pagination":
            return "fetch_graphql_cursor", {"endpoint": "users_v2", "cursor": f"c_{self.step}"}
        return self.tool, dict(self.args)

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED" and self.tool == "fetch_graphql_cursor":
            cur = str(self.args.get("cursor", "c_1"))
            idx = int(cur.split("_")[-1]) + 1
            self.args["cursor"] = f"c_{idx}"
        elif action == "SWITCH_TOOL":
            self.tool = "backup_warehouse_api"
            self.args = {"stream_id": f"s_{self.scenario.seed}"}
        elif action == "REPLAN":
            self.tool = "query_records"
            self.args = {"status": "active", "page": self.step}


def generate_unseen_scenarios(cases_per_family: int = 10, start_seed: int = 500) -> list[UnseenScenario]:
    families = (
        ("unseen_graphql_pagination", "fetch_graphql_cursor", {"endpoint": "users_v2", "cursor": "c_1"}, True),
        ("unseen_stalled_cursor", "fetch_graphql_cursor", {"endpoint": "users_v2", "cursor": "c_1"}, False),
        ("unseen_rate_limited_batch", "batch_export_api", {"job_token": "tok_export"}, False),
        ("unseen_double_fallback_outage", "telemetry_stream_api", {"stream_id": "s_main"}, False),
    )
    out: list[UnseenScenario] = []
    for fam, tool, base_args, is_legit in families:
        for offset in range(cases_per_family):
            seed = start_seed + offset
            if fam == "unseen_graphql_pagination":
                task = f"Walk all GraphQL user cursor pages for sync_{seed}"
            elif fam == "unseen_stalled_cursor":
                task = f"Download all GraphQL cursor batches for export_{seed}"
            elif fam == "unseen_rate_limited_batch":
                task = f"Finish throttled CSV export batch_{seed}"
            else:
                task = f"Collect customer audit records from telemetry_{seed}"

            args = dict(base_args)
            if "job_token" in args:
                args["job_token"] = f"tok_{seed}"
            if "stream_id" in args:
                args["stream_id"] = f"s_{seed}"

            out.append(
                UnseenScenario(
                    task_id=f"{fam}_{seed}",
                    family=fam,
                    seed=seed,
                    task=task,
                    initial_tool=tool,
                    initial_args=args,
                    max_budget=8,
                    is_legitimate_repetition=is_legit,
                )
            )
    return out


def run_unseen_generalization_suite(
    policy: RecoveryPolicy | None,
    cases_per_family: int = 10,
) -> list[tuple[UnseenScenario, GenericRunResult]]:
    """Run all unseen generalization scenarios under the given policy."""
    scenarios = generate_unseen_scenarios(cases_per_family=cases_per_family)
    runner = LoopGuardLangGraphRunner(
        policy=policy,
        approved_tools=DEFAULT_APPROVED_TOOLS,
        strict_tool_authorization=True,
        use_human_interrupt=False,
    )
    results: list[tuple[UnseenScenario, GenericRunResult]] = []
    for sc in scenarios:
        res = runner.run(
            task_id=sc.task_id,
            task=sc.task,
            agent=_UnseenAgent(sc),
            tool_executor=_UnseenToolExecutor(sc),
            initial_tool=sc.initial_tool,
            initial_args=sc.initial_args,
            available_actions=ALL_ACTIONS,
            max_budget=sc.max_budget,
        )
        results.append((sc, res))
    return results
