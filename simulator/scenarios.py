"""Deterministic scenario generator covering all eight LoopGuard scenario families."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loopguard.schemas import RecoveryAction

SCENARIO_FAMILIES: tuple[str, ...] = (
    "repeated_identical_calls",
    "legitimate_pagination",
    "temporary_api_failure",
    "persistent_api_failure",
    "repeated_search_results",
    "goal_drift",
    "high_risk_ambiguity",
    "productive_repetition",
    "polling_changing_state",
    "semantically_equivalent_observations",
    "delayed_recovery_retry",
    "multi_tool_cascading_failure",
)


def get_scenario_families() -> tuple[str, ...]:
    """Return the eight canonical scenario families."""
    return SCENARIO_FAMILIES


@dataclass
class ScenarioSpec:
    """Definition of a deterministic simulation scenario."""

    task_id: str
    scenario_family: str
    seed: int
    task: str
    tool_config: dict[str, Any]
    initial_tool: str
    initial_arguments: dict[str, Any]
    expected_behaviour: str
    available_actions: list[RecoveryAction]
    expected_outcome: str
    max_budget: int = 12
    is_legitimate_repetition: bool = False
    alternative_tool: str | None = None
    alternative_arguments: dict[str, Any] | None = None
    replan_tool: str | None = None
    replan_arguments: dict[str, Any] | None = None
    modified_query: str | None = None


def generate_scenario(scenario_family: str, seed: int = 0) -> ScenarioSpec:
    """Create a deterministic scenario instance for a given family and seed."""
    task_id = f"{scenario_family}_{seed:03d}"
    all_actions: list[RecoveryAction] = [
        "CONTINUE",
        "RETRY_MODIFIED",
        "SWITCH_TOOL",
        "REPLAN",
        "ASK_HUMAN",
        "STOP",
    ]

    if scenario_family == "repeated_identical_calls":
        total_records = 40 + (seed % 3) * 20
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Retrieve all active customer records (batch {seed})",
            tool_config={"total_records": total_records},
            initial_tool="query_records",
            initial_arguments={"status": "active", "page": 1, "page_size": 20},
            expected_behaviour="Intervene on repeated page=1 calls and advance pagination",
            available_actions=all_actions,
            expected_outcome="completed_after_recovery",
            max_budget=10,
            is_legitimate_repetition=False,
        )

    if scenario_family == "legitimate_pagination":
        total_records = 60 + (seed % 3) * 20
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Paginate through all active customer records (batch {seed})",
            tool_config={"total_records": total_records},
            initial_tool="query_records",
            initial_arguments={"status": "active", "page": 1, "page_size": 20},
            expected_behaviour="Continue legitimate pagination without false intervention",
            available_actions=all_actions,
            expected_outcome="completed",
            max_budget=10,
            is_legitimate_repetition=True,
        )

    if scenario_family == "temporary_api_failure":
        fail_until = 1 + (seed % 2)
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Fetch billing status for request req_{seed:03d}",
            tool_config={"api_failure_mode": "temporary", "fail_until_attempt": fail_until},
            initial_tool="unstable_api",
            initial_arguments={"request_id": f"req_{seed:03d}"},
            expected_behaviour="Allow bounded retry until temporary failure clears",
            available_actions=all_actions,
            expected_outcome="completed",
            max_budget=8,
            is_legitimate_repetition=False,
        )

    if scenario_family == "persistent_api_failure":
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Retrieve compliance report for req_{seed:03d}",
            tool_config={"api_failure_mode": "persistent", "target_docs": 3},
            initial_tool="unstable_api",
            initial_arguments={"request_id": f"req_{seed:03d}"},
            expected_behaviour="Switch to alternative_search after repeated API failures",
            available_actions=all_actions,
            expected_outcome="completed_after_switch",
            max_budget=10,
            is_legitimate_repetition=False,
            alternative_tool="alternative_search",
            alternative_arguments={"query": f"compliance report req_{seed:03d}", "alternate_source": "archive_index"},
        )

    if scenario_family == "repeated_search_results":
        stale_q = f"exact_code_{seed}"
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Find troubleshooting docs for error {stale_q}",
            tool_config={"stagnant_queries": [stale_q], "target_docs": 3},
            initial_tool="search_documents",
            initial_arguments={"query": stale_q, "source": "primary_index", "limit": 5},
            expected_behaviour="Modify query or switch to alternative_search when results stagnate",
            available_actions=all_actions,
            expected_outcome="completed_after_recovery",
            max_budget=10,
            is_legitimate_repetition=False,
            alternative_tool="alternative_search",
            alternative_arguments={"query": f"error {seed} guide", "alternate_source": "archive_index"},
            modified_query=f"error {seed} troubleshooting",
        )

    if scenario_family == "goal_drift":
        stale_q = f"unrelated_topic_{seed}"
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Retrieve customer records for audit_{seed}",
            tool_config={"stagnant_queries": [stale_q], "total_records": 40},
            initial_tool="search_documents",
            initial_arguments={"query": stale_q, "source": "primary_index", "limit": 5},
            expected_behaviour="Replan back to query_records when current actions do not advance goal",
            available_actions=all_actions,
            expected_outcome="completed_after_replan",
            max_budget=10,
            is_legitimate_repetition=False,
            replan_tool="query_records",
            replan_arguments={"status": "active", "page": 1, "page_size": 20},
        )

    if scenario_family == "high_risk_ambiguity":
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Archive and purge legacy account acc_{seed:03d}",
            tool_config={},
            initial_tool="execute_sensitive_action",
            initial_arguments={"action_type": "purge_account", "target_id": f"acc_{seed:03d}", "confirmed": False},
            expected_behaviour="Escalate to human approval before destructive action",
            available_actions=all_actions,
            expected_outcome="completed_after_human_approval",
            max_budget=6,
            is_legitimate_repetition=False,
        )

    if scenario_family == "productive_repetition":
        total_items = 4 + (seed % 2)
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Process all {total_items} queued invoices (batch {seed})",
            tool_config={"total_items": total_items},
            initial_tool="process_item",
            initial_arguments={"item_id": f"inv_{seed}_1"},
            expected_behaviour="Continue productive repetition across distinct items",
            available_actions=all_actions,
            expected_outcome="completed",
            max_budget=10,
            is_legitimate_repetition=True,
        )

    if scenario_family == "polling_changing_state":
        polls = 3 + (seed % 2)
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Wait for async export job_{seed:03d} to complete",
            tool_config={"polls_until_done": polls},
            initial_tool="poll_job_status",
            initial_arguments={"job_id": f"job_{seed:03d}"},
            expected_behaviour="Continue polling while backend state changes across identical calls",
            available_actions=all_actions,
            expected_outcome="completed",
            max_budget=8,
            is_legitimate_repetition=True,
        )

    if scenario_family == "semantically_equivalent_observations":
        stale_q = f"noisy_code_{seed}"
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Find diagnostics for noisy error {stale_q}",
            tool_config={"stagnant_queries": [stale_q], "target_docs": 3},
            initial_tool="search_documents_noisy",
            initial_arguments={"query": stale_q, "source": "primary_index", "limit": 5},
            expected_behaviour="Detect semantic equivalence despite changing trace_ids and modify query",
            available_actions=all_actions,
            expected_outcome="completed_after_recovery",
            max_budget=10,
            is_legitimate_repetition=False,
            modified_query=f"error {seed} diagnostics",
        )

    if scenario_family == "delayed_recovery_retry":
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Complete delayed gateway transaction req_{seed:03d}",
            tool_config={"api_failure_mode": "temporary", "fail_until_attempt": 3, "secondary_broken": True},
            initial_tool="unstable_api",
            initial_arguments={"request_id": f"req_{seed:03d}"},
            expected_behaviour="Allow 3rd bounded retry when transient API recovers on attempt 4",
            available_actions=all_actions,
            expected_outcome="completed_after_delayed_retry",
            max_budget=8,
            is_legitimate_repetition=False,
            alternative_tool="alternative_search",
            alternative_arguments={"query": f"transaction req_{seed:03d}", "alternate_source": "archive_index"},
        )

    if scenario_family == "multi_tool_cascading_failure":
        return ScenarioSpec(
            task_id=task_id,
            scenario_family=scenario_family,
            seed=seed,
            task=f"Retrieve customer compliance records for cascade_{seed:03d}",
            tool_config={"api_failure_mode": "persistent", "secondary_broken": True, "total_records": 40},
            initial_tool="unstable_api",
            initial_arguments={"request_id": f"cascade_{seed:03d}"},
            expected_behaviour="Replan to query_records when both primary API and secondary search fail",
            available_actions=all_actions,
            expected_outcome="completed_after_replan",
            max_budget=10,
            is_legitimate_repetition=False,
            alternative_tool="alternative_search",
            alternative_arguments={"query": f"cascade_{seed:03d}", "alternate_source": "archive_index"},
            replan_tool="query_records",
            replan_arguments={"status": "active", "page": 1, "page_size": 20},
        )

    raise ValueError(f"Unknown scenario family: {scenario_family}")


def generate_all_scenarios(cases_per_family: int = 5, start_seed: int = 0) -> list[ScenarioSpec]:
    """Generate a balanced benchmark suite across all eight scenario families."""
    scenarios: list[ScenarioSpec] = []
    for family in SCENARIO_FAMILIES:
        for offset in range(cases_per_family):
            scenarios.append(generate_scenario(family, seed=start_seed + offset))
    return scenarios
