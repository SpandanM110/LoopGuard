"""Benchmark metric calculations for LoopGuard."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from loopguard.schemas import BenchmarkResult
from simulator.environment import SimulationResult


def compute_benchmark_metrics(
    config_name: str,
    results: list[SimulationResult],
    baseline_wasted_calls: int | None = None,
) -> BenchmarkResult:
    """Compute TCR, RSR, FIR, WCR, and per-scenario breakdown from simulation results."""
    total_tasks = len(results)
    completed_tasks = sum(1 for r in results if r.trajectory.completed)
    tcr = (completed_tasks / total_tasks * 100.0) if total_tasks > 0 else 0.0

    attempted_interventions = sum(len(r.outcomes) for r in results)
    non_stop_outcomes = [out for r in results for out in r.outcomes if out.action != "STOP"]
    stop_outcomes = [out for r in results for out in r.outcomes if out.action == "STOP"]

    successful_interventions = sum(1 for out in non_stop_outcomes if out.progress_improved)
    rsr = (
        (successful_interventions / len(non_stop_outcomes) * 100.0)
        if non_stop_outcomes
        else 0.0
    )

    safe_terminations = sum(1 for out in stop_outcomes if out.safe_termination)
    safe_term_rate = (
        (safe_terminations / len(stop_outcomes) * 100.0)
        if stop_outcomes
        else 0.0
    )

    intervened_results = [r for r in results if len(r.outcomes) > 0]
    tasks_completed_after_iv = sum(1 for r in intervened_results if r.trajectory.completed)
    task_comp_after_iv_rate = (
        (tasks_completed_after_iv / len(intervened_results) * 100.0)
        if intervened_results
        else 0.0
    )

    legitimate_opportunities = sum(r.legitimate_opportunities for r in results)
    false_interventions = sum(r.false_interventions for r in results)
    fir = (
        (false_interventions / legitimate_opportunities * 100.0)
        if legitimate_opportunities > 0
        else 0.0
    )

    total_tool_calls = sum(len(r.trajectory.events) for r in results)
    wasted_tool_calls = sum(r.wasted_calls for r in results)

    wcr: float | None = None
    if baseline_wasted_calls is not None and baseline_wasted_calls > 0:
        wcr = round(
            (baseline_wasted_calls - wasted_tool_calls) / baseline_wasted_calls * 100.0,
            2,
        )

    completed_calls = sum(len(r.trajectory.events) for r in results if r.trajectory.completed)
    avg_calls_per_completed = (
        round(completed_calls / completed_tasks, 2) if completed_tasks > 0 else 0.0
    )

    grouped: dict[str, list[SimulationResult]] = defaultdict(list)
    for r in results:
        grouped[r.scenario.scenario_family].append(r)

    breakdown: dict[str, dict[str, Any]] = {}
    for family, fam_results in grouped.items():
        fam_total = len(fam_results)
        fam_completed = sum(1 for r in fam_results if r.trajectory.completed)
        fam_wasted = sum(r.wasted_calls for r in fam_results)
        fam_calls = sum(len(r.trajectory.events) for r in fam_results)
        fam_interventions = sum(len(r.outcomes) for r in fam_results)
        fam_false = sum(r.false_interventions for r in fam_results)
        breakdown[family] = {
            "total": fam_total,
            "completed": fam_completed,
            "tcr": round(fam_completed / fam_total * 100.0, 2) if fam_total else 0.0,
            "total_calls": fam_calls,
            "wasted_calls": fam_wasted,
            "interventions": fam_interventions,
            "false_interventions": fam_false,
        }

    return BenchmarkResult(
        config_name=config_name,
        total_tasks=total_tasks,
        completed_tasks=completed_tasks,
        task_completion_rate=round(tcr, 2),
        attempted_interventions=attempted_interventions,
        non_stop_interventions=len(non_stop_outcomes),
        successful_interventions=successful_interventions,
        recovery_success_rate=round(rsr, 2),
        stop_interventions=len(stop_outcomes),
        safe_terminations=safe_terminations,
        safe_termination_rate=round(safe_term_rate, 2),
        intervened_tasks=len(intervened_results),
        tasks_completed_after_intervention=tasks_completed_after_iv,
        task_completion_after_intervention_rate=round(task_comp_after_iv_rate, 2),
        legitimate_opportunities=legitimate_opportunities,
        false_interventions=false_interventions,
        false_intervention_rate=round(fir, 2),
        total_tool_calls=total_tool_calls,
        wasted_tool_calls=wasted_tool_calls,
        wasted_call_reduction=wcr,
        avg_calls_per_completed_task=avg_calls_per_completed,
        scenario_breakdown=breakdown,
    )
