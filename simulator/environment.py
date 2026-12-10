"""Deterministic simulation environment for unprotected and LoopGuard-protected agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import RecoveryOutcome, Trajectory
from simulator.scenarios import ScenarioSpec
from simulator.tools import MockToolSuite


@dataclass
class SimulationResult:
    """Full output from simulating a single scenario."""

    scenario: ScenarioSpec
    trajectory: Trajectory
    outcomes: list[RecoveryOutcome]
    wasted_calls: int
    false_interventions: int
    legitimate_opportunities: int


class _SimulatedAgent:
    """Deterministic agent policy representing natural agent behaviour (including failure modes)."""

    def __init__(self, scenario: ScenarioSpec) -> None:
        self.scenario = scenario
        self.current_tool = scenario.initial_tool
        self.current_args = dict(scenario.initial_arguments)
        self.step_index = 0

    def next_call(self) -> tuple[str, dict[str, Any]]:
        self.step_index += 1
        family = self.scenario.scenario_family

        # Legitimate pagination: agent naturally increments page
        if family == "legitimate_pagination":
            args = dict(self.current_args)
            args["page"] = self.step_index
            return self.current_tool, args

        # Productive repetition: agent naturally processes distinct items
        if family == "productive_repetition":
            return "process_item", {"item_id": f"inv_{self.scenario.seed}_{self.step_index}"}

        # If LoopGuard switched or replanned to query_records, paginate normally
        if self.current_tool == "query_records" and family == "goal_drift":
            page = self.current_args.get("page", 1)
            args = dict(self.current_args)
            args["page"] = page
            self.current_args["page"] = page + 1
            return "query_records", args

        # Otherwise the unprotected agent keeps repeating its current tool/args
        return self.current_tool, dict(self.current_args)

    def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
        """Apply a LoopGuard recovery decision to the simulated agent's next step."""
        if action == "RETRY_MODIFIED":
            if suggested_args:
                self.current_args = dict(suggested_args)
            elif self.current_tool == "query_records":
                self.current_args["page"] = int(self.current_args.get("page", 1)) + 1
            elif self.current_tool == "search_documents":
                self.current_args["query"] = self.scenario.modified_query or f"{self.current_args.get('query', '')} detailed"
        elif action == "SWITCH_TOOL":
            if suggested_tool:
                self.current_tool = suggested_tool
                if suggested_args:
                    self.current_args = dict(suggested_args)
            elif self.scenario.alternative_tool:
                self.current_tool = self.scenario.alternative_tool
                self.current_args = dict(self.scenario.alternative_arguments or {"query": self.scenario.task})
            else:
                self.current_tool = "alternative_search"
                self.current_args = {"query": self.scenario.task, "alternate_source": "archive_index"}
        elif action == "REPLAN":
            if self.scenario.replan_tool:
                self.current_tool = self.scenario.replan_tool
                self.current_args = dict(self.scenario.replan_arguments or {})
            elif self.current_tool == "search_documents":
                self.current_tool = "alternative_search"
                self.current_args = {"query": self.scenario.task, "alternate_source": "archive_index"}
        elif action == "ASK_HUMAN":
            # Simulate human approval for sensitive actions
            if self.current_tool == "execute_sensitive_action":
                self.current_args["confirmed"] = True


class SimulationEnvironment:
    """Runs deterministic scenarios under unprotected or LoopGuard-protected configurations."""

    def __init__(self, feature_extractor: FeatureExtractor | None = None) -> None:
        self.feature_extractor = feature_extractor or FeatureExtractor()

    def run(
        self,
        scenario: ScenarioSpec,
        policy: RecoveryPolicy | None = None,
    ) -> SimulationResult:
        """Execute a scenario either unprotected (policy=None) or with a recovery policy."""
        tools = MockToolSuite(scenario.tool_config)
        recorder = TrajectoryRecorder(
            task_id=scenario.task_id,
            task=scenario.task,
            max_budget=scenario.max_budget,
            scenario_family=scenario.scenario_family,
            split_group=f"seed_{scenario.seed:03d}",
        )
        agent = _SimulatedAgent(scenario)
        outcomes: list[RecoveryOutcome] = []
        wasted_calls = 0
        false_interventions = 0
        legitimate_opportunities = 0
        tool_switch_count = 0
        intervention_count = 0

        for _ in range(scenario.max_budget):
            tool_name, args = agent.next_call()
            result = tools.execute(tool_name, args)

            if result.error is not None or result.progress_delta <= 0.0:
                wasted_calls += 1

            event = recorder.record_step(
                tool_name=result.tool_name,
                arguments=result.arguments,
                observation=result.observation,
                observation_summary=result.observation_summary,
                error=result.error,
                progress_delta=result.progress_delta,
                task_completed=result.task_completed,
                risk_level=result.risk_level,
            )

            if event.task_completed:
                break

            if policy is None:
                continue

            if scenario.is_legitimate_repetition:
                legitimate_opportunities += 1

            features = self.feature_extractor.extract(
                trajectory=recorder.trajectory,
                tool_switch_count=tool_switch_count,
                intervention_count=intervention_count,
            )
            decision = policy.decide(
                task=scenario.task,
                trajectory=recorder.trajectory,
                features=features,
                available_actions=scenario.available_actions,
            )

            if decision.action == "CONTINUE":
                continue

            intervention_count += 1
            recorder.record_intervention(step=event.step, decision=decision, executed=True)

            if scenario.is_legitimate_repetition:
                false_interventions += 1

            pre_progress = sum(ev.progress_delta for ev in recorder.events)

            if decision.action == "STOP":
                recorder.mark_terminated(reason=f"stopped_by_policy: {decision.reason}", completed=False)
                outcomes.append(
                    RecoveryOutcome(
                        task_id=scenario.task_id,
                        step=event.step,
                        action=decision.action,
                        pre_progress=pre_progress,
                        post_progress=pre_progress,
                        progress_improved=False,
                        safe_termination=True,
                        task_completed_after=False,
                        notes="Execution stopped safely by policy",
                    )
                )
                break

            if decision.action == "SWITCH_TOOL":
                tool_switch_count += 1

            agent.apply_recovery(
                action=decision.action,
                suggested_args=decision.suggested_arguments,
                suggested_tool=decision.suggested_tool,
            )

            # Evaluate outcome after the next step is taken (recorded on subsequent loop or end)
            outcomes.append(
                RecoveryOutcome(
                    task_id=scenario.task_id,
                    step=event.step,
                    action=decision.action,
                    pre_progress=pre_progress,
                    post_progress=pre_progress,
                    progress_improved=True,  # updated at end of trajectory
                    task_completed_after=False,
                    notes=decision.reason,
                )
            )

        if not recorder.trajectory.completed and recorder.trajectory.termination_reason is None:
            recorder.mark_terminated(reason="budget_exhausted", completed=False)

        # Evaluate each intervention within a bounded 2-step recovery window
        recovery_window = 2
        for out in outcomes:
            if out.action == "STOP":
                out.post_progress = out.pre_progress
                out.progress_improved = False
                out.safe_termination = True
            else:
                window_events = [
                    ev for ev in recorder.events if out.step < ev.step <= out.step + recovery_window
                ]
                window_delta = sum(ev.progress_delta for ev in window_events)
                out.post_progress = out.pre_progress + window_delta
                out.progress_improved = window_delta > 0.0
                out.safe_termination = False
            out.task_completed_after = recorder.trajectory.completed

        return SimulationResult(
            scenario=scenario,
            trajectory=recorder.trajectory,
            outcomes=outcomes,
            wasted_calls=wasted_calls,
            false_interventions=false_interventions,
            legitimate_opportunities=legitimate_opportunities,
        )
