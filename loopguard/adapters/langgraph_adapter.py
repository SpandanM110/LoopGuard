"""Explicit LangGraph StateGraph integration for LoopGuard."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from loopguard.controller.recovery import SafetyController
from loopguard.controller.validator import SafetyConfig
from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, RecoveryOutcome
from simulator.environment import SimulationResult
from simulator.scenarios import ScenarioSpec
from simulator.tools import MockToolSuite


class AgentState(TypedDict):
    """Typed LangGraph state for LoopGuard-protected agent execution."""

    task_id: str
    task: str
    messages: Annotated[list[dict[str, Any]], operator.add]
    trajectory: Annotated[list[dict[str, Any]], operator.add]
    features: dict[str, Any]

    recovery_action: RecoveryAction
    recovery_reason: str
    recovery_confidence: float

    intervention_count: int
    tool_call_count: int
    tool_switch_count: int

    current_tool: str
    current_args: dict[str, Any]
    available_actions: list[RecoveryAction]
    max_budget: int

    completed: bool
    termination_reason: str
    human_approved: bool | None


class LoopGuardLangGraphRunner:
    """Runs a ScenarioSpec through an explicit LangGraph StateGraph with LoopGuard."""

    def __init__(
        self,
        policy: RecoveryPolicy | None = None,
        safety_config: SafetyConfig | None = None,
        use_human_interrupt: bool = False,
    ) -> None:
        self.policy = policy
        self.safety_config = safety_config or SafetyConfig()
        self.use_human_interrupt = use_human_interrupt
        self.feature_extractor = FeatureExtractor()

    def run_scenario(self, scenario: ScenarioSpec) -> SimulationResult:
        """Execute a scenario via LangGraph StateGraph and return SimulationResult."""
        tools = MockToolSuite(scenario.tool_config)
        recorder = TrajectoryRecorder(
            task_id=scenario.task_id,
            task=scenario.task,
            max_budget=scenario.max_budget,
            scenario_family=scenario.scenario_family,
            split_group=f"seed_{scenario.seed:03d}",
        )
        approved_tools = {
            "query_records",
            "search_documents",
            "unstable_api",
            "alternative_search",
            "process_item",
            "execute_sensitive_action",
        }
        controller = SafetyController(config=self.safety_config, approved_tools=approved_tools)
        outcomes: list[RecoveryOutcome] = []
        stats = {
            "wasted_calls": 0,
            "false_interventions": 0,
            "legitimate_opportunities": 0,
            "step_index": 0,
        }

        def agent_node(state: AgentState) -> dict[str, Any]:
            stats["step_index"] += 1
            step_idx = stats["step_index"]
            tool = state["current_tool"]
            args = dict(state["current_args"])

            if scenario.scenario_family == "legitimate_pagination":
                args["page"] = step_idx
            elif scenario.scenario_family == "productive_repetition":
                tool = "process_item"
                args = {"item_id": f"inv_{scenario.seed}_{step_idx}"}
            elif tool == "query_records" and scenario.scenario_family == "goal_drift":
                page = int(args.get("page", 1))
                args["page"] = page
                next_args = dict(args)
                next_args["page"] = page + 1
                return {
                    "current_tool": tool,
                    "current_args": args,
                    "messages": [{"role": "agent", "tool": tool, "args": args}],
                }

            return {
                "current_tool": tool,
                "current_args": args,
                "messages": [{"role": "agent", "tool": tool, "args": args}],
            }

        def execute_tool_node(state: AgentState) -> dict[str, Any]:
            tool_name = state["current_tool"]
            args = dict(state["current_args"])
            result = tools.execute(tool_name, args)

            if not controller.can_execute_tool(tool_name, args, result.risk_level):
                return {
                    "completed": True,
                    "termination_reason": "blocked_duplicate_side_effect",
                    "messages": [{"role": "system", "content": "Blocked duplicate side-effecting call"}],
                }

            controller.record_tool_outcome(tool_name, args, result.risk_level, result.error)
            if result.error is not None or result.progress_delta <= 0.0:
                stats["wasted_calls"] += 1

            event = recorder.record_step(
                tool_name=result.tool_name,
                arguments=result.arguments,
                observation=result.observation,
                observation_summary=result.observation_summary,
                error=result.error,
                progress_delta=result.progress_delta,
                task_completed=result.task_completed,
                graph_node="execute_tool",
                risk_level=result.risk_level,
            )

            # Advance pagination state for goal_drift after recovery to query_records
            updated_args = dict(args)
            if tool_name == "query_records" and scenario.scenario_family == "goal_drift":
                updated_args["page"] = int(args.get("page", 1)) + 1

            return {
                "current_args": updated_args,
                "tool_call_count": state["tool_call_count"] + 1,
                "trajectory": [event.model_dump(mode="json")],
                "completed": event.task_completed,
                "termination_reason": "task_completed" if event.task_completed else state["termination_reason"],
            }

        def features_node(state: AgentState) -> dict[str, Any]:
            feats = self.feature_extractor.extract(
                trajectory=recorder.trajectory,
                tool_switch_count=state["tool_switch_count"],
                intervention_count=state["intervention_count"],
            )
            return {"features": feats.model_dump()}

        def policy_node(state: AgentState) -> dict[str, Any]:
            if state["completed"]:
                return {"recovery_action": "STOP", "recovery_reason": "Task completed", "recovery_confidence": 1.0}

            if state["tool_call_count"] >= state["max_budget"]:
                recorder.mark_terminated("budget_exhausted", completed=False)
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": "Budget exhausted",
                    "recovery_confidence": 1.0,
                    "termination_reason": "budget_exhausted",
                }

            if self.policy is None:
                return {
                    "recovery_action": "CONTINUE",
                    "recovery_reason": "Unprotected execution",
                    "recovery_confidence": 1.0,
                }

            if scenario.is_legitimate_repetition:
                stats["legitimate_opportunities"] += 1

            feats = ProgressFeatures.model_validate(state["features"])
            val_result = controller.evaluate_policy_safely(
                policy=self.policy,
                task=state["task"],
                trajectory=recorder.trajectory,
                features=feats,
                available_actions=state["available_actions"],
            )
            decision = val_result.approved_decision

            if decision.action != "CONTINUE":
                recorder.record_intervention(
                    step=len(recorder.events),
                    decision=decision,
                    executed=True,
                )
                if scenario.is_legitimate_repetition:
                    stats["false_interventions"] += 1

                pre_progress = sum(ev.progress_delta for ev in recorder.events)
                outcomes.append(
                    RecoveryOutcome(
                        task_id=scenario.task_id,
                        step=len(recorder.events),
                        action=decision.action,
                        pre_progress=pre_progress,
                        post_progress=pre_progress,
                        progress_improved=decision.action == "STOP",
                        task_completed_after=False,
                        notes=decision.reason,
                    )
                )

            return {
                "recovery_action": decision.action,
                "recovery_reason": decision.reason,
                "recovery_confidence": decision.confidence,
                "intervention_count": state["intervention_count"] + (0 if decision.action == "CONTINUE" else 1),
            }

        def retry_modified_node(state: AgentState) -> dict[str, Any]:
            args = dict(state["current_args"])
            tool = state["current_tool"]
            if tool == "query_records":
                args["page"] = int(args.get("page", 1)) + 1
            elif tool == "search_documents":
                args["query"] = scenario.modified_query or f"{args.get('query', '')} detailed"
            return {"current_args": args}

        def switch_tool_node(state: AgentState) -> dict[str, Any]:
            alt_tool = scenario.alternative_tool or "alternative_search"
            alt_args = dict(scenario.alternative_arguments or {"query": scenario.task, "alternate_source": "archive_index"})
            return {
                "current_tool": alt_tool,
                "current_args": alt_args,
                "tool_switch_count": state["tool_switch_count"] + 1,
            }

        def replan_node(state: AgentState) -> dict[str, Any]:
            if scenario.replan_tool:
                return {
                    "current_tool": scenario.replan_tool,
                    "current_args": dict(scenario.replan_arguments or {}),
                }
            return {
                "current_tool": "alternative_search",
                "current_args": {"query": scenario.task, "alternate_source": "archive_index"},
            }

        def ask_human_node(state: AgentState) -> dict[str, Any]:
            if self.use_human_interrupt:
                approved = interrupt({"task": state["task"], "tool": state["current_tool"], "args": state["current_args"]})
            else:
                approved = True
            args = dict(state["current_args"])
            if approved and state["current_tool"] == "execute_sensitive_action":
                args["confirmed"] = True
            return {"human_approved": bool(approved), "current_args": args}

        def stop_node(state: AgentState) -> dict[str, Any]:
            if not state["completed"] and not recorder.trajectory.termination_reason:
                recorder.mark_terminated(state["recovery_reason"] or "stopped", completed=False)
            return {"termination_reason": recorder.trajectory.termination_reason or "stopped"}

        def route_after_policy(state: AgentState) -> str:
            if state["completed"]:
                return "stop"
            action = state["recovery_action"]
            mapping = {
                "CONTINUE": "agent",
                "RETRY_MODIFIED": "retry_modified",
                "SWITCH_TOOL": "switch_tool",
                "REPLAN": "replan",
                "ASK_HUMAN": "ask_human",
                "STOP": "stop",
            }
            return mapping.get(action, "stop")

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("execute_tool", execute_tool_node)
        graph.add_node("features", features_node)
        graph.add_node("policy", policy_node)
        graph.add_node("retry_modified", retry_modified_node)
        graph.add_node("switch_tool", switch_tool_node)
        graph.add_node("replan", replan_node)
        graph.add_node("ask_human", ask_human_node)
        graph.add_node("stop", stop_node)

        graph.add_edge(START, "agent")
        graph.add_edge("agent", "execute_tool")
        graph.add_edge("execute_tool", "features")
        graph.add_edge("features", "policy")
        graph.add_conditional_edges(
            "policy",
            route_after_policy,
            {
                "agent": "agent",
                "retry_modified": "retry_modified",
                "switch_tool": "switch_tool",
                "replan": "replan",
                "ask_human": "ask_human",
                "stop": "stop",
            },
        )
        graph.add_edge("retry_modified", "agent")
        graph.add_edge("switch_tool", "agent")
        graph.add_edge("replan", "agent")
        graph.add_edge("ask_human", "agent")
        graph.add_edge("stop", END)

        app = graph.compile(checkpointer=MemorySaver())
        initial_state: AgentState = {
            "task_id": scenario.task_id,
            "task": scenario.task,
            "messages": [],
            "trajectory": [],
            "features": {},
            "recovery_action": "CONTINUE",
            "recovery_reason": "",
            "recovery_confidence": 1.0,
            "intervention_count": 0,
            "tool_call_count": 0,
            "tool_switch_count": 0,
            "current_tool": scenario.initial_tool,
            "current_args": dict(scenario.initial_arguments),
            "available_actions": list(scenario.available_actions),
            "max_budget": scenario.max_budget,
            "completed": False,
            "termination_reason": "",
            "human_approved": None,
        }

        config = {"configurable": {"thread_id": scenario.task_id}, "recursion_limit": scenario.max_budget * 8 + 10}
        app.invoke(initial_state, config=config)

        final_progress = sum(ev.progress_delta for ev in recorder.events)
        for out in outcomes:
            out.post_progress = final_progress
            out.progress_improved = (final_progress > out.pre_progress) or (out.action == "STOP")
            out.task_completed_after = recorder.trajectory.completed

        return SimulationResult(
            scenario=scenario,
            trajectory=recorder.trajectory,
            outcomes=outcomes,
            wasted_calls=stats["wasted_calls"],
            false_interventions=stats["false_interventions"],
            legitimate_opportunities=stats["legitimate_opportunities"],
        )
