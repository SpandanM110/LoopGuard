"""Scenario-agnostic LangGraph StateGraph integration for LoopGuard."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from loopguard.controller.recovery import SafetyController
from loopguard.controller.validator import SafetyConfig
from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.progress import DeterministicProgressEvaluator, ProgressEvaluator
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryOutcome,
    ToolRiskLevel,
    Trajectory,
)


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
    suggested_arguments: dict[str, Any] | None
    suggested_tool: str | None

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


class GenericRunResult:
    """Scenario-agnostic execution result returned by LoopGuardLangGraphRunner.run()."""

    def __init__(
        self,
        trajectory: Trajectory,
        outcomes: list[RecoveryOutcome],
        wasted_calls: int,
        audit_log: list[dict[str, Any]],
    ) -> None:
        self.trajectory = trajectory
        self.outcomes = outcomes
        self.wasted_calls = wasted_calls
        self.audit_log = audit_log


class LoopGuardLangGraphRunner:
    """Scenario-agnostic LangGraph runtime wrapper protecting any agent and tool executor."""

    def __init__(
        self,
        policy: RecoveryPolicy | None = None,
        safety_config: SafetyConfig | None = None,
        progress_evaluator: ProgressEvaluator | None = None,
        approved_tools: set[str] | None = None,
        tool_risk_levels: dict[str, ToolRiskLevel] | None = None,
        use_human_interrupt: bool = True,
    ) -> None:
        self.policy = policy
        self.safety_config = safety_config or SafetyConfig()
        self.progress_evaluator = progress_evaluator or DeterministicProgressEvaluator()
        self.approved_tools = approved_tools
        self.tool_risk_levels = tool_risk_levels or {
            "execute_sensitive_action": "destructive",
            "unstable_api": "medium",
            "alternative_search": "medium",
            "batch_export_api": "medium",
            "telemetry_stream_api": "medium",
            "backup_warehouse_api": "medium",
        }
        self.use_human_interrupt = use_human_interrupt
        self.feature_extractor = FeatureExtractor()

    def run(
        self,
        task_id: str,
        task: str,
        agent: Any,
        tool_executor: Callable[[str, dict[str, Any]], Any],
        initial_tool: str,
        initial_args: dict[str, Any],
        available_actions: list[RecoveryAction],
        max_budget: int = 20,
    ) -> GenericRunResult:
        """Protect an arbitrary agent + tool_executor inside an explicit LangGraph StateGraph."""
        recorder = TrajectoryRecorder(task_id=task_id, task=task, max_budget=max_budget)
        controller = SafetyController(
            config=self.safety_config,
            approved_tools=self.approved_tools,
            tool_risk_levels=self.tool_risk_levels,
        )
        outcomes: list[RecoveryOutcome] = []
        eval_state: dict[str, Any] = {"seen_ids": set(), "seen_semantic_keys": set()}
        stats = {"wasted_calls": 0}

        def agent_node(state: AgentState) -> dict[str, Any]:
            tool_name, args = agent.next_call(dict(state))
            return {
                "current_tool": tool_name,
                "current_args": args,
                "messages": [{"role": "agent", "tool": tool_name, "args": args}],
            }

        def execute_tool_node(state: AgentState) -> dict[str, Any]:
            tool_name = state["current_tool"]
            args = dict(state["current_args"])
            pre_risk = controller.get_tool_risk(tool_name)

            # P0: Enforce authorization and duplicate-side-effect checks BEFORE calling tool_executor
            if not controller.is_tool_authorized(tool_name):
                recorder.mark_terminated(f"blocked_unauthorized_tool: {tool_name}", completed=False)
                return {
                    "completed": False,
                    "recovery_action": "STOP",
                    "termination_reason": f"blocked_unauthorized_tool: {tool_name}",
                    "messages": [{"role": "system", "content": f"Blocked unauthorized tool: {tool_name}"}],
                }

            if not controller.can_execute_tool(tool_name, args, pre_risk):
                recorder.mark_terminated("blocked_duplicate_side_effect", completed=False)
                return {
                    "completed": False,
                    "recovery_action": "STOP",
                    "termination_reason": "blocked_duplicate_side_effect",
                    "messages": [{"role": "system", "content": "Blocked duplicate side-effecting call"}],
                }

            raw_res = tool_executor(tool_name, args)

            # Support either ToolExecutionResult objects or plain dicts
            if isinstance(raw_res, dict):
                obs = raw_res.get("observation")
                obs_summary = str(raw_res.get("observation_summary", ""))
                err = raw_res.get("error")
                risk: ToolRiskLevel = raw_res.get("risk_level", pre_risk)
                res_dict = raw_res
            else:
                obs = raw_res.observation
                obs_summary = raw_res.observation_summary
                err = raw_res.error
                risk = raw_res.risk_level
                res_dict = {
                    "observation": obs,
                    "observation_summary": obs_summary,
                    "error": err,
                    "progress_delta": raw_res.progress_delta,
                    "task_completed": raw_res.task_completed,
                    "state_changed": getattr(raw_res, "state_changed", False),
                }

            controller.record_tool_outcome(tool_name, args, risk, err)

            evidence = self.progress_evaluator.evaluate(
                task=state["task"],
                previous_state=eval_state,
                tool_result=res_dict,
            )
            # Update evaluator state from observed items
            if isinstance(obs, dict):
                for key in ("records", "results"):
                    for item in obs.get(key, []) or []:
                        if isinstance(item, dict):
                            item_id = str(item.get("id") or item.get("doc_id") or "")
                            if item_id and not item_id.startswith(("stub_", "stale_")):
                                eval_state["seen_ids"].add(item_id)
                if obs.get("processed") and obs.get("item_id"):
                    eval_state["seen_ids"].add(str(obs["item_id"]))
                if hasattr(self.progress_evaluator, "_semantic_signature"):
                    eval_state["seen_semantic_keys"].add(
                        self.progress_evaluator._semantic_signature(obs)
                    )

            if err is not None or (evidence.progress_delta <= 0.0 and not evidence.state_changed):
                stats["wasted_calls"] += 1

            event = recorder.record_step(
                tool_name=tool_name,
                arguments=args,
                observation=obs,
                observation_summary=obs_summary,
                error=err,
                progress_delta=evidence.progress_delta,
                task_completed=evidence.goal_completed,
                graph_node="execute_tool",
                risk_level=risk,
            )

            return {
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
            if state["termination_reason"].startswith("blocked_"):
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": state["termination_reason"],
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                }

            if state["completed"]:
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": "Task completed",
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                }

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
                pre_progress = sum(ev.progress_delta for ev in recorder.events)
                outcomes.append(
                    RecoveryOutcome(
                        task_id=task_id,
                        step=len(recorder.events),
                        action=decision.action,
                        pre_progress=pre_progress,
                        post_progress=pre_progress,
                        progress_improved=False,
                        safe_termination=(decision.action == "STOP"),
                        task_completed_after=False,
                        notes=decision.reason,
                    )
                )

            return {
                "recovery_action": decision.action,
                "recovery_reason": decision.reason,
                "recovery_confidence": decision.confidence,
                "suggested_arguments": decision.suggested_arguments,
                "suggested_tool": decision.suggested_tool,
                "intervention_count": state["intervention_count"] + (0 if decision.action == "CONTINUE" else 1),
            }

        def retry_modified_node(state: AgentState) -> dict[str, Any]:
            agent.apply_recovery(
                "RETRY_MODIFIED",
                suggested_args=state.get("suggested_arguments"),
            )
            return {}

        def switch_tool_node(state: AgentState) -> dict[str, Any]:
            agent.apply_recovery(
                "SWITCH_TOOL",
                suggested_args=state.get("suggested_arguments"),
                suggested_tool=state.get("suggested_tool"),
            )
            return {"tool_switch_count": state["tool_switch_count"] + 1}

        def replan_node(state: AgentState) -> dict[str, Any]:
            agent.apply_recovery(
                "REPLAN",
                suggested_args=state.get("suggested_arguments"),
                suggested_tool=state.get("suggested_tool"),
            )
            return {}

        def ask_human_node(state: AgentState) -> dict[str, Any]:
            if self.use_human_interrupt:
                approved = interrupt({"task": state["task"], "tool": state["current_tool"], "args": state["current_args"]})
            else:
                approved = True
            if approved:
                agent.apply_recovery("ASK_HUMAN")
            return {"human_approved": bool(approved)}

        def stop_node(state: AgentState) -> dict[str, Any]:
            if not state["completed"] and not recorder.trajectory.termination_reason:
                recorder.mark_terminated(state["recovery_reason"] or "stopped", completed=False)
            return {"termination_reason": recorder.trajectory.termination_reason or "stopped"}

        def route_after_policy(state: AgentState) -> str:
            if state["completed"]:
                return "stop"
            mapping = {
                "CONTINUE": "agent",
                "RETRY_MODIFIED": "retry_modified",
                "SWITCH_TOOL": "switch_tool",
                "REPLAN": "replan",
                "ASK_HUMAN": "ask_human",
                "STOP": "stop",
            }
            return mapping.get(state["recovery_action"], "stop")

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
            "task_id": task_id,
            "task": task,
            "messages": [],
            "trajectory": [],
            "features": {},
            "recovery_action": "CONTINUE",
            "recovery_reason": "",
            "recovery_confidence": 1.0,
            "suggested_arguments": None,
            "suggested_tool": None,
            "intervention_count": 0,
            "tool_call_count": 0,
            "tool_switch_count": 0,
            "current_tool": initial_tool,
            "current_args": dict(initial_args),
            "available_actions": list(available_actions),
            "max_budget": max_budget,
            "completed": False,
            "termination_reason": "",
            "human_approved": None,
        }

        config = {"configurable": {"thread_id": task_id}, "recursion_limit": max_budget * 8 + 10}
        app.invoke(initial_state, config=config)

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

        return GenericRunResult(
            trajectory=recorder.trajectory,
            outcomes=outcomes,
            wasted_calls=stats["wasted_calls"],
            audit_log=controller.audit_log,
        )

    def run_scenario(self, scenario: Any) -> Any:
        """Convenience bridge for running a ScenarioSpec via ScriptedScenarioAgent."""
        from simulator.agents import ScriptedScenarioAgent
        from simulator.environment import SimulationResult
        from simulator.tools import MockToolSuite

        tools = MockToolSuite(scenario.tool_config)
        agent = ScriptedScenarioAgent(scenario)
        prev_interrupt = self.use_human_interrupt
        self.use_human_interrupt = False  # Simulation mode auto-approves ASK_HUMAN
        try:
            generic = self.run(
                task_id=scenario.task_id,
                task=scenario.task,
                agent=agent,
                tool_executor=tools.execute,
                initial_tool=scenario.initial_tool,
                initial_args=scenario.initial_arguments,
                available_actions=list(scenario.available_actions),
                max_budget=scenario.max_budget,
            )
        finally:
            self.use_human_interrupt = prev_interrupt
        generic.trajectory.scenario_family = scenario.scenario_family
        generic.trajectory.split_group = f"seed_{scenario.seed:03d}"

        legit_opps = len(generic.trajectory.events) if scenario.is_legitimate_repetition else 0
        false_ints = len(generic.outcomes) if scenario.is_legitimate_repetition else 0

        return SimulationResult(
            scenario=scenario,
            trajectory=generic.trajectory,
            outcomes=generic.outcomes,
            wasted_calls=generic.wasted_calls,
            false_interventions=false_ints,
            legitimate_opportunities=legit_opps,
        )
