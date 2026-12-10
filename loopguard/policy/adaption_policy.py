"""Adaption LLM inference policy wrapper for LoopGuard."""

from __future__ import annotations

import json
from typing import Any

from dotenv import load_dotenv

from adaption import Adaption
from loopguard.policy.interface import RecoveryPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryDecision,
    Trajectory,
)

SYSTEM_PROMPT = (
    "You are LoopGuard, an adaptive runtime recovery policy for AI agents. "
    "Respond ONLY with a valid JSON object containing keys: "
    "action (one of available_actions), confidence (0.0 to 1.0), reason (string), evidence_steps (list of ints)."
)


class AdaptionLLMPolicy(RecoveryPolicy):
    """Recovery policy backed by an Adaption hosted/fine-tuned LLM with deterministic fallback."""

    def __init__(
        self,
        model: str = "gemma-4-26b-a4b-it",
        api_key: str | None = None,
        fallback_policy: RecoveryPolicy | None = None,
    ) -> None:
        load_dotenv()
        self.model = model
        self.fallback_policy: RecoveryPolicy = fallback_policy or RuleBasedPolicy()
        try:
            self.client: Any = Adaption(api_key=api_key) if api_key else Adaption()
        except Exception:
            self.client = None

    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
        if self.client is None:
            fb = self.fallback_policy.decide(task, trajectory, features, available_actions)
            return RecoveryDecision(
                action=fb.action,
                confidence=fb.confidence,
                reason=f"Hosted policy unavailable fallback: {fb.reason}",
                evidence_steps=fb.evidence_steps,
                suggested_arguments=fb.suggested_arguments,
                suggested_tool=fb.suggested_tool,
                policy_name=f"adaption:{self.model}",
                policy_version="hosted-fallback",
                fallback_used=True,
                constraints_checked=["hosted_policy_unavailable", "deterministic_fallback"],
            )

        recent_traj = [
            {
                "step": ev.step,
                "tool": ev.tool_name,
                "arguments": ev.arguments,
                "observation_summary": ev.observation_summary,
                "error": ev.error,
                "progress_delta": ev.progress_delta,
            }
            for ev in trajectory.events[-5:]
        ]
        user_payload = {
            "task": task,
            "trajectory": recent_traj,
            "features": features.model_dump(),
            "available_actions": available_actions,
        }

        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_PROMPT,
                input=json.dumps(user_payload),
            )
            raw_text = (response.output_text or "").strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`").removeprefix("json").strip()

            parsed: dict[str, Any] = json.loads(raw_text)
            return RecoveryDecision(
                action=parsed["action"],
                confidence=float(parsed.get("confidence", 0.85)),
                reason=str(parsed.get("reason", "Adaption policy decision")),
                evidence_steps=[int(s) for s in parsed.get("evidence_steps", [])],
                policy_name=f"adaption:{self.model}",
                policy_version="hosted-1.0",
                fallback_used=False,
                constraints_checked=["hosted_response_schema"],
            )
        except Exception as exc:
            fb = self.fallback_policy.decide(task, trajectory, features, available_actions)
            return RecoveryDecision(
                action=fb.action,
                confidence=fb.confidence,
                reason=f"Hosted policy error fallback ({exc}): {fb.reason}",
                evidence_steps=fb.evidence_steps,
                suggested_arguments=fb.suggested_arguments,
                suggested_tool=fb.suggested_tool,
                policy_name=f"adaption:{self.model}",
                policy_version="hosted-fallback",
                fallback_used=True,
                constraints_checked=["hosted_policy_error", "deterministic_fallback"],
            )
