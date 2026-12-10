"""Adaption LLM inference policy wrapper for LoopGuard."""

from __future__ import annotations

import json
from typing import Any

from dotenv import load_dotenv

from adaption import Adaption
from loopguard.policy.interface import RecoveryPolicy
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
    """Recovery policy backed by an Adaption hosted/fine-tuned LLM."""

    def __init__(self, model: str = "gemma-4-26b-a4b-it", api_key: str | None = None) -> None:
        load_dotenv()
        self.model = model
        self.client = Adaption(api_key=api_key) if api_key else Adaption()

    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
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
        )
