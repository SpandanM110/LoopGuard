"""Adaption LLM inference policy wrapper for LoopGuard with explicit opt-in & outbound redaction."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

from adaption import Adaption
from loopguard.adapters.durable_checkpoint import redact_audit_payload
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

_ALLOWLISTED_TOKEN_KEYS = frozenset({"fencing_token", "token_count", "max_tokens"})
_EXTRA_SENSITIVE_KEYS = (
    "secret",
    "password",
    "passwd",
    "token",
    "api_key",
    "apikey",
    "auth",
    "credential",
    "cookie",
    "session",
    "private_key",
    "signature",
    "hmac",
    "bearer",
)
_EXTRA_TEXT_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}(?:\.[A-Za-z0-9._-]*)?"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)\b(x-api-key|x-operator-token|x-service-token|cookie|set-cookie)\s*[:=]\s*[^\s,;\"')\]}]+"), r"\1=[REDACTED]"),
)


def is_hosted_policy_enabled() -> bool:
    """Return True only when hosted inference is explicitly opted in via environment flag."""
    raw = os.getenv("LOOPGUARD_ALLOW_HOSTED_POLICY", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _scrub_text(value: str, *, max_len: int = 300) -> str:
    redacted = str(redact_audit_payload(value))
    for pat, repl in _EXTRA_TEXT_REDACTIONS:
        redacted = pat.sub(repl, redacted)
    if len(redacted) > max_len:
        return redacted[:max_len] + "...[truncated]"
    return redacted


def _sanitize_value(obj: Any, *, max_text_len: int = 300) -> Any:
    pre = redact_audit_payload(obj)
    if isinstance(pre, dict):
        sanitized: dict[str, Any] = {}
        for k, v in pre.items():
            key_str = str(k)
            key_low = key_str.lower()
            if key_low not in _ALLOWLISTED_TOKEN_KEYS and any(s in key_low for s in _EXTRA_SENSITIVE_KEYS):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = _sanitize_value(v, max_text_len=max_text_len)
        return sanitized
    if isinstance(pre, (list, tuple)):
        return [_sanitize_value(item, max_text_len=max_text_len) for item in pre]
    if isinstance(pre, str):
        return _scrub_text(pre, max_len=max_text_len)
    if isinstance(pre, (int, float, bool)) or pre is None:
        return pre
    return _scrub_text(str(pre), max_len=max_text_len)


def prepare_hosted_policy_payload(
    task: str,
    trajectory: Trajectory,
    features: ProgressFeatures,
    available_actions: list[RecoveryAction],
    *,
    max_steps: int = 5,
    max_text_len: int = 300,
) -> dict[str, Any]:
    """Build an allowlisted, credential-scrubbed payload for external hosted inference.

    Raw `trajectory.events[].observation` payloads and full trajectory objects are intentionally
    omitted; only bounded summaries, sanitized arguments, redacted error text, and numeric features
    are included.
    """
    recent_steps = [
        {
            "step": int(ev.step),
            "tool": _scrub_text(str(ev.tool_name), max_len=120),
            "arguments": _sanitize_value(dict(ev.arguments or {}), max_text_len=max_text_len),
            "observation_summary": _scrub_text(str(ev.observation_summary or ""), max_len=max_text_len),
            "error": _scrub_text(str(ev.error), max_len=max_text_len) if ev.error is not None else None,
            "progress_delta": float(ev.progress_delta),
        }
        for ev in trajectory.events[-max_steps:]
    ]
    safe_features = {
        "repeated_action_count": int(features.repeated_action_count),
        "same_tool_different_args_count": int(features.same_tool_different_args_count),
        "identical_argument_ratio": float(features.identical_argument_ratio),
        "unique_observation_count": int(features.unique_observation_count),
        "identical_observation_ratio": float(features.identical_observation_ratio),
        "progress_trend": float(features.progress_trend),
        "steps_since_progress": int(features.steps_since_progress),
        "consecutive_errors": int(features.consecutive_errors),
        "tool_switch_count": int(features.tool_switch_count),
        "intervention_count": int(features.intervention_count),
        "remaining_budget": int(features.remaining_budget),
        "task_completion_signal": bool(features.task_completion_signal),
        "last_tool_name": _scrub_text(str(features.last_tool_name or ""), max_len=120),
        "last_error": _scrub_text(str(features.last_error), max_len=max_text_len) if features.last_error else None,
        "last_risk_level": str(features.last_risk_level),
    }
    return {
        "task": _scrub_text(task, max_len=max_text_len),
        "recent_steps": recent_steps,
        "features": safe_features,
        "available_actions": [str(a) for a in available_actions],
    }


class AdaptionLLMPolicy(RecoveryPolicy):
    """Recovery policy backed by opt-in Adaption hosted inference with redacted payload & fallback."""

    def __init__(
        self,
        model: str = "gemma-4-26b-a4b-it",
        api_key: str | None = None,
        fallback_policy: RecoveryPolicy | None = None,
        allow_hosted_inference: bool | None = None,
    ) -> None:
        load_dotenv()
        self.model = model
        self.fallback_policy: RecoveryPolicy = fallback_policy or RuleBasedPolicy()
        self.allow_hosted_inference: bool = (
            bool(allow_hosted_inference) if allow_hosted_inference is not None else is_hosted_policy_enabled()
        )
        if not self.allow_hosted_inference:
            self.client: Any = None
            return
        try:
            self.client = Adaption(api_key=api_key) if api_key else Adaption()
        except Exception:
            self.client = None

    def _fallback_decision(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
        *,
        reason_prefix: str,
        constraints: list[str],
    ) -> RecoveryDecision:
        fb = self.fallback_policy.decide(task, trajectory, features, available_actions)
        return RecoveryDecision(
            action=fb.action,
            confidence=fb.confidence,
            reason=f"{reason_prefix}: {fb.reason}",
            evidence_steps=fb.evidence_steps,
            suggested_arguments=fb.suggested_arguments,
            suggested_tool=fb.suggested_tool,
            policy_name=f"adaption:{self.model}",
            policy_version="hosted-fallback",
            fallback_used=True,
            constraints_checked=constraints,
        )

    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
        if not self.allow_hosted_inference:
            return self._fallback_decision(
                task,
                trajectory,
                features,
                available_actions,
                reason_prefix="Hosted policy disabled fallback",
                constraints=["hosted_policy_disabled", "hosted_policy_unavailable", "deterministic_fallback"],
            )
        if self.client is None:
            return self._fallback_decision(
                task,
                trajectory,
                features,
                available_actions,
                reason_prefix="Hosted policy unavailable fallback",
                constraints=["hosted_policy_unavailable", "deterministic_fallback"],
            )

        try:
            outbound_payload = prepare_hosted_policy_payload(
                task, trajectory, features, available_actions
            )
            serialized_payload = json.dumps(outbound_payload)
        except Exception:
            return self._fallback_decision(
                task,
                trajectory,
                features,
                available_actions,
                reason_prefix="Hosted policy payload sanitization fallback",
                constraints=["hosted_payload_preparation_error", "deterministic_fallback"],
            )

        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_PROMPT,
                input=serialized_payload,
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
                constraints_checked=["hosted_response_schema", "hosted_payload_redacted"],
            )
        except Exception as exc:
            # Never propagate raw exception strings because provider SDK errors may echo request/auth details.
            return self._fallback_decision(
                task,
                trajectory,
                features,
                available_actions,
                reason_prefix=f"Hosted policy error fallback ({type(exc).__name__})",
                constraints=["hosted_policy_error", "deterministic_fallback"],
            )
