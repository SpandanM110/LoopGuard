"""Abstract interface for LoopGuard recovery policies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, Trajectory


class RecoveryPolicy(ABC):
    """Base interface implemented by rule-based and learned recovery policies."""

    @abstractmethod
    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
        """Select a recovery action given task, trajectory, and extracted features."""
        raise NotImplementedError
