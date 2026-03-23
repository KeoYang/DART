"""
Decision contract that centralizes startup binding and planning calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List

from .action import ActionSpec
from .memory import Memory
from .planner import PlannerEngine, PlanningResult
from .state import AgentState


class DecisionContract(ABC):
    """Unified decision contract for Agent startup and planning."""

    @abstractmethod
    def bind_actions(self, action_specs: List[ActionSpec]) -> None:
        pass

    @abstractmethod
    def bind_states(self, state_enum: type[AgentState]) -> None:
        pass

    @abstractmethod
    def validate_startup(self) -> None:
        pass

    @abstractmethod
    def plan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        pass

    @abstractmethod
    async def aplan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        pass


class PlannerDecisionContract(DecisionContract):
    """Production decision contract backed by PlannerEngine + LLM bindings."""

    def __init__(self, planner: PlannerEngine, llm: Any):
        self._planner = planner
        self._llm = llm
        self._bound_actions = False
        self._bound_states = False
        self._action_specs: List[ActionSpec] = []

    def bind_actions(self, action_specs: List[ActionSpec]) -> None:
        self._action_specs = list(action_specs)
        self._llm.register_actions(action_specs)
        self._bound_actions = True

    def bind_states(self, state_enum: type[AgentState]) -> None:
        if not issubclass(state_enum, AgentState):
            raise TypeError(
                "initial_state must be an AgentState enum member. "
                f"Got: {state_enum}"
            )
        self._llm.register_states(state_enum)
        self._bound_states = True

    def validate_startup(self) -> None:
        if not self._bound_actions:
            raise RuntimeError("Decision startup check failed: actions are not bound.")
        if not self._bound_states:
            raise RuntimeError("Decision startup check failed: states are not bound.")
        if getattr(self._llm, "_state_enum", None) is None:
            raise RuntimeError(
                "Decision startup check failed: LLM state registration is incomplete."
            )
        router = self._planner.deterministic_router
        if router is not None:
            if not router.has_transition_guard():
                raise RuntimeError(
                    "Decision startup check failed: DeterministicRouter is missing "
                    "TransitionGuard prevalidation binding."
                )
            validation = router.validate_rules(self._action_specs)
            if not validation.is_valid:
                raise RuntimeError(
                    "Decision startup check failed: DeterministicRouter rule validation "
                    f"has errors: {validation.errors}"
                )

    def plan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        return self._planner.plan(
            current_state=current_state,
            memory=memory,
            available_actions=available_actions
        )

    async def aplan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        return await self._planner.aplan(
            current_state=current_state,
            memory=memory,
            available_actions=available_actions
        )
