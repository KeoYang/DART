"""
Fallback policies for handling planning failures.

This module provides policies that determine what to do
when the planner fails or produces invalid results.

Fallback policies are important for:
- Handling LLM failures gracefully
- Recovering from invalid state transitions
- Providing backup decision logic
- Ensuring system robustness
"""

from typing import Any, Dict, List, Optional, Callable, TYPE_CHECKING
from abc import ABC, abstractmethod

from agent_sdk.core.action import Action, ActionSpec
from agent_sdk.core.state import AgentState

if TYPE_CHECKING:
    from agent_sdk.core.planner import PlanningResult


class FallbackPolicy(ABC):
    """
    Abstract base class for fallback policies.
    
    Fallback policies determine what to do when
    the planner fails or produces invalid results.
    """
    
    @abstractmethod
    def on_planning_failure(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """
        Handle a planning failure.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            available_actions: List of available actions
            error_message: Error message from the failure
            
        Returns:
            Fallback planning result, or None to re-raise the error
        """
        pass
    
    @abstractmethod
    def on_invalid_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """
        Handle an invalid state transition.
        
        Args:
            current_state: Current FSM state
            next_state: The invalid next state that was proposed
            memory: Current memory state
            error_message: Error message from the validation failure
            
        Returns:
            Fallback planning result, or None to re-raise the error
        """
        pass


class StopOnFailureFallback(FallbackPolicy):
    """
    Fallback that stops execution on any failure.
    """
    
    def __init__(self, stop_state: AgentState):
        """
        Initialize the stop fallback.
        
        Args:
            stop_state: The state to transition to when stopping
        """
        self.stop_state = stop_state
    
    def on_planning_failure(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Stop execution on planning failure."""
        from agent_sdk.core.planner import PlanningResult
        
        return PlanningResult(
            action=None,
            next_state=self.stop_state,
            reasoning=f"Stopping due to planning failure: {error_message}",
            metadata={"fallback_reason": "planning_failure", "error": error_message}
        )
    
    def on_invalid_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Stop execution on invalid transition."""
        from agent_sdk.core.planner import PlanningResult
        
        return PlanningResult(
            action=None,
            next_state=self.stop_state,
            reasoning=f"Stopping due to invalid transition: {error_message}",
            metadata={"fallback_reason": "invalid_transition", "error": error_message}
        )


class DefaultActionFallback(FallbackPolicy):
    """
    Fallback that executes a default action on failure.
    """
    
    def __init__(
        self,
        default_action: Action,
        default_state: AgentState
    ):
        """
        Initialize the default action fallback.
        
        Args:
            default_action: The action to execute as fallback
            default_state: The state to transition to after the action
        """
        self.default_action = default_action
        self.default_state = default_state
    
    def on_planning_failure(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Execute default action on planning failure."""
        from agent_sdk.core.planner import PlanningResult
        
        return PlanningResult(
            action=self.default_action,
            next_state=self.default_state,
            reasoning=f"Fallback to {self.default_action.spec.name} due to planning failure: {error_message}",
            metadata={
                "fallback_reason": "planning_failure",
                "error": error_message,
                "fallback_action": self.default_action.spec.name
            }
        )
    
    def on_invalid_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Execute default action on invalid transition."""
        from agent_sdk.core.planner import PlanningResult
        
        return PlanningResult(
            action=self.default_action,
            next_state=self.default_state,
            reasoning=f"Fallback to {self.default_action.spec.name} due to invalid transition: {error_message}",
            metadata={
                "fallback_reason": "invalid_transition",
                "error": error_message,
                "fallback_action": self.default_action.spec.name
            }
        )


class RetryWithBackoffFallback(FallbackPolicy):
    """
    Fallback that retries with exponential backoff.
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 10.0
    ):
        """
        Initialize the retry fallback.
        
        Args:
            max_retries: Maximum number of retry attempts
            base_delay: Base delay in seconds
            max_delay: Maximum delay in seconds
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._retry_counts: Dict[str, int] = {}
    
    def _get_retry_key(
        self,
        current_state: AgentState,
        failure_type: str
    ) -> str:
        """Get a unique key for tracking retries."""
        return f"{current_state.name}_{failure_type}"
    
    def _get_delay(self, retry_count: int) -> float:
        """Calculate delay with exponential backoff."""
        delay = self.base_delay * (2 ** retry_count)
        return min(delay, self.max_delay)
    
    def on_planning_failure(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Retry planning with backoff."""
        from agent_sdk.core.planner import PlanningResult
        
        key = self._get_retry_key(current_state, "planning")
        retry_count = self._retry_counts.get(key, 0)
        
        if retry_count < self.max_retries:
            self._retry_counts[key] = retry_count + 1
            delay = self._get_delay(retry_count)
            
            # Return a special result that indicates retry
            # The actual retry will be handled by the planner
            return PlanningResult(
                action=None,
                next_state=current_state,  # Stay in current state
                reasoning=f"Retry planning (attempt {retry_count + 1}/{self.max_retries}) after {delay}s delay",
                metadata={
                    "fallback_reason": "planning_failure_retry",
                    "retry_count": retry_count + 1,
                    "delay": delay
                }
            )
        
        # Exceeded max retries, reset counter and return None to fail
        if key in self._retry_counts:
            del self._retry_counts[key]
        return None
    
    def on_invalid_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Retry planning with backoff on invalid transition."""
        # Use same logic as planning failure
        return self.on_planning_failure(
            current_state,
            memory,
            [],
            error_message
        )


class StateSpecificFallback(FallbackPolicy):
    """
    Fallback that uses different strategies for different states.
    """
    
    def __init__(
        self,
        state_fallbacks: Dict[AgentState, FallbackPolicy],
        default_fallback: Optional[FallbackPolicy] = None
    ):
        """
        Initialize the state-specific fallback.
        
        Args:
            state_fallbacks: Mapping from state to fallback policy
            default_fallback: Default fallback if state not found
        """
        self.state_fallbacks = state_fallbacks
        self.default_fallback = default_fallback
    
    def _get_fallback(self, current_state: AgentState) -> Optional[FallbackPolicy]:
        """Get the appropriate fallback for the current state."""
        return self.state_fallbacks.get(current_state, self.default_fallback)
    
    def on_planning_failure(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Use state-specific fallback for planning failure."""
        fallback = self._get_fallback(current_state)
        if fallback:
            return fallback.on_planning_failure(
                current_state,
                memory,
                available_actions,
                error_message
            )
        return None
    
    def on_invalid_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Use state-specific fallback for invalid transition."""
        fallback = self._get_fallback(current_state)
        if fallback:
            return fallback.on_invalid_transition(
                current_state,
                next_state,
                memory,
                error_message
            )
        return None


class CustomFallback(FallbackPolicy):
    """
    Fallback that uses custom functions.
    """
    
    def __init__(
        self,
        planning_failure_handler: Optional[Callable] = None,
        invalid_transition_handler: Optional[Callable] = None
    ):
        """
        Initialize the custom fallback.
        
        Args:
            planning_failure_handler: Function to handle planning failures
            invalid_transition_handler: Function to handle invalid transitions
        """
        self.planning_failure_handler = planning_failure_handler
        self.invalid_transition_handler = invalid_transition_handler
    
    def on_planning_failure(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Use custom handler for planning failure."""
        if self.planning_failure_handler:
            return self.planning_failure_handler(
                current_state,
                memory,
                available_actions,
                error_message
            )
        return None
    
    def on_invalid_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any],
        error_message: str
    ) -> Optional["PlanningResult"]:
        """Use custom handler for invalid transition."""
        if self.invalid_transition_handler:
            return self.invalid_transition_handler(
                current_state,
                next_state,
                memory,
                error_message
            )
        return None