"""
Recovery strategies for handling failures.

This module provides mechanisms for recovering from
failures during agent execution.

Recovery strategies include:
- Retry logic with exponential backoff
- State rollback on failure
- Alternative action selection
- Graceful degradation
"""

from typing import Any, Dict, List, Optional, Callable
from abc import ABC, abstractmethod

from agent_sdk.core.state import AgentState
from agent_sdk.core.memory import Memory
from agent_sdk.core.action import Action
from agent_sdk.core.exceptions import ExecutionError, PlanningError
from agent_sdk.runtime.context import RunContext, ExecutionStep


class RecoveryStrategy(ABC):
    """
    Abstract base class for recovery strategies.
    
    Recovery strategies determine how to handle
    failures during agent execution.
    """
    
    @abstractmethod
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """
        Check if this strategy can recover from the error.
        
        Args:
            error: The error that occurred
            context: Current run context
            
        Returns:
            True if this strategy can handle the error
        """
        pass
    
    @abstractmethod
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """
        Attempt to recover from the error.
        
        Args:
            error: The error that occurred
            context: Current run context
            
        Returns:
            Dictionary with recovery actions, or None if recovery failed
        """
        pass


class RetryRecovery(RecoveryStrategy):
    """
    Recovery strategy that retries the failed action.
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        base_delay: float = 1.0
    ):
        """
        Initialize retry recovery.
        
        Args:
            max_retries: Maximum number of retry attempts
            backoff_factor: Multiplier for backoff delay
            base_delay: Base delay in seconds
        """
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.base_delay = base_delay
        self._retry_counts: Dict[str, int] = {}
    
    def _get_retry_key(self, step: ExecutionStep) -> str:
        """Get unique key for tracking retries."""
        return f"{step.step_number}_{step.action.spec.name if step.action else 'none'}"
    
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """Check if we can retry."""
        last_step = context.get_last_step()
        if not last_step:
            return False
        
        retry_key = self._get_retry_key(last_step)
        retry_count = self._retry_counts.get(retry_key, 0)
        
        return retry_count < self.max_retries
    
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """Retry the failed action."""
        last_step = context.get_last_step()
        if not last_step or not last_step.action:
            return None
        
        retry_key = self._get_retry_key(last_step)
        self._retry_counts[retry_key] = self._retry_counts.get(retry_key, 0) + 1
        
        retry_count = self._retry_counts[retry_key]
        delay = self.base_delay * (self.backoff_factor ** (retry_count - 1))
        
        return {
            "action": "retry",
            "delay": delay,
            "retry_count": retry_count,
            "reasoning": f"Retrying action (attempt {retry_count}/{self.max_retries})"
        }


class RollbackRecovery(RecoveryStrategy):
    """
    Recovery strategy that rolls back to a previous state.
    """
    
    def __init__(self, rollback_steps: int = 1):
        """
        Initialize rollback recovery.
        
        Args:
            rollback_steps: Number of steps to roll back
        """
        self.rollback_steps = rollback_steps
    
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """Check if we can roll back."""
        return context.get_history_size() >= self.rollback_steps
    
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """Roll back to previous state."""
        history_size = context.get_history_size()
        if history_size < self.rollback_steps:
            return None

        # Index of the first step that will be removed.
        target_index = history_size - self.rollback_steps
        target_step = context.execution_history[target_index]
        
        # Roll back memory using snapshot (P0-1 fix)
        if target_step.memory_snapshot is not None:
            # Restore memory from snapshot (complete state before that step)
            context.memory.restore(target_step.memory_snapshot)
        else:
            # Fallback: if no snapshot, clear and only restore action_outputs
            # This is less ideal but maintains backward compatibility
            import logging
            logger = logging.getLogger("agent_sdk.recovery")
            logger.warning(
                f"No memory snapshot available for step {target_step.step_number}. "
                f"Falling back to partial restore (action_outputs only). "
                f"This may cause data loss."
            )
            context.memory.clear()
            context.memory.update(target_step.action_outputs)

        # Keep the first `target_index` steps and restore state via RunContext API.
        context.truncate_history(keep_count=target_index)
        
        return {
            "action": "rollback",
            "rolled_back_steps": self.rollback_steps,
            "reasoning": f"Rolled back {self.rollback_steps} steps to {context.state.name}",
            "memory_restored": target_step.memory_snapshot is not None
        }


class AlternativeActionRecovery(RecoveryStrategy):
    """
    Recovery strategy that tries an alternative action.
    """
    
    def __init__(
        self,
        alternative_actions: List[Action],
        state_mapping: Optional[Dict[AgentState, List[Action]]] = None
    ):
        """
        Initialize alternative action recovery.
        
        Args:
            alternative_actions: List of alternative actions to try
            state_mapping: Optional mapping from states to specific alternatives
        """
        self.alternative_actions = alternative_actions
        self.state_mapping = state_mapping or {}
    
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """Check if alternatives are available."""
        alternatives = self._get_alternatives(context.state)
        return len(alternatives) > 0
    
    def _get_alternatives(self, state: AgentState) -> List[Action]:
        """Get alternative actions for a state."""
        if state in self.state_mapping:
            return self.state_mapping[state]
        return self.alternative_actions
    
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """Try an alternative action."""
        alternatives = self._get_alternatives(context.state)
        
        if not alternatives:
            return None
        
        # Return the first alternative
        alternative = alternatives[0]
        
        return {
            "action": "alternative",
            "alternative_action": alternative,
            "reasoning": f"Trying alternative action: {alternative.spec.name}"
        }


class GracefulDegradationRecovery(RecoveryStrategy):
    """
    Recovery strategy that degrades functionality gracefully.
    """
    
    def __init__(
        self,
        degradation_actions: Dict[str, Action],
        fallback_state: Optional[AgentState] = None
    ):
        """
        Initialize graceful degradation recovery.
        
        Args:
            degradation_actions: Mapping from action names to degraded alternatives
            fallback_state: Optional state to transition to after degradation
        """
        self.degradation_actions = degradation_actions
        self.fallback_state = fallback_state
    
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """Check if degradation is possible."""
        last_step = context.get_last_step()
        if not last_step or not last_step.action:
            return False
        
        return last_step.action.spec.name in self.degradation_actions
    
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """Degrade functionality."""
        last_step = context.get_last_step()
        if not last_step or not last_step.action:
            return None
        
        degraded_action = self.degradation_actions[last_step.action.spec.name]
        
        result = {
            "action": "degrade",
            "degraded_action": degraded_action,
            "reasoning": f"Degrading to {degraded_action.spec.name}"
        }
        
        if self.fallback_state:
            result["next_state"] = self.fallback_state
        
        return result


class CompositeRecovery(RecoveryStrategy):
    """
    Recovery strategy that tries multiple strategies in sequence.
    """
    
    def __init__(self, strategies: List[RecoveryStrategy]):
        """
        Initialize composite recovery.
        
        Args:
            strategies: List of recovery strategies to try in order
        """
        self.strategies = strategies
    
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """Check if any strategy can recover."""
        return any(
            strategy.can_recover(error, context)
            for strategy in self.strategies
        )
    
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """Try strategies in sequence."""
        for strategy in self.strategies:
            if strategy.can_recover(error, context):
                result = strategy.recover(error, context)
                if result:
                    return result
        
        return None


class CustomRecovery(RecoveryStrategy):
    """
    Recovery strategy using custom functions.
    """
    
    def __init__(
        self,
        can_recover_func: Optional[Callable[[Exception, RunContext], bool]] = None,
        recover_func: Optional[Callable[[Exception, RunContext], Optional[Dict[str, Any]]]] = None
    ):
        """
        Initialize custom recovery.
        
        Args:
            can_recover_func: Function to check if recovery is possible
            recover_func: Function to perform recovery
        """
        self.can_recover_func = can_recover_func
        self.recover_func = recover_func
    
    def can_recover(
        self,
        error: Exception,
        context: RunContext
    ) -> bool:
        """Check using custom function."""
        if self.can_recover_func:
            return self.can_recover_func(error, context)
        return False
    
    def recover(
        self,
        error: Exception,
        context: RunContext
    ) -> Optional[Dict[str, Any]]:
        """Recover using custom function."""
        if self.recover_func:
            return self.recover_func(error, context)
        return None
