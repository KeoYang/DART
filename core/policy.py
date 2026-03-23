"""
Planning policies and fallback strategies.

This module defines optional policy hooks that can influence
or override planner behavior under special conditions.

Common use cases:
- Fallback actions when LLM output is invalid.
- Retry or recovery strategies.
- Safety or business rules enforcement.

Policies are:
- Deterministic.
- Executed outside the LLM.
- Applied only when necessary.

Example scenarios:
- Illegal state transition detected.
- No valid actions available.
- Repeated planner failures.
"""

from typing import Any, Dict, List, Optional, Callable
from abc import ABC, abstractmethod

from .action import Action
from .state import AgentState
from .planner import PlanningResult


class BasePolicy(ABC):
    """
    Abstract base class for policies.
    
    Policies provide deterministic decision-making logic
    that can override or supplement LLM-based planning.
    """
    
    @abstractmethod
    def apply(
        self,
        context: Dict[str, Any]
    ) -> Optional[PlanningResult]:
        """
        Apply the policy to the given context.
        
        Args:
            context: Current planning context
            
        Returns:
            PlanningResult if policy applies, None otherwise
        """
        pass


class RetryPolicy(BasePolicy):
    """
    Policy that retries the same action up to a maximum number of times.
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 0.0
    ):
        """
        Initialize the retry policy.
        
        Args:
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
        """
        self.max_retries = max_retries
        self.retry_delay = retry_delay
    
    def apply(self, context: Dict[str, Any]) -> Optional[PlanningResult]:
        """
        Apply retry policy if within retry limit.
        
        Args:
            context: Current planning context
            
        Returns:
            Original planning result if within retry limit, None otherwise
        """
        retry_count = context.get("retry_count", 0)
        
        if retry_count < self.max_retries:
            original_result = context.get("original_result")
            if original_result:
                # Increment retry count in metadata
                metadata = original_result.metadata.copy()
                metadata["retry_count"] = retry_count + 1
                
                return PlanningResult(
                    action=original_result.action,
                    next_state=original_result.next_state,
                    reasoning=f"Retry attempt {retry_count + 1}/{self.max_retries}",
                    metadata=metadata
                )
        
        return None


class StopPolicy(BasePolicy):
    """
    Policy that stops execution when no valid actions are available.
    """
    
    def __init__(self, stop_state: AgentState):
        """
        Initialize the stop policy.
        
        Args:
            stop_state: The state to transition to when stopping
        """
        self.stop_state = stop_state
    
    def apply(self, context: Dict[str, Any]) -> Optional[PlanningResult]:
        """
        Apply stop policy when no actions available.
        
        Args:
            context: Current planning context
            
        Returns:
            PlanningResult with stop action if no actions available
        """
        available_actions = context.get("available_actions", [])
        
        if not available_actions:
            return PlanningResult(
                action=None,
                next_state=self.stop_state,
                reasoning="No available actions, stopping execution",
                metadata={"stop_reason": "no_available_actions"}
            )
        
        return None


class FallbackActionPolicy(BasePolicy):
    """
    Policy that provides a fallback action when planning fails.
    """
    
    def __init__(
        self,
        fallback_action: Action,
        fallback_state: AgentState
    ):
        """
        Initialize the fallback action policy.
        
        Args:
            fallback_action: The action to use as fallback
            fallback_state: The state to transition to after fallback
        """
        self.fallback_action = fallback_action
        self.fallback_state = fallback_state
    
    def apply(self, context: Dict[str, Any]) -> Optional[PlanningResult]:
        """
        Apply fallback action policy on planning failure.
        
        Args:
            context: Current planning context
            
        Returns:
            PlanningResult with fallback action if planning failed
        """
        planning_failed = context.get("planning_failed", False)
        
        if planning_failed:
            return PlanningResult(
                action=self.fallback_action,
                next_state=self.fallback_state,
                reasoning=f"Fallback to {self.fallback_action.spec.name}",
                metadata={"fallback_reason": "planning_failed"}
            )
        
        return None


class ChainPolicy(BasePolicy):
    """
    Policy that chains multiple policies together.
    
    Policies are applied in order, and the first non-None result is returned.
    """
    
    def __init__(self, policies: List[BasePolicy]):
        """
        Initialize the chain policy.
        
        Args:
            policies: List of policies to apply in order
        """
        self.policies = policies
    
    def apply(self, context: Dict[str, Any]) -> Optional[PlanningResult]:
        """
        Apply policies in chain until one returns a result.
        
        Args:
            context: Current planning context
            
        Returns:
            First non-None PlanningResult from the chain
        """
        for policy in self.policies:
            result = policy.apply(context)
            if result is not None:
                return result
        
        return None


class ConditionalPolicy(BasePolicy):
    """
    Policy that applies only when a condition is met.
    """
    
    def __init__(
        self,
        condition: Callable[[Dict[str, Any]], bool],
        policy: BasePolicy
    ):
        """
        Initialize the conditional policy.
        
        Args:
            condition: Function that returns True if policy should apply
            policy: The policy to apply when condition is met
        """
        self.condition = condition
        self.policy = policy
    
    def apply(self, context: Dict[str, Any]) -> Optional[PlanningResult]:
        """
        Apply policy if condition is met.
        
        Args:
            context: Current planning context
            
        Returns:
            PlanningResult if condition is met and policy applies
        """
        if self.condition(context):
            return self.policy.apply(context)
        return None