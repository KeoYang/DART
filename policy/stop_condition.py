"""
Stop condition policies.

This module provides policies that determine when
the agent should stop execution.

Stop conditions are used to:
- Detect task completion
- Identify error conditions that require stopping
- Implement timeout or resource limits
- Handle user interruptions
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Callable, TYPE_CHECKING
from abc import ABC, abstractmethod

from agent_sdk.core.state import AgentState
from agent_sdk.core.memory import Memory

if TYPE_CHECKING:
    from agent_sdk.runtime.context import ExecutionStep


class StopCondition(ABC):
    """
    Abstract base class for stop conditions.
    
    Stop conditions determine when to agent
    should stop executing.
    """
    
    @abstractmethod
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """
        Check if execution should stop.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            execution_history: History of executed actions (as list of dicts)
            
        Returns:
            True if execution should stop
        """
        pass
    
    @abstractmethod
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """
        Get the reason for stopping.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            execution_history: History of executed actions (as list of dicts)
            
        Returns:
            Human-readable reason for stopping
        """
        pass


class StateBasedStopCondition(StopCondition):
    """
    Stop when reaching specific states.
    """
    
    def __init__(self, stop_states: List[AgentState]):
        """
        Initialize the state-based stop condition.
        
        Args:
            stop_states: List of states that should trigger stopping
        """
        self.stop_states = set(stop_states)
    
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """Check if current state is a stop state."""
        return current_state in self.stop_states
    
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """Get stop reason based on state."""
        if current_state in self.stop_states:
            return f"Reached stop state: {current_state.name}"
        return None


class MemoryBasedStopCondition(StopCondition):
    """
    Stop when specific memory keys have certain values.
    """
    
    def __init__(
        self,
        stop_conditions: Dict[str, Any],
        condition_type: str = "equals"
    ):
        """
        Initialize the memory-based stop condition.
        
        Args:
            stop_conditions: Dictionary of key-value pairs to check
            condition_type: Type of condition ('equals', 'contains', 'exists')
        """
        self.stop_conditions = stop_conditions
        self.condition_type = condition_type
    
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """Check if memory meets stop conditions."""
        for key, expected_value in self.stop_conditions.items():
            actual_value = memory.get(key)
            
            if self.condition_type == "equals":
                if actual_value == expected_value:
                    return True
            elif self.condition_type == "contains":
                if isinstance(actual_value, (str, list)) and expected_value in actual_value:
                    return True
            elif self.condition_type == "exists":
                if key in memory:
                    return True
        
        return False
    
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """Get stop reason based on memory."""
        for key, expected_value in self.stop_conditions.items():
            actual_value = memory.get(key)
            
            if self.condition_type == "equals":
                if actual_value == expected_value:
                    return f"Memory condition met: {key} == {expected_value}"
            elif self.condition_type == "contains":
                if isinstance(actual_value, (str, list)) and expected_value in actual_value:
                    return f"Memory condition met: {key} contains {expected_value}"
            elif self.condition_type == "exists":
                if key in memory:
                    return f"Memory condition met: {key} exists"
        
        return None


class MaxStepsStopCondition(StopCondition):
    """
    Stop after executing a maximum number of steps.
    """
    
    def __init__(self, max_steps: int):
        """
        Initialize max steps stop condition.
        
        Args:
            max_steps: Maximum number of execution steps
        """
        self.max_steps = max_steps

    @staticmethod
    def _total_steps(execution_history: List[ExecutionStep]) -> int:
        """Infer cumulative step count from history window."""
        if not execution_history:
            return 0
        step_number = getattr(execution_history[-1], "step_number", None)
        if isinstance(step_number, int) and step_number >= 0:
            return step_number
        return len(execution_history)
    
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """Check if step limit has been reached."""
        return self._total_steps(execution_history) >= self.max_steps
    
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """Get stop reason based on step count."""
        total_steps = self._total_steps(execution_history)
        if total_steps >= self.max_steps:
            return f"Reached maximum steps: {total_steps}/{self.max_steps}"
        return None


class CompositeStopCondition(StopCondition):
    """
    Stop when any of multiple conditions are met (OR logic).
    """
    
    def __init__(self, conditions: List[StopCondition]):
        """
        Initialize the composite stop condition.
        
        Args:
            conditions: List of stop conditions
        """
        self.conditions = conditions
    
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """Check if any condition is met."""
        for condition in self.conditions:
            if condition.should_stop(current_state, memory, execution_history):
                return True
        return False
    
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """Get stop reason from the first met condition."""
        for condition in self.conditions:
            if condition.should_stop(current_state, memory, execution_history):
                return condition.get_stop_reason(current_state, memory, execution_history)
        return None


class CustomStopCondition(StopCondition):
    """
    Stop condition using a custom function.
    """
    
    def __init__(
        self,
        should_stop_func: Callable[
            [AgentState, Memory, List[ExecutionStep]],
            bool
        ],
        get_reason_func: Optional[Callable[
            [AgentState, Memory, List[ExecutionStep]],
            Optional[str]
        ]] = None
    ):
        """
        Initialize custom stop condition.
        
        Args:
            should_stop_func: Function to check if should stop
            get_reason_func: Optional function to get stop reason
        """
        self.should_stop_func = should_stop_func
        self.get_reason_func = get_reason_func
    
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """Check using custom function."""
        return self.should_stop_func(current_state, memory, execution_history)
    
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """Get reason using custom function or default."""
        if self.get_reason_func:
            return self.get_reason_func(current_state, memory, execution_history)
        return None


class NeverStopCondition(StopCondition):
    """
    Stop condition that never stops.
    
    Useful as a default or for testing infinite loops.
    """
    
    def should_stop(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> bool:
        """Never stop."""
        return False
    
    def get_stop_reason(
        self,
        current_state: AgentState,
        memory: Memory,
        execution_history: List[ExecutionStep]
    ) -> Optional[str]:
        """No stop reason."""
        return None
