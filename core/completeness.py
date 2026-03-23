"""
Data completeness evaluation.

This module defines abstractions for evaluating
how complete the Agent's current memory is,
with respect to the current task state.

Core concept:
- Completeness is orthogonal to FSM state.
- FSM says "what phase we are in".
- Completeness says "how much data we already have".

Completeness levels:
- EMPTY: required data is missing.
- PARTIAL: some data exists, but not sufficient.
- SUFFICIENT: all required data is present.

Typical usage:
    evaluator.evaluate(current_state, memory)

This signal is fed into the planner to help
the LLM choose the next best action.
"""

from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from abc import ABC, abstractmethod
from dataclasses import dataclass


class CompletenessLevel(Enum):
    """
    Data completeness levels.
    
    These levels represent how complete the data is for a given task state.
    """
    EMPTY = "empty"
    """No required data is present"""
    
    PARTIAL = "partial"
    """Some data exists, but not sufficient to proceed"""
    
    SUFFICIENT = "sufficient"
    """All required data is present"""
    
    def __str__(self) -> str:
        return self.value


@dataclass
class CompletenessReport:
    """
    Report of data completeness evaluation.
    """
    
    level: CompletenessLevel
    """The overall completeness level"""
    
    missing_keys: List[str]
    """Keys that are missing from memory"""
    
    present_keys: Set[str]
    """Keys that are present in memory"""
    
    metadata: Dict[str, Any]
    """Additional evaluation metadata"""
    
    def is_sufficient(self) -> bool:
        """Check if completeness is sufficient."""
        return self.level == CompletenessLevel.SUFFICIENT
    
    def is_empty(self) -> bool:
        """Check if completeness is empty."""
        return self.level == CompletenessLevel.EMPTY
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary."""
        return {
            "level": self.level.value,
            "missing_keys": self.missing_keys,
            "present_keys": list(self.present_keys),
            "metadata": self.metadata
        }


class CompletenessEvaluator(ABC):
    """
    Abstract base class for data completeness evaluators.
    
    Concrete implementations should define how to evaluate
    completeness for different task states.
    """
    
    @abstractmethod
    def evaluate(
        self,
        state: Any,
        memory: Dict[str, Any]
    ) -> CompletenessReport:
        """
        Evaluate data completeness for a given state and memory.
        
        Args:
            state: The current FSM state
            memory: Current memory state as dictionary
            
        Returns:
            A completeness report
        """
        pass
    
    @abstractmethod
    def get_required_keys(self, state: Any) -> Set[str]:
        """
        Get the set of required keys for a given state.
        
        Args:
            state: The FSM state to get requirements for
            
        Returns:
            Set of required memory keys
        """
        pass


class StateBasedCompletenessEvaluator(CompletenessEvaluator):
    """
    Completeness evaluator based on state requirements.
    
    This evaluator uses a state-to-requirements mapping to
    determine completeness for each state.
    """
    
    def __init__(
        self,
        state_requirements: Dict[Any, Set[str]],
        optional_keys: Optional[Dict[Any, Set[str]]] = None
    ):
        """
        Initialize the evaluator.
        
        Args:
            state_requirements: Mapping from state to required keys
            optional_keys: Optional mapping from state to optional keys
        """
        self.state_requirements = state_requirements
        self.optional_keys = optional_keys or {}
    
    def evaluate(
        self,
        state: Any,
        memory: Dict[str, Any]
    ) -> CompletenessReport:
        """
        Evaluate completeness for the given state and memory.
        
        Args:
            state: The current FSM state
            memory: Current memory state as dictionary
            
        Returns:
            A completeness report
        """
        required_keys = self.get_required_keys(state)
        optional_keys = self.optional_keys.get(state, set())
        
        # Check which keys are present
        present_keys = set(memory.keys())
        
        # Find missing required keys
        missing_required = [
            key for key in required_keys
            if key not in present_keys
        ]
        
        # Determine completeness level
        if not required_keys:
            # No requirements defined, assume sufficient
            level = CompletenessLevel.SUFFICIENT
        elif len(missing_required) == 0:
            level = CompletenessLevel.SUFFICIENT
        elif len(missing_required) < len(required_keys):
            level = CompletenessLevel.PARTIAL
        else:
            level = CompletenessLevel.EMPTY
        
        # Build metadata
        metadata = {
            "required_count": len(required_keys),
            "present_required_count": len(required_keys) - len(missing_required),
            "optional_count": len(optional_keys),
            "present_optional_count": len(optional_keys & present_keys)
        }
        
        return CompletenessReport(
            level=level,
            missing_keys=missing_required,
            present_keys=present_keys,
            metadata=metadata
        )
    
    def get_required_keys(self, state: Any) -> Set[str]:
        """
        Get the set of required keys for a given state.
        
        Args:
            state: The FSM state to get requirements for
            
        Returns:
            Set of required memory keys
        """
        return self.state_requirements.get(state, set())


class RuleBasedCompletenessEvaluator(CompletenessEvaluator):
    """
    Completeness evaluator based on custom rules.
    
    This evaluator uses custom evaluation functions to determine
    completeness for different states.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self._evaluators: Dict[Any, Callable[[Dict[str, Any]], CompletenessReport]] = {}
        self._default_evaluator: Optional[Callable[[Dict[str, Any]], CompletenessReport]] = None
    
    def register_evaluator(
        self,
        state: Any,
        evaluator: Callable[[Dict[str, Any]], CompletenessReport]
    ) -> None:
        """
        Register an evaluator function for a specific state.
        
        Args:
            state: The state this evaluator handles
            evaluator: Function that takes memory and returns a completeness report
        """
        self._evaluators[state] = evaluator
    
    def set_default_evaluator(
        self,
        evaluator: Callable[[Dict[str, Any]], CompletenessReport]
    ) -> None:
        """
        Set the default evaluator for states without specific evaluators.
        
        Args:
            evaluator: Function that takes memory and returns a completeness report
        """
        self._default_evaluator = evaluator
    
    def evaluate(
        self,
        state: Any,
        memory: Dict[str, Any]
    ) -> CompletenessReport:
        """
        Evaluate completeness using registered evaluators.
        
        Args:
            state: The current FSM state
            memory: Current memory state as dictionary
            
        Returns:
            A completeness report
        """
        if state in self._evaluators:
            return self._evaluators[state](memory)
        elif self._default_evaluator is not None:
            return self._default_evaluator(memory)
        else:
            # Default to sufficient if no evaluator found
            return CompletenessReport(
                level=CompletenessLevel.SUFFICIENT,
                missing_keys=[],
                present_keys=set(memory.keys()),
                metadata={"note": "No evaluator defined"}
            )
    
    def get_required_keys(self, state: Any) -> Set[str]:
        """
        Get required keys (not applicable for rule-based evaluator).
        
        Args:
            state: The FSM state
            
        Returns:
            Empty set (cannot determine from rules)
        """
        return set()