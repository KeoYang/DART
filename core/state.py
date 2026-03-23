"""
State definitions for Agent Finite State Machines (FSM).

This module defines the abstract concept of an Agent state.
A state represents a stable snapshot of the task execution phase,
not an action or tool invocation.

Design principles:
- States are coarse-grained task phases.
- States must be explicit and enumerable.
- State transitions are validated externally by a TransitionGuard.

Typical usage:
    - Define domain-specific states by subclassing Enum.
    - Use states to drive planning and decision-making.

Example:
    class NavState(Enum):
        INIT = "init"
        POI_SEARCHING = "poi_searching"
        ROUTE_PLANNING = "route_planning"
        TASK_DONE = "task_done"
"""

from enum import Enum
from typing import Any, Dict, Optional
from dataclasses import dataclass


class AgentState(Enum):
    """
    Base class for Agent FSM states.
    
    All domain-specific state enums should inherit from this class
    to maintain consistency across the SDK.
    """
    def __str__(self):
        return self.value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary representation."""
        return {
            "name": self.name,
            "value": self.value
        }


class StateContext:
    """
    Context information about the current state.
    
    This wrapper provides additional metadata about the state
    without modifying the state enum itself.
    """
    
    def __init__(
        self,
        state: AgentState,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.state = state
        self.metadata = metadata or {}
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get metadata value."""
        return self.metadata.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set metadata value."""
        self.metadata[key] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert context to dictionary."""
        return {
            "state": self.state.to_dict(),
            "metadata": self.metadata
        }
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, StateContext):
            return False
        return self.state == other.state
    
    def __repr__(self) -> str:
        return f"StateContext(state={self.state.name}, metadata={self.metadata})"


@dataclass
class SubStateContext:
    """
    子状态上下文
    
    支持嵌套状态机，一个主状态可以有多个子状态。
    例如：ROUTE_PLANNING状态可以有CHECK_TRAFFIC、CALCULATE_PATH等子状态。
    """
    parent_state: AgentState
    """父状态"""
    current_substate: Optional[AgentState] = None
    """当前子状态"""
    substate_metadata: Optional[Dict[str, Any]] = None
    """子状态元数据"""
    
    def set_substate(self, substate: AgentState, metadata: Optional[Dict[str, Any]] = None) -> None:
        """设置当前子状态"""
        self.current_substate = substate
        if metadata:
            if self.substate_metadata is None:
                self.substate_metadata = {}
            self.substate_metadata.update(metadata)
    
    def clear_substate(self) -> None:
        """清除子状态"""
        self.current_substate = None
        self.substate_metadata = None
    
    def has_substate(self) -> bool:
        """是否有活动子状态"""
        return self.current_substate is not None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "parent_state": self.parent_state.to_dict(),
            "current_substate": self.current_substate.to_dict() if self.current_substate else None,
            "substate_metadata": self.substate_metadata or {}
        }
    
    def __repr__(self) -> str:
        if self.current_substate:
            return f"SubStateContext(parent={self.parent_state.name}, sub={self.current_substate.name})"
        return f"SubStateContext(parent={self.parent_state.name})"
