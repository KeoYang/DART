"""
Run context for Agent execution.

This module defines the RunContext, which provides
the execution context for an Agent's main loop.

The RunContext contains:
- Current state and memory
- Execution history
- Configuration and metadata
- References to core components

This context is passed through the entire execution pipeline
to maintain a single source of truth for the current run.
"""

from typing import Any, Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field

from agent_sdk.core.state import AgentState, StateContext
from agent_sdk.core.memory import Memory
from agent_sdk.core.action import Action


@dataclass
class ExecutionStep:
    """
    Represents a single step in the execution history.
    """
    step_number: int
    """The step number (1-indexed)"""
    
    timestamp: datetime
    """When this step was executed"""
    
    previous_state: AgentState
    """State before this step"""
    
    action: Optional[Action]
    """Action that was executed"""
    
    action_inputs: Dict[str, Any]
    """Inputs provided to the action"""
    
    action_outputs: Dict[str, Any]
    """Outputs returned by the action"""
    
    next_state: AgentState
    """State after this step"""
    
    reasoning: str
    """Explanation for the planning decision"""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional step metadata"""
    
    memory_snapshot: Optional[Dict[str, Any]] = None
    """Snapshot of memory before this step (for rollback support)"""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert step to dictionary."""
        return {
            "step_number": self.step_number,
            "timestamp": self.timestamp.isoformat(),
            "previous_state": self.previous_state.name,
            "action": self.action.spec.name if self.action else None,
            "action_inputs": self.action_inputs,
            "action_outputs": self.action_outputs,
            "next_state": self.next_state.name,
            "reasoning": self.reasoning,
            "metadata": self.metadata,
            "has_memory_snapshot": self.memory_snapshot is not None
        }


@dataclass
class RunContext:
    """
    Execution context for an Agent run.
    
    This context maintains all state and information
    needed throughout execution of an Agent task.
    """
    
    initial_state: AgentState
    """The initial FSM state"""
    
    state: AgentState
    """The current FSM state"""
    
    memory: Memory
    """The agent's working memory"""
    
    run_id: str = None
    """Unique identifier for this run"""
    
    start_time: datetime = None
    """When run started"""
    
    execution_history: List[ExecutionStep] = field(default_factory=list)
    """History of execution steps"""
    
    max_history_size: int = 100
    """Maximum number of execution steps to keep (for memory-constrained devices)"""

    _total_steps: int = field(default=0, init=False, repr=False)
    """Monotonic total step counter (not reduced by history sliding window)."""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional run metadata"""
    
    def __post_init__(self):
        if self.run_id is None:
            self.run_id = self._generate_run_id()
        if self.start_time is None:
            self.start_time = datetime.now()
        if self.state is None:
            self.state = self.initial_state
        if self.execution_history:
            max_step_number = max(
                (step.step_number for step in self.execution_history),
                default=0,
            )
            self._total_steps = max(max_step_number, len(self.execution_history))

    def _generate_run_id(self) -> str:
        """Generate a unique run ID."""
        return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    def get_step_count(self) -> int:
        """Get total executed step count (monotonic)."""
        return self._total_steps

    def get_history_size(self) -> int:
        """Get current in-memory history window size."""
        return len(self.execution_history)
    
    def add_step(
        self,
        action: Optional[Action],
        action_inputs: Dict[str, Any],
        action_outputs: Dict[str, Any],
        next_state: AgentState,
        reasoning: str,
        metadata: Optional[Dict[str, Any]] = None,
        memory_snapshot: Optional[Dict[str, Any]] = None
    ) -> ExecutionStep:
        """
        Add an execution step to the history.
        
        Args:
            action: The action that was executed
            action_inputs: Inputs provided to the action
            action_outputs: Outputs returned by the action
            next_state: The state after executing the action
            reasoning: Explanation for the planning decision
            metadata: Additional step metadata
            
        Returns:
            The created ExecutionStep
        """
        self._total_steps += 1
        step_number = self._total_steps

        snapshot = (
            memory_snapshot
            if memory_snapshot is not None
            else self.memory.to_dict(deep_copy=True)
        )
        
        step = ExecutionStep(
            step_number=step_number,
            timestamp=datetime.now(),
            previous_state=self.state,
            action=action,
            action_inputs=action_inputs,
            action_outputs=action_outputs,
            next_state=next_state,
            reasoning=reasoning,
            metadata=metadata or {},
            memory_snapshot=snapshot
        )
        
        self.execution_history.append(step)
        self.state = next_state
        
        # Sliding window: keep only the most recent max_history_size entries
        if len(self.execution_history) > self.max_history_size:
            # Remove the oldest entry
            self.execution_history.pop(0)
        
        return step
    
    def get_last_step(self) -> Optional[ExecutionStep]:
        """Get the last executed step, if any."""
        if not self.execution_history:
            return None
        return self.execution_history[-1]
    
    def get_elapsed_time(self) -> float:
        """Get elapsed time in seconds since start."""
        return (datetime.now() - self.start_time).total_seconds()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert context to dictionary."""
        return {
            "run_id": self.run_id,
            "start_time": self.start_time.isoformat(),
            "elapsed_time": self.get_elapsed_time(),
            "initial_state": self.initial_state.name,
            "current_state": self.state.name,
            "memory": self.memory.to_dict(),
            "step_count": self.get_step_count(),
            "history_size": self.get_history_size(),
            "execution_history": [step.to_dict() for step in self.execution_history],
            "metadata": self.metadata
        }
    
    def get_state_context(self) -> StateContext:
        """Get current state as a StateContext object."""
        return StateContext(state=self.state)
    
    def snapshot(self) -> Dict[str, Any]:
        """Create a snapshot of the current context."""
        return {
            "state": self.state,
            "memory": self.memory.snapshot(),
            "execution_history": self.execution_history.copy(),
            "total_steps": self._total_steps,
        }
    
    def restore_snapshot(self, snapshot: Dict[str, Any]) -> None:
        """Restore context from a snapshot."""
        self.state = snapshot["state"]
        self.memory.restore(snapshot["memory"])
        self.execution_history = snapshot["execution_history"].copy()
        restored_total_steps = snapshot.get("total_steps")
        if isinstance(restored_total_steps, int) and restored_total_steps >= 0:
            self._total_steps = restored_total_steps
        else:
            max_step_number = max(
                (step.step_number for step in self.execution_history),
                default=0,
            )
            self._total_steps = max(max_step_number, len(self.execution_history))

    def rollback_last_step(self) -> Optional[ExecutionStep]:
        """
        Remove and return the latest step from history window.

        This method does not decrement _total_steps because it is an audit
        counter of how many steps have happened during the run.
        """
        if not self.execution_history:
            return None
        last_step = self.execution_history.pop()
        self.state = last_step.previous_state
        return last_step

    def truncate_history(self, keep_count: int) -> List[ExecutionStep]:
        """
        Truncate execution history window to the first `keep_count` steps.

        Args:
            keep_count: Number of oldest steps to keep in the history window.

        Returns:
            Removed steps in original order.
        """
        history_size = len(self.execution_history)
        if keep_count >= history_size:
            return []

        if keep_count <= 0:
            removed = list(self.execution_history)
            self.execution_history = []
            self.state = self.initial_state
            return removed

        removed = self.execution_history[keep_count:]
        self.execution_history = self.execution_history[:keep_count]
        self.state = self.execution_history[-1].next_state
        return list(removed)
