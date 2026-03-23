"""
Agent SDK - A framework for building intelligent agents.

This SDK provides a comprehensive framework for building
intelligent agents using an FSM + planning paradigm.

Core Features:
- State management with finite state machines
- Action planning with LLM integration
- Tool execution and management
- Policy-driven behavior control
- Recovery and error handling
- Execution context and history tracking

Example Usage:
    from agent_sdk import Agent, AgentState, ToolRegistry
    from agent_sdk.llm import BaseLLM
    from agent_sdk.core import TransitionGuard
    
    # Define states
    IDLE = AgentState("IDLE")
    PLANNING = AgentState("PLANNING")
    EXECUTING = AgentState("EXECUTING")
    
    # Create agent
    agent = Agent(
        initial_state=IDLE,
        llm=your_llm,
        transition_guard=your_guard,
        tool_registry=your_registry
    )
    
    # Run agent
    context = agent.run("Help me plan a route from A to B")
"""

__version__ = "1.0.0"
__author__ = "Agent SDK Team"

# Core components
from agent_sdk.core import (
    AgentState,
    StateContext,
    Action,
    ExecutionStatus,
    ActionExecutionResult,
    ActionSpec,
    Memory,
    PlannerEngine,
    Executor,
    TransitionGuard,
    # Exceptions
    AgentSDKError,
    PlanningError,
    ExecutionError,
    TransitionError,
    ValidationError,
    MemoryError,
    ToolError,
    PolicyError,
    RecoveryError,
)

# Runtime
from agent_sdk.runtime import (
    Agent,
    RunContext,
    ExecutionStep,
    RecoveryStrategy,
)

# LLM
from agent_sdk.llm import BaseLLM

# Tools
from agent_sdk.tools import (
    BaseTool,
    ToolConfig,
    SimpleTool,
    ToolRegistry,
)

# Utilities
from agent_sdk.utils import (
    AgentSDKLogger,
    get_logger,
    setup_logger,
)

__all__ = [
    # Version
    '__version__',
    '__author__',
    
    # Core
    'AgentState',
    'StateContext',
    'Action',
    'ActionSpec',
    'ExecutionStatus',
    'ActionExecutionResult',
    'Memory',
    'PlannerEngine',
    'Executor',
    'TransitionGuard',
    
    # Exceptions
    'AgentSDKError',
    'PlanningError',
    'ExecutionError',
    'TransitionError',
    'ValidationError',
    'MemoryError',
    'ToolError',
    'PolicyError',
    'RecoveryError',
    
    # Runtime
    'Agent',
    'RunContext',
    'ExecutionStep',
    'RecoveryStrategy',
    
    # LLM
    'BaseLLM',
    
    # Tools
    'BaseTool',
    'ToolConfig',
    'SimpleTool',
    'ToolRegistry',
    
    # Utilities
    'AgentSDKLogger',
    'get_logger',
    'setup_logger',
]