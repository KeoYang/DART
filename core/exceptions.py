"""
SDK-level exceptions for the Agent SDK.

This module defines the exception hierarchy used throughout the SDK.
All custom exceptions inherit from AgentSDKError for easy catching.
"""


class AgentSDKError(Exception):
    """Base exception for all SDK errors."""
    pass


class PlanningError(AgentSDKError):
    """Raised when the planner fails to produce a valid decision."""
    pass


class ExecutionError(AgentSDKError):
    """Raised when action execution fails."""
    pass


class TransitionError(AgentSDKError):
    """Raised when an illegal state transition is attempted."""
    pass


class ValidationError(AgentSDKError):
    """Raised when input or state validation fails."""
    pass


class MemoryError(AgentSDKError):
    """Raised when memory operations fail."""
    pass


class ToolError(AgentSDKError):
    """Raised when a tool operation fails."""
    pass


class PolicyError(AgentSDKError):
    """Raised when policy decisions fail."""
    pass


class RecoveryError(AgentSDKError):
    """Raised when recovery mechanisms fail."""
    pass