"""
Unified governance contract for execution admission.

This module defines a single governance abstraction used by Agent,
Executor, and AsyncExecutor. Concrete implementations can wrap
different resource managers, but call-sites only depend on this API.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, AsyncContextManager, Dict, Optional

from .circuit_breaker import CircuitBreakerRegistry


class GovernanceDecisionReason(str, Enum):
    """Structured decision reason for governance admission."""

    ALLOWED = "allowed"
    RATE_LIMITED = "rate_limited"
    QUOTA_DENIED = "quota_denied"
    CIRCUIT_OPEN = "circuit_open"
    CONCURRENCY_TIMEOUT = "concurrency_timeout"
    INTERNAL_ERROR = "internal_error"


@dataclass(frozen=True)
class GovernanceDecision:
    """Admission decision returned by ResourceGovernor.admit()."""

    allowed: bool
    reason: GovernanceDecisionReason
    message: str = ""
    retry_after: Optional[float] = None


class ResourceGovernor(ABC):
    """Single governance contract for runtime admission and concurrency."""

    @property
    def supports_usage_query(self) -> bool:
        """
        Whether governor can query per-agent usage/registration state.

        If False, admission failures may not distinguish quota denial from
        rate limiting and should use conservative fallback reasons.
        """
        return False

    @property
    def supports_rate_limit_info(self) -> bool:
        """
        Whether governor can provide explicit rate-limit signals from backend.
        """
        return False

    @abstractmethod
    def register_agent(self, agent_name: str, quota: Optional[Any] = None) -> bool:
        pass

    @abstractmethod
    def unregister_agent(self, agent_name: str) -> None:
        pass

    @abstractmethod
    def admit(
        self,
        agent_name: str,
        action_name: str,
        context: Optional[Dict[str, Any]] = None
    ) -> GovernanceDecision:
        pass

    @abstractmethod
    async def acquire(
        self,
        agent_name: str,
        timeout: Optional[float] = None
    ) -> AsyncContextManager[Any]:
        pass

    @abstractmethod
    def report_success(
        self,
        agent_name: str,
        action_name: str
    ) -> None:
        pass

    @abstractmethod
    def report_failure(
        self,
        agent_name: str,
        action_name: str,
        error: str,
        is_timeout: bool = False
    ) -> None:
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        pass


class _NoopAsyncContext:
    async def __aenter__(self) -> "_NoopAsyncContext":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False


class NullResourceGovernor(ResourceGovernor):
    """Fallback governor that always allows execution."""

    def register_agent(self, agent_name: str, quota: Optional[Any] = None) -> bool:
        return True

    def unregister_agent(self, agent_name: str) -> None:
        return None

    def admit(
        self,
        agent_name: str,
        action_name: str,
        context: Optional[Dict[str, Any]] = None
    ) -> GovernanceDecision:
        return GovernanceDecision(
            allowed=True,
            reason=GovernanceDecisionReason.ALLOWED,
            message="No governance configured"
        )

    async def acquire(
        self,
        agent_name: str,
        timeout: Optional[float] = None
    ) -> AsyncContextManager[Any]:
        return _NoopAsyncContext()

    def report_success(self, agent_name: str, action_name: str) -> None:
        return None

    def report_failure(
        self,
        agent_name: str,
        action_name: str,
        error: str,
        is_timeout: bool = False
    ) -> None:
        return None

    def get_stats(self) -> Dict[str, Any]:
        return {}


class ResourceManagerGovernor(ResourceGovernor):
    """
    Governor wrapper for existing ResourceManager implementations.

    Supports both runtime and core managers via duck-typed methods:
    - register_agent/unregister_agent (optional)
    - can_execute or check_rate_limit
    - acquire_concurrency (optional)
    """

    def __init__(
        self,
        resource_manager: Any,
        enable_circuit_breaker: bool = True,
        circuit_breaker_config: Optional[Dict[str, Any]] = None,
        circuit_breaker_registry: Optional[CircuitBreakerRegistry] = None
    ):
        self.resource_manager = resource_manager
        self.enable_circuit_breaker = enable_circuit_breaker
        if enable_circuit_breaker:
            if circuit_breaker_registry is not None:
                self._circuit_breaker_registry = circuit_breaker_registry
            else:
                self._circuit_breaker_registry = CircuitBreakerRegistry(
                    **(circuit_breaker_config or {})
                )
        else:
            self._circuit_breaker_registry = None

    @property
    def supports_usage_query(self) -> bool:
        return hasattr(self.resource_manager, "get_agent_usage")

    @property
    def supports_rate_limit_info(self) -> bool:
        return hasattr(self.resource_manager, "check_rate_limit")

    def register_agent(self, agent_name: str, quota: Optional[Any] = None) -> bool:
        register_fn = getattr(self.resource_manager, "register_agent", None)
        if register_fn is None:
            return True

        try:
            if quota is None:
                result = register_fn(agent_name)
            else:
                result = register_fn(agent_name, quota)
        except TypeError:
            # Some implementations may only accept agent_name.
            result = register_fn(agent_name)

        return bool(result)

    def unregister_agent(self, agent_name: str) -> None:
        unregister_fn = getattr(self.resource_manager, "unregister_agent", None)
        if unregister_fn is not None:
            unregister_fn(agent_name)

    def admit(
        self,
        agent_name: str,
        action_name: str,
        context: Optional[Dict[str, Any]] = None
    ) -> GovernanceDecision:
        try:
            # Pre-check: missing registration is treated as quota/governance denial.
            if self.supports_usage_query:
                usage = self.resource_manager.get_agent_usage(agent_name)
                if usage is None:
                    return GovernanceDecision(
                        allowed=False,
                        reason=GovernanceDecisionReason.QUOTA_DENIED,
                        message=(
                            f"Agent '{agent_name}' is not registered in governance."
                        )
                    )

            if hasattr(self.resource_manager, "can_execute"):
                allowed = bool(self.resource_manager.can_execute(agent_name))
            elif hasattr(self.resource_manager, "check_rate_limit"):
                allowed = bool(self.resource_manager.check_rate_limit(agent_name))
            else:
                allowed = True
        except Exception as exc:
            return GovernanceDecision(
                allowed=False,
                reason=GovernanceDecisionReason.INTERNAL_ERROR,
                message=(
                    "Governance admission failed for action "
                    f"'{action_name}': {exc}"
                )
            )

        if allowed:
            if self.enable_circuit_breaker and self._circuit_breaker_registry:
                breaker = self._circuit_breaker_registry.get_breaker(action_name)
                if not breaker.allow_request():
                    return GovernanceDecision(
                        allowed=False,
                        reason=GovernanceDecisionReason.CIRCUIT_OPEN,
                        message=(
                            f"Action '{action_name}' is blocked by circuit breaker."
                        )
                    )
            return GovernanceDecision(allowed=True, reason=GovernanceDecisionReason.ALLOWED)

        return GovernanceDecision(
            allowed=False,
            reason=GovernanceDecisionReason.RATE_LIMITED,
            message=(
                f"Execution denied by governance for action '{action_name}'. "
                "Backend does not expose usage query details."
                if not self.supports_usage_query
                else f"Execution denied by governance for action '{action_name}'"
            )
        )

    async def acquire(
        self,
        agent_name: str,
        timeout: Optional[float] = None
    ) -> AsyncContextManager[Any]:
        acquire_fn = getattr(self.resource_manager, "acquire_concurrency", None)
        if acquire_fn is None:
            return _NoopAsyncContext()

        result = acquire_fn(agent_name, timeout=timeout)
        if inspect.isawaitable(result):
            return await result
        return result

    def report_success(self, agent_name: str, action_name: str) -> None:
        if self.enable_circuit_breaker and self._circuit_breaker_registry:
            breaker = self._circuit_breaker_registry.get_breaker(action_name)
            breaker.record_success()

    def report_failure(
        self,
        agent_name: str,
        action_name: str,
        error: str,
        is_timeout: bool = False
    ) -> None:
        if self.enable_circuit_breaker and self._circuit_breaker_registry:
            breaker = self._circuit_breaker_registry.get_breaker(action_name)
            breaker.record_failure(is_timeout=is_timeout)

    def get_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "capabilities": {
                "supports_usage_query": self.supports_usage_query,
                "supports_rate_limit_info": self.supports_rate_limit_info,
            }
        }
        if hasattr(self.resource_manager, "get_resource_stats"):
            stats["resource_manager"] = self.resource_manager.get_resource_stats()
        elif hasattr(self.resource_manager, "get_stats"):
            stats["resource_manager"] = self.resource_manager.get_stats()
        else:
            stats["resource_manager"] = {}

        if self.enable_circuit_breaker and self._circuit_breaker_registry:
            stats["circuit_breakers"] = self._circuit_breaker_registry.get_all_stats()
        return stats
