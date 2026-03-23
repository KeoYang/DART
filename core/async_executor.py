"""
Async executor for native async action execution (P1-7).

This module provides an async executor that can execute
async actions without thread pool overhead.

Key improvements:
- Native async execution (using async/await directly)
- No thread pool overhead
- Better concurrency performance
- Compatible with async LLM and async tools
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod

from .action import Action, ActionSpec, BaseActionExecutor, ActionExecutionResult
from .exceptions import ExecutionError
from .cancellation import CancellationToken
from .governance import (
    GovernanceDecision,
    GovernanceDecisionReason,
    ResourceGovernor,
    NullResourceGovernor,
    ResourceManagerGovernor,
)

logger = logging.getLogger("agent_sdk.executor.async_base")


class BaseAsyncActionExecutor(BaseActionExecutor, ABC):
    """
    Abstract base class for async action executors.
    
    This class extends BaseActionExecutor with async execution
    capabilities, avoiding thread pool overhead.
    
    Example:
        >>> class AsyncAPIExecutor(BaseAsyncActionExecutor):
        ...     async def async_execute(
        ...         self,
        ...         action: Action,
        ...         memory: Dict[str, Any],
        ...         token: Optional[CancellationToken] = None
        ...     ) -> Dict[str, Any]:
        ...         # Use async API directly
        ...         result = await httpx_async_client.post(...)
        ...         return result
    """

    @abstractmethod
    async def async_execute(
            self,
            action: Action,
            memory: Dict[str, Any],
            token: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Execute an action asynchronously (native async).
        
        This method MUST be implemented by subclasses.
        It should use true async APIs (e.g., aiohttp, asyncpg)
        instead of wrapping sync code in run_in_executor.
        
        Args:
            action: The action to execute
            memory: Current memory state
            token: Optional cancellation token for cooperative cancellation
            
        Returns:
            Dictionary of outputs to be merged into memory
        """
        pass

    # ============ Fallback to sync methods (backward compatibility) ============

    def execute(
            self,
            action: Action,
            memory: Dict[str, Any],
            token: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Synchronous execute method (fallback).
        
        This method runs the async async_execute() method
        in an event loop. It's provided for backward
        compatibility when async is not available.
        
        Args:
            action: The action to execute
            memory: Current memory state
            token: Optional cancellation token
            
        Returns:
            Dictionary of outputs
        """
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "BaseAsyncActionExecutor.execute() cannot be called from a running "
                "event loop. Use 'await async_execute(...)' in async contexts."
            )
        except RuntimeError as e:
            if str(e).startswith("BaseAsyncActionExecutor.execute()"):
                raise
            return asyncio.run(self.async_execute(action, memory, token))


class AsyncExecutor:
    """
    Async executor with unified governance admission (Step-2).
    
    This executor maintains a registry of async action executors and
    delegates execution to the appropriate handler.
    
    Key properties:
    - Single admission entry: governor.admit()
    - Async concurrency token from governor.acquire()
    - Execution feedback reported to governor
    
    Example:
        >>> executor = AsyncExecutor()
        >>> executor.register_executor("fetch_weather", AsyncWeatherAPI())
        >>> result = await executor.aexecute(action, memory)
    """

    def __init__(
            self,
            agent_name: Optional[str] = None,
            governor: Optional[ResourceGovernor] = None,
            resource_manager: Optional[Any] = None,
            default_timeout: float = 30.0,
            enable_circuit_breaker: bool = True,  # Reserved for backward compatibility
            circuit_breaker_registry: Optional[Any] = None,
    ):
        """
        Initialize async executor.
        
        Args:
            agent_name: Name of the agent (for resource tracking)
            governor: Optional resource governor
            resource_manager: Optional legacy resource manager (wrapped as governor)
            default_timeout: Default timeout in seconds for async action execution
            enable_circuit_breaker: Reserved for backward compatibility
            circuit_breaker_registry: Reserved for backward compatibility
        """
        if governor is not None and resource_manager is not None:
            raise ValueError(
                "Pass either 'governor' or 'resource_manager', not both."
            )

        self.agent_name = agent_name or "default_agent"
        if governor is not None:
            self._governor: ResourceGovernor = governor
        elif resource_manager is not None:
            self._governor = ResourceManagerGovernor(
                resource_manager=resource_manager,
                enable_circuit_breaker=enable_circuit_breaker,
                circuit_breaker_registry=circuit_breaker_registry
            )
        else:
            self._governor = NullResourceGovernor()
        self.resource_manager = getattr(self._governor, "resource_manager", None)

        self._executors: Dict[str, BaseActionExecutor] = {}
        self._timeouts: Dict[str, float] = {}
        self.default_timeout = default_timeout

        # Compatibility placeholders (no direct circuit-breaker logic in executor)
        self.enable_circuit_breaker = enable_circuit_breaker
        self._circuit_breaker_registry = circuit_breaker_registry

        # Statistics (添加熔断器拦截计数)
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "timeout_executions": 0,
            "blocked_by_governor": 0,
        }

        logger.info("Initialized AsyncExecutor (P1-7: native async, P0-1-FINAL: circuit breaker + token)")

    def configure_governance(
            self,
            governor: ResourceGovernor,
            agent_name: Optional[str]
    ) -> None:
        """Configure governance admission after initialization."""
        self._governor = governor
        if agent_name:
            self.agent_name = agent_name
        self.resource_manager = getattr(self._governor, "resource_manager", None)

    def register_executor(
            self,
            action_name: str,
            executor: BaseActionExecutor,
            timeout: float = None
    ) -> None:
        """
        Register an executor for a specific action.
        
        Args:
            action_name: The name of action this executor handles
            executor: The executor instance (sync or async)
            timeout: Optional timeout in seconds for this specific action
        """
        self._executors[action_name] = executor
        if timeout is not None:
            self._timeouts[action_name] = timeout

        logger.debug(f"Registered async executor: {action_name}")

    async def aexecute(
            self,
            action: Action,
            memory: Dict[str, Any]
    ) -> ActionExecutionResult:
        """
        Execute an action asynchronously (native async) (P1-7, Phase 2).
        
        This method uses true async execution, avoiding thread pool overhead.
        P0-1-FINAL: 添加完整的 CancellationToken 机制。
        Phase 2: 使用统一 governance 契约进行准入与并发控制。
        
        Args:
            action: The action to execute
            memory: Current memory state
            
        Returns:
            ActionExecutionResult
            
        Raises:
            ExecutionError: If no executor is registered for the action
        """
        action_name = action.spec.name
        self._stats["total_executions"] += 1

        # 1. 检查是否存在执行器
        if action_name not in self._executors:
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=f"No executor registered for action: {action_name}"
            )

        executor = self._executors[action_name]

        decision = self._governor.admit(
            agent_name=self.agent_name,
            action_name=action_name,
            context={"memory": memory}
        )
        if not decision.allowed:
            self._stats["blocked_by_governor"] += 1
            reason = decision.reason.value
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=(
                    f"Execution denied by governor ({reason}). "
                    f"{decision.message}"
                ).strip()
            )

        # Phase 2: 资源隔离 - 使用 governor 控制并发
        try:
            concurrency_ctx = await self._governor.acquire(self.agent_name)
            async with concurrency_ctx:
                return await self._execute_action_with_executor(
                    action, action_name, executor, memory
                )
        except asyncio.TimeoutError as e:
            logger.warning(f"Governance acquisition timeout: {self.agent_name}")
            self._stats["blocked_by_governor"] += 1
            timeout_decision = GovernanceDecision(
                allowed=False,
                reason=GovernanceDecisionReason.CONCURRENCY_TIMEOUT,
                message=str(e)
            )
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=(
                    f"Execution denied by governor "
                    f"({timeout_decision.reason.value}). "
                    f"{timeout_decision.message}"
                ).strip()
            )
        except Exception as e:
            logger.error(f"Governance acquisition error: {e}", exc_info=True)
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=f"Governance acquisition error: {str(e)}"
            )

    async def _execute_action_with_executor(
            self,
            action: Action,
            action_name: str,
            executor: BaseActionExecutor,
            memory: Dict[str, Any]
    ) -> ActionExecutionResult:
        """
        Execute action with executor (internal method).
        
        This method contains the actual execution logic, separated
        from resource acquisition for better code organization.
        
        Args:
            action: The action to execute
            action_name: Name of the action
            executor: The executor instance
            memory: Current memory state
            
        Returns:
            ActionExecutionResult
        """

        # 2. Validate action inputs
        if not action.validate_inputs(memory):
            missing = action.get_missing_inputs(memory)
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=f"Missing required inputs: {missing}"
            )

        # 3. Get timeout for this action
        timeout = self._timeouts.get(action_name, self.default_timeout)

        # 4. 创建 CancellationToken
        token = CancellationToken()

        # 5. Native async execution with timeout
        try:
            if isinstance(executor, BaseAsyncActionExecutor):
                # Native async execution: 传递 Token
                action_output = await asyncio.wait_for(
                    executor.async_execute(action, memory, token),  # ✅ 传递 Token
                    timeout=timeout
                )
            else:
                # P0-1-FINAL: 同步工具降级，必须传递 Token！
                # 使用 asyncio.to_thread 避免阻塞事件循环
                task = asyncio.to_thread(
                    self._execute_sync_with_token_fallback,
                    executor,
                    action,
                    memory,
                    token,
                )
                action_output = await asyncio.wait_for(task, timeout=timeout)

            # Record success
            self._stats["successful_executions"] += 1
            self._governor.report_success(
                agent_name=self.agent_name,
                action_name=action_name
            )

            # 归一化处理
            if isinstance(action_output, ActionExecutionResult):
                if not action_output.tool_name:
                    action_output.tool_name = action_name
                return action_output
            elif isinstance(action_output, dict):
                return ActionExecutionResult.tool_ok(
                    tool_name=action_name,
                    data=action_output
                )
            else:
                return ActionExecutionResult.tool_error(
                    tool_name=action_name,
                    message=f"Tool returned invalid type: {type(action_output)}"
                )

        except asyncio.TimeoutError:
            # 超时时必须 cancel Token！
            token.cancel()

            logger.warning(f"Async execution timeout: {action_name} ({timeout}s)")
            self._stats["timeout_executions"] += 1
            self._governor.report_failure(
                agent_name=self.agent_name,
                action_name=action_name,
                error=f"Async execution timeout after {timeout}s",
                is_timeout=True
            )

            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=f"Async execution timeout after {timeout}s"
            )

        except Exception as e:
            logger.error(f"Error executing async action {action_name}: {e}", exc_info=True)
            self._stats["failed_executions"] += 1
            self._governor.report_failure(
                agent_name=self.agent_name,
                action_name=action_name,
                error=str(e),
                is_timeout=False
            )

            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=str(e)
            )

    @staticmethod
    def _execute_sync_with_token_fallback(
            executor: BaseActionExecutor,
            action: Action,
            memory: Dict[str, Any],
            token: CancellationToken
    ) -> Any:
        """
        Execute sync executor with token compatibility fallback.

        Some legacy sync executors still expose execute(action, memory)
        without the token argument; retrying without token keeps
        Step-2 unified admission backward compatible.
        """
        try:
            return executor.execute(action, memory, token)
        except TypeError:
            return executor.execute(action, memory)

    def can_execute(self, action: Action, memory: Dict[str, Any]) -> bool:
        """
        Check if this executor can handle the given action.
        
        Args:
            action: The action to check
            memory: Current memory state
            
        Returns:
            True if an executor is registered and can execute the action
        """
        action_name = action.spec.name

        if action_name not in self._executors:
            return False

        executor = self._executors[action_name]
        return executor.can_execute(action, memory)

    def get_registered_actions(self) -> List[str]:
        """
        Get list of registered action names.
        
        Returns:
            List of action names with registered executors
        """
        return list(self._executors.keys())

    def get_stats(self) -> Dict[str, Any]:
        """
        Get async executor statistics.
        
        Returns:
            Dictionary with statistics and governance details
        """
        stats = dict(self._stats)
        stats["governance"] = self._governor.get_stats()
        return stats

    def reset_circuit_breaker(self, tool_name: str) -> None:
        """
        Reset circuit breaker for a specific tool.
        
        Args:
            tool_name: Name of the tool
        """
        # Circuit breaker control is owned by governor in Step-2.
        return None

    def configure_circuit_breaker(self, tool_name: str, **kwargs) -> None:
        """
        Configure circuit breaker for a specific tool.
        
        Args:
            tool_name: Name of the tool
            **kwargs: Circuit breaker configuration parameters
        """
        # Circuit breaker control is owned by governor in Step-2.
        return None

    def get_circuit_breaker_stats(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """
        Get statistics for a specific tool's circuit breaker.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            Dictionary with statistics, or None if not found
        """
        governance_stats = self._governor.get_stats()
        breaker_stats = governance_stats.get("circuit_breakers", {})
        if tool_name in breaker_stats:
            return breaker_stats[tool_name]
        return None


class SimpleAsyncActionExecutor(BaseAsyncActionExecutor):
    """
    Simple async executor that wraps an async function.
    
    This executor allows easy registration of async Python functions
    as action handlers without creating a full class.
    
    Example:
        >>> async def fetch_weather(inputs, memory, token):
        ...     # Use async API
        ...     async with httpx.AsyncClient() as client:
        ...         response = await client.get("...")
        ...         return response.json()
        >>> 
        >>> executor = SimpleAsyncActionExecutor(spec, fetch_weather)
    """

    def __init__(
            self,
            action_spec: ActionSpec,
            async_handler: callable
    ):
        """
        Initialize simple async executor.
        
        Args:
            action_spec: The specification for this action
            async_handler: The async function to call when executing
        """
        self.action_spec = action_spec
        self.async_handler = async_handler

    async def async_execute(
            self,
            action: Action,
            memory: Dict[str, Any],
            token: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Execute action by calling async handler function.
        
        Args:
            action: The action to execute
            memory: Current memory state
            token: Optional cancellation token for cooperative cancellation
            
        Returns:
            Dictionary of outputs to be merged into memory
        """
        try:
            result = await self.async_handler(action.inputs, memory, token)

            if result is None:
                return {}

            # Ensure result is a dictionary
            if not isinstance(result, dict):
                raise ExecutionError(
                    f"Async handler for {self.action_spec.name} must return a dict or None, "
                    f"but got {type(result).__name__}"
                )

            return result

        except Exception as e:
            logger.error(f"Error in simple async executor: {e}", exc_info=True)
            raise

    def can_execute(self, action: Action, memory: Dict[str, Any]) -> bool:
        """
        Check if this executor can handle the action.
        
        Args:
            action: The action to check
            memory: Current memory state
            
        Returns:
            True if action spec matches
        """
        return action.spec.name == self.action_spec.name
