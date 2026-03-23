"""
Action execution abstraction.

This module defines Executor interface responsible for
actually executing actions chosen by the planner.

Key characteristics:
- Deterministic and side-effectful.
- No decision-making logic.
- Returns structured outputs to be merged into memory.

Executor implementations may:
- Call external APIs.
- Invoke local services.
- Interact with hardware or OS.

Separation of concerns:
- Planner decides WHAT to do.
- Executor decides HOW to do it.
"""

from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
import threading
import time

from .action import Action, ActionSpec, BaseActionExecutor, ActionExecutionResult
from .exceptions import ExecutionError
from .cancellation import CancellationToken
from .governance import (
    ResourceGovernor,
    NullResourceGovernor,
)

logger = logging.getLogger("agent_sdk.executor")


class Executor:
    """
    Executor for running actions behind a unified governance admission.
    
    This executor maintains a registry of action executors and
    delegates execution to the appropriate handler.
    
    Key properties:
    - Single admission entry: governor.admit()
    - Execution-only responsibility after admission passes
    - Structured success/failure feedback to governor
    """
    
    def __init__(
        self,
        default_timeout: float = 30.0,
        max_workers: int = 4,
        enable_circuit_breaker: bool = True,  # Reserved for backward compatibility
        circuit_breaker_config: Optional[Dict[str, Any]] = None,
        circuit_breaker_registry: Optional[Any] = None,
        governor: Optional[ResourceGovernor] = None,
        agent_name: Optional[str] = None,
    ):
        """
        Initialize executor.
        
        Args:
            default_timeout: Default timeout in seconds for tool execution
            max_workers: Maximum number of worker threads for the thread pool
            enable_circuit_breaker: Reserved for backward compatibility
            circuit_breaker_config: Reserved for backward compatibility
            circuit_breaker_registry: Reserved for backward compatibility
            governor: Optional resource governor
            agent_name: Optional agent name for governance admission
        """
        self._executors: Dict[str, BaseActionExecutor] = {}
        self._timeouts: Dict[str, float] = {}
        self.default_timeout = default_timeout
        self._governor: ResourceGovernor = governor or NullResourceGovernor()
        self._agent_name = agent_name

        # Reuse a global thread pool to avoid frequent creation/destruction overhead
        self._thread_pool = ThreadPoolExecutor(max_workers=max_workers)
        # Compatibility placeholders (no direct circuit-breaker logic in Executor)
        self.enable_circuit_breaker = enable_circuit_breaker
        self.circuit_breaker_config = circuit_breaker_config or {}
        self._circuit_breaker_registry = circuit_breaker_registry
        
        # Statistics
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "timeout_executions": 0,
            "blocked_by_governor": 0,
        }
        
        # 资源管理标志
        self._is_shutdown = False

    def configure_governance(
        self,
        governor: ResourceGovernor,
        agent_name: Optional[str]
    ) -> None:
        """Configure governance admission after initialization."""
        self._governor = governor
        self._agent_name = agent_name
    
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
            executor: The executor instance
            timeout: Optional timeout in seconds for this specific action
        """
        self._executors[action_name] = executor
        if timeout is not None:
            self._timeouts[action_name] = timeout
    
    def execute(
        self,
        action: Action,
        memory: Dict[str, Any]
    ) -> ActionExecutionResult:
        """
        Execute an action with circuit breaker protection.
        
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

        # 1.5. Unified governance admission
        if self._agent_name:
            decision = self._governor.admit(
                agent_name=self._agent_name,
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
        
        executor = self._executors[action_name]
        
        # 3. Validate action inputs
        if not action.validate_inputs(memory):
            missing = action.get_missing_inputs(memory)
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=f"Missing required inputs: {missing}"
            )
        
        # 4. Get timeout for this action
        timeout = self._timeouts.get(action_name, self.default_timeout)
        
        # 5. Safe execution with timeout and cancellation token
        try:
            # Create a cancellation token for this execution
            token = CancellationToken()
            
            # Use the global thread pool to enforce timeout
            future = self._thread_pool.submit(
                self._execute_internal,
                action,
                memory,
                executor,
                token
            )
            
            try:
                # Wait for completion with timeout
                action_output = future.result(timeout=timeout)
                self._stats["successful_executions"] += 1
                if self._agent_name:
                    self._governor.report_success(
                        agent_name=self._agent_name,
                        action_name=action_name
                    )
                
            except FuturesTimeoutError:
                # 【核心】：触发超时时，不杀线程，而是标记 token 为已取消
                token.cancel()
                self._stats["timeout_executions"] += 1
                if self._agent_name:
                    self._governor.report_failure(
                        agent_name=self._agent_name,
                        action_name=action_name,
                        error=f"Tool execution timeout after {timeout}s",
                        is_timeout=True
                    )
                
                return ActionExecutionResult.tool_error(
                    tool_name=action_name,
                    message=f"Tool execution timeout after {timeout}s"
                )
                    
            # 6. 归一化处理 (Normalization)
            if isinstance(action_output, ActionExecutionResult):
                # 如果工具已经返回了标准对象，直接使用
                # 可以在这里做二次检查，确保 tool_name 一致
                if not action_output.tool_name:
                    action_output.tool_name = action_name
                return action_output

            elif isinstance(action_output, dict):
                # 如果工具偷懒只返回了 dict，我们帮它封装成 OK
                return ActionExecutionResult.tool_ok(
                    tool_name=action_name,
                    data=action_output
                )

            else:
                # 返回了非法类型
                return ActionExecutionResult.tool_error(
                    tool_name=action_name,
                    message=f"Tool returned invalid type: {type(action_output)}"
                )
                    
        except Exception as e:
            logger.error(f"Error executing action {action_name}: {str(e)}", exc_info=True)
            self._stats["failed_executions"] += 1
            if self._agent_name:
                self._governor.report_failure(
                    agent_name=self._agent_name,
                    action_name=action_name,
                    error=str(e),
                    is_timeout=False
                )
            
            return ActionExecutionResult.tool_error(
                tool_name=action_name,
                message=str(e)
            )
    
    def _execute_internal(
        self,
        action: Action,
        memory: Dict[str, Any],
        executor: BaseActionExecutor,
        token: CancellationToken
    ) -> Any:
        """
        Internal method to execute action without timeout wrapper.
        
        This method is called in a separate thread by the execute method.
        
        Args:
            action: The action to execute
            memory: Current memory state
            executor: The executor to use
            token: Cancellation token for cooperative cancellation
            
        Returns:
            Raw output from executor
        """
        try:
            # Try to pass token to executor (if it supports it)
            return executor.execute(action, memory, token)
        except TypeError:
            # Executor doesn't support token, call without it
            # This maintains backward compatibility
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
        Get executor statistics.
        """
        stats = dict(self._stats)
        if self._agent_name:
            stats["governance"] = self._governor.get_stats()
        return stats
    
    def reset_circuit_breaker(self, tool_name: str) -> None:
        """
        Reset circuit breaker for a specific tool.
        
        This can be used to manually reset a circuit breaker after
        resolving the underlying issue.
        
        Args:
            tool_name: Name of tool
        
        Example:
            >>> executor.reset_circuit_breaker("problematic_tool")
            >>> # Tool can now accept requests again
        """
        # Circuit breaker control is owned by governor in Step-2.
        return None
    
    def configure_circuit_breaker(
        self,
        tool_name: str,
        **kwargs
    ) -> None:
        """
        Configure circuit breaker for a specific tool.
        
        Allows fine-tuning circuit breaker behavior for specific tools.
        
        Args:
            tool_name: Name of the tool
            **kwargs: Circuit breaker configuration parameters:
                - failure_threshold: Number of failures before opening (default: 3)
                - timeout: Timeout in seconds for requests (default: 30.0)
                - recovery_timeout: Time to wait before recovery (default: 60.0)
                - half_open_max_calls: Max calls in HALF_OPEN state (default: 5)
        
        Example:
            >>> # Configure a risky tool with more lenient settings
            >>> executor.configure_circuit_breaker(
            ...     "unstable_api",
            ...     failure_threshold=5,
            ...     timeout=60.0,
            ...     recovery_timeout=120.0
            ... )
        """
        # Circuit breaker control is owned by governor in Step-2.
        return None
    
    def get_circuit_breaker_stats(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """
        Get statistics for a specific tool's circuit breaker.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            Dictionary with statistics, or None if circuit breaker not found
        
        Example:
            >>> stats = executor.get_circuit_breaker_stats("my_tool")
            >>> print(stats)
            {
                "state": "closed",
                "failure_count": 0,
                "success_count": 10,
                "total_requests": 10,
                "total_failures": 0,
                "total_timeouts": 0,
                "failure_rate": 0.0
            }
        """
        governance_stats = self._governor.get_stats()
        breaker_stats = governance_stats.get("circuit_breakers", {})
        if tool_name in breaker_stats:
            return breaker_stats[tool_name]
        return None
    
    # ============ P0-1-FINAL: 资源生命周期管理 ============
    
    def shutdown(
        self, 
        wait: bool = True, 
        cancel_futures: bool = True,
        timeout: float = 5.0
    ) -> None:
        """
        关闭线程池，释放资源（工业级防卡死机制）。
        
        Args:
            wait: 是否等待任务完成（但在边缘设备上，必须带超时）
            cancel_futures: 是否取消未开始的任务
            timeout: 等待线程退出的超时时间（秒），防止僵尸挂起
        
        Example:
            >>> # 正常关闭
            >>> executor.shutdown(wait=True, timeout=5.0)
            >>> 
            >>> # 强制关闭（车机熄火场景）
            >>> executor.shutdown(wait=False, cancel_futures=True)
        """
        if self._is_shutdown:
            logger.warning("Executor already shutdown")
            return
        
        self._is_shutdown = True
        logger.info(f"Shutting down executor. wait={wait}, timeout={timeout}s")

        # 使用公开 shutdown API，避免依赖 ThreadPoolExecutor 的私有属性。
        if not wait:
            try:
                # Python 3.9+ 支持 cancel_futures
                self._thread_pool.shutdown(wait=False, cancel_futures=cancel_futures)
            except TypeError:
                # 兼容 Python 3.8
                self._thread_pool.shutdown(wait=False)
        else:
            shutdown_error: Optional[Exception] = None

            def _blocking_shutdown() -> None:
                nonlocal shutdown_error
                try:
                    try:
                        self._thread_pool.shutdown(wait=True, cancel_futures=cancel_futures)
                    except TypeError:
                        self._thread_pool.shutdown(wait=True)
                except Exception as exc:
                    shutdown_error = exc

            timeout_seconds = max(0.0, timeout)
            shutdown_thread = threading.Thread(
                target=_blocking_shutdown,
                name=f"ExecutorShutdown-{id(self)}",
                daemon=True
            )
            shutdown_thread.start()
            shutdown_thread.join(timeout=timeout_seconds)

            if shutdown_thread.is_alive():
                logger.error(
                    f"Executor shutdown timed out after {timeout_seconds}s! "
                    f"Pool will continue shutdown in background."
                )

            if shutdown_error is not None:
                logger.error(f"Error during executor shutdown: {shutdown_error}")
        
        # 第三步：统计信息
        stats = self.get_stats()
        logger.info(
            f"Executor shutdown complete. "
            f"total={stats['total_executions']}, "
            f"success={stats['successful_executions']}, "
            f"failed={stats['failed_executions']}, "
            f"timeout={stats['timeout_executions']}"
        )
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出（快速关闭，不等待）"""
        self.shutdown(wait=False, cancel_futures=False)
        return False
    
    @property
    def is_shutdown(self) -> bool:
        """检查 Executor 是否已关闭"""
        return self._is_shutdown


class SimpleActionExecutor(BaseActionExecutor):
    """
    Simple executor that wraps a function.
    
    This executor allows easy registration of Python functions
    as action handlers without creating a full class.
    """
    
    def __init__(
        self,
        action_spec: ActionSpec,
        handler: callable
    ):
        """
        Initialize simple executor.
        
        Args:
            action_spec: The specification for this action

            handler: The function to call when executing this action
        """
        self.action_spec = action_spec
        self.handler = handler
    
    def execute(
        self,
        action: Action,
        memory: Dict[str, Any],
        token: Optional[CancellationToken] = None
    ) -> Dict[str, Any]:
        """
        Execute action by calling handler function.
        
        Args:
            action: The action to execute
            memory: Current memory state
            token: Optional cancellation token for cooperative cancellation
            
        Returns:
            Dictionary of outputs to be merged into memory
        """
        try:
            # Try to call handler with token (if it supports it)
            result = self.handler(action.inputs, memory, token)
        except TypeError:
            # Handler doesn't support token, call without it
            # This maintains backward compatibility
            result = self.handler(action.inputs, memory)

        if result is None:
            return {}
        
        # Ensure result is a dictionary
        if not isinstance(result, dict):
            raise ExecutionError(
                f"Handler for {self.action_spec.name} must return a dictionary or None, "
                f"but got {type(result).__name__}"
            )
        
        return result
    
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
