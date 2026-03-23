"""
Circuit breaker pattern for fault tolerance.

This module implements a circuit breaker that prevents
cascading failures by stopping requests to failing tools.

Key characteristics:
- Per-tool circuit breakers with independent state management
- Three states: CLOSED, OPEN, HALF_OPEN
- Automatic recovery mechanism
- Detailed statistics and monitoring
- P0-6 Phase 3: Semaphore-based concurrency control for resource management
"""

import time
from enum import Enum
from typing import Optional, Dict, Any
import logging
import threading

logger = logging.getLogger("agent_sdk.circuit_breaker")


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation, requests pass through
    OPEN = "open"          # Failing, requests are blocked
    HALF_OPEN = "half_open"  # Testing recovery, limited requests allowed


class CircuitBreaker:
    """
    Circuit breaker for fault tolerance.
    
    Prevents cascading failures by blocking requests to
    services that are experiencing failures.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Circuit is open, requests are blocked until recovery timeout
    - HALF_OPEN: Testing if service has recovered, limited requests allowed
    
    Example:
        >>> breaker = CircuitBreaker(
        ...     failure_threshold=3,
        ...     timeout=30.0,
        ...     recovery_timeout=60.0
        ... )
        >>> 
        >>> # Record a failure
        >>> breaker.record_failure()
        >>> 
        >>> # Check if request is allowed
        >>> if breaker.allow_request():
        ...     # Execute request
        ...     result = execute_tool()
        ...     if result.is_success():
        ...         breaker.record_success()
        ...     else:
        ...         breaker.record_failure()
    """
    
    def __init__(
        self,
        failure_threshold: int = 3,
        timeout: float = 30.0,
        recovery_timeout: float = 60.0,
        half_open_max_calls: int = 5,
        max_concurrent: int = 10  # P0-6 Phase 3: 最大并发数限制
    ):
        """
        Initialize circuit breaker.
        
        P0-6 Phase 3: 添加信号量控制并发
        
        Args:
            failure_threshold: Number of consecutive failures before opening
            timeout: Timeout in seconds for individual requests
            recovery_timeout: How long to wait before attempting recovery (in OPEN state)
            half_open_max_calls: Max requests allowed in HALF_OPEN state before deciding
            max_concurrent: Maximum number of concurrent requests allowed (P0-6 Phase 3)
        """
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.max_concurrent = max_concurrent
        
        # State tracking
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = 0.0
        self.half_open_call_count = 0
        
        # Statistics
        self.total_requests = 0
        self.total_failures = 0
        self.total_timeouts = 0
        self.concurrent_requests = 0  # P0-6 Phase 3: 当前并发请求数
        self.max_concurrent_reached = 0  # P0-6 Phase 3: 达到并发的次数
        
        # Thread safety
        self._lock = threading.Lock()
        
        # P0-6 Phase 3: 信号量控制并发
        self._semaphore = threading.Semaphore(max_concurrent)
        
    def allow_request(self) -> bool:
        """
        Check if a request should be allowed.
        
        P0-6 Phase 3: 使用信号量控制并发
        
        Returns:
            True if request is allowed, False otherwise
        """
        # P0-6 Phase 3: 首先检查并发限制（信号量）
        # 使用非阻塞方式尝试获取信号量
        if not self._semaphore.acquire(blocking=False):
            # 并发限制达到，拒绝请求
            with self._lock:
                self.max_concurrent_reached += 1
                logger.debug(
                    f"Circuit breaker: Concurrent limit reached ({self.max_concurrent}), "
                    f"rejecting request"
                )
            return False
        
        should_allow = False
        try:
            with self._lock:
                self.concurrent_requests += 1
                self.total_requests += 1

                if self.state == CircuitState.CLOSED:
                    should_allow = True
                elif self.state == CircuitState.OPEN:
                    # Check if recovery timeout has passed
                    if time.time() - self.last_failure_time >= self.recovery_timeout:
                        # Transition to HALF_OPEN to test recovery
                        self.state = CircuitState.HALF_OPEN
                        self.half_open_call_count = 0
                        logger.info(
                            f"Circuit breaker: Transitioning to HALF_OPEN "
                            f"(after {self.recovery_timeout}s cooldown)"
                        )
                        should_allow = True
                elif self.state == CircuitState.HALF_OPEN:
                    # Allow limited requests to test recovery
                    if self.half_open_call_count < self.half_open_max_calls:
                        self.half_open_call_count += 1
                        should_allow = True
                    else:
                        # Too many test requests, go back to OPEN
                        self.state = CircuitState.OPEN
                        self.last_failure_time = time.time()
        except Exception:
            # 如果状态检查失败，释放信号量
            self._release_semaphore()
            raise

        if not should_allow:
            self._release_semaphore()
        return should_allow
    
    def _release_semaphore(self) -> None:
        """
        P0-6 Phase 3: 释放信号量
        
        线程安全地释放信号量并减少并发计数
        """
        should_release = False
        with self._lock:
            if self.concurrent_requests > 0:
                self.concurrent_requests -= 1
                should_release = True
        if should_release:
            self._semaphore.release()
    
    def record_success(self) -> None:
        """
        Record a successful request.
        
        Resets failure count and may close the circuit.
        
        P0-6 Phase 3: 释放信号量
        """
        try:
            with self._lock:
                self.success_count += 1
                self.failure_count = 0
                
                if self.state == CircuitState.HALF_OPEN:
                    # Recovery successful, close the circuit
                    self.state = CircuitState.CLOSED
                    logger.info(
                        f"Circuit breaker: Recovery successful, "
                        f"circuit CLOSED (after {self.half_open_call_count} test calls)"
                    )
                
                logger.debug(
                    f"Circuit breaker: Success recorded, "
                    f"state={self.state.value}, failures={self.failure_count}"
                )
        finally:
            # P0-6 Phase 3: 无论成功与否，都释放信号量
            self._release_semaphore()
    
    def record_failure(self, is_timeout: bool = False) -> None:
        """
        Record a failed request.
        
        May open the circuit if threshold is reached.
        
        P0-6 Phase 3: 释放信号量
        
        Args:
            is_timeout: Whether the failure was due to timeout
        """
        try:
            with self._lock:
                self.total_failures += 1
                self.failure_count += 1
                self.last_failure_time = time.time()
                
                if is_timeout:
                    self.total_timeouts += 1
                
                if self.failure_count >= self.failure_threshold:
                    if self.state != CircuitState.OPEN:
                        self.state = CircuitState.OPEN
                        logger.warning(
                            f"Circuit breaker: Threshold reached ({self.failure_threshold}), "
                            f"circuit OPEN. Requests will be blocked for {self.recovery_timeout}s"
                        )
                
                logger.debug(
                    f"Circuit breaker: Failure recorded, "
                    f"state={self.state.value}, failures={self.failure_count}/{self.failure_threshold}"
                )
        finally:
            # P0-6 Phase 3: 无论成功与否，都释放信号量
            self._release_semaphore()
    
    def reset(self) -> None:
        """Reset circuit breaker to initial state.
        
        P0-6 Phase 3: 重置并发计数
        """
        with self._lock:
            self.state = CircuitState.CLOSED
            self.failure_count = 0
            self.success_count = 0
            self.last_failure_time = 0.0
            self.half_open_call_count = 0
            self.concurrent_requests = 0
            self.max_concurrent_reached = 0
            logger.info("Circuit breaker: Reset to CLOSED state")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get circuit breaker statistics.
        
        P0-6 Phase 3: 包含并发统计信息
        
        Returns:
            Dictionary with statistics
        """
        with self._lock:
            return {
                "state": self.state.value,
                "failure_count": self.failure_count,
                "success_count": self.success_count,
                "total_requests": self.total_requests,
                "total_failures": self.total_failures,
                "total_timeouts": self.total_timeouts,
                "failure_rate": (
                    self.total_failures / self.total_requests
                    if self.total_requests > 0 else 0.0
                ),
                "last_failure_time": self.last_failure_time,
                "max_concurrent": self.max_concurrent,  # P0-6 Phase 3
                "concurrent_requests": self.concurrent_requests,  # P0-6 Phase 3
                "max_concurrent_reached": self.max_concurrent_reached  # P0-6 Phase 3
            }
    
    @property
    def is_open(self) -> bool:
        """Check if circuit is open (blocking requests).
        
        Backward compatibility property.
        """
        with self._lock:
            return self.state == CircuitState.OPEN
    
    @property
    def is_closed(self) -> bool:
        """Check if circuit is closed (allowing requests).
        
        Backward compatibility property.
        """
        with self._lock:
            return self.state == CircuitState.CLOSED
    
    @property
    def is_half_open(self) -> bool:
        """Check if circuit is half open (testing recovery).
        
        Backward compatibility property.
        """
        with self._lock:
            return self.state == CircuitState.HALF_OPEN
    
    def __repr__(self) -> str:
        return (
            f"CircuitBreaker(state={self.state.value}, "
            f"failures={self.failure_count}/{self.failure_threshold})"
        )


class CircuitBreakerRegistry:
    """
    Registry for managing circuit breakers per tool.
    
    Each tool gets its own circuit breaker with independent
    failure tracking and state management.
    """
    
    def __init__(
        self,
        default_failure_threshold: int = 3,
        default_timeout: float = 30.0,
        default_recovery_timeout: float = 60.0,
        default_half_open_max_calls: int = 5,
        default_max_concurrent: int = 10  # P0-6 Phase 3: 默认并发限制
    ):
        """
        Initialize registry.
        
        P0-6 Phase 3: 添加默认并发限制参数
        
        Args:
            default_failure_threshold: Default failure threshold
            default_timeout: Default timeout for requests
            default_recovery_timeout: Default recovery timeout
            default_half_open_max_calls: Default max calls in HALF_OPEN state
            default_max_concurrent: Default maximum concurrent requests (P0-6 Phase 3)
        """
        self.default_failure_threshold = default_failure_threshold
        self.default_timeout = default_timeout
        self.default_recovery_timeout = default_recovery_timeout
        self.default_half_open_max_calls = default_half_open_max_calls
        self.default_max_concurrent = default_max_concurrent  # P0-6 Phase 3
        
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()
    
    def get_breaker(
        self,
        tool_name: str,
        create_if_missing: bool = True
    ) -> Optional[CircuitBreaker]:
        """
        Get circuit breaker for a tool.
        
        P0-6 Phase 3: 创建时使用默认并发限制
        
        Args:
            tool_name: Name of the tool
            create_if_missing: Create new breaker if not exists
            
        Returns:
            CircuitBreaker instance or None
        """
        with self._lock:
            if tool_name not in self._breakers:
                if not create_if_missing:
                    return None
                
                # Create new breaker with default settings
                self._breakers[tool_name] = CircuitBreaker(
                    failure_threshold=self.default_failure_threshold,
                    timeout=self.default_timeout,
                    recovery_timeout=self.default_recovery_timeout,
                    half_open_max_calls=self.default_half_open_max_calls,
                    max_concurrent=self.default_max_concurrent  # P0-6 Phase 3
                )
            
            return self._breakers[tool_name]
    
    def configure_breaker(
        self,
        tool_name: str,
        **kwargs
    ) -> None:
        """
        Configure circuit breaker for a specific tool.
        
        Args:
            tool_name: Name of the tool
            **kwargs: Configuration parameters (failure_threshold, timeout, etc.)
        """
        with self._lock:
            breaker = CircuitBreaker(**kwargs)
            self._breakers[tool_name] = breaker
            logger.info(f"Circuit breaker: Configured breaker for tool '{tool_name}' with {kwargs}")
    
    def reset_breaker(self, tool_name: str) -> None:
        """
        Reset circuit breaker for a tool.
        
        Args:
            tool_name: Name of the tool
        """
        with self._lock:
            if tool_name in self._breakers:
                self._breakers[tool_name].reset()
                logger.info(f"Circuit breaker: Reset breaker for tool '{tool_name}'")
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get statistics for all circuit breakers.
        
        Returns:
            Dictionary mapping tool names to stats
        """
        with self._lock:
            return {
                tool_name: breaker.get_stats()
                for tool_name, breaker in self._breakers.items()
            }
    
    def get_all_breaker_names(self) -> list:
        """
        Get list of all registered breaker names.
        
        Returns:
            List of tool names with registered breakers
        """
        with self._lock:
            return list(self._breakers.keys())
    
    def remove_breaker(self, tool_name: str) -> bool:
        """
        Remove a circuit breaker from the registry.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            True if breaker was removed, False if not found
        """
        with self._lock:
            if tool_name in self._breakers:
                del self._breakers[tool_name]
                logger.info(f"Circuit breaker: Removed breaker for tool '{tool_name}'")
                return True
            return False
    
    def reset_all(self) -> None:
        """Reset all circuit breakers to initial state."""
        with self._lock:
            for breaker in self._breakers.values():
                breaker.reset()
            logger.info(f"Circuit breaker: Reset all {len(self._breakers)} breakers")
    
    def clear_all(self) -> None:
        """Remove all circuit breakers from the registry."""
        with self._lock:
            count = len(self._breakers)
            self._breakers.clear()
            logger.info(f"Circuit breaker: Cleared all {count} breakers")
