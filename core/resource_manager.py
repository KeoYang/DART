"""
Resource Manager for Agent SDK (Phase 2).

This module provides resource management with asyncio.Semaphore
for concurrency control and TokenBucket for rate limiting.

Key features:
- asyncio.Semaphore for concurrency control
- TokenBucket algorithm for rate limiting
- Metrics integration (lightweight observability)
- Per-Agent resource isolation

Architecture: MERGED-STEPS-GLM-FINAL.md Phase 2.2
"""

import asyncio
import time
import logging
import threading
from typing import Dict, Optional, Any
from dataclasses import dataclass

from .metrics import MetricsRegistry

logger = logging.getLogger("agent_sdk.resource_manager")


@dataclass
class TokenBucketConfig:
    """Token bucket configuration."""
    
    capacity: float = 10.0  # Maximum tokens
    refill_rate: float = 1.0  # Tokens per second


class TokenBucket:
    """
    Token bucket rate limiter.
    
    Uses the token bucket algorithm for rate limiting.
    
    Algorithm:
    - Bucket has a fixed capacity
    - Tokens are added at a fixed rate
    - Each request consumes one token
    - Requests are blocked if bucket is empty
    
    Example:
        >>> bucket = TokenBucket(capacity=10, refill_rate=1.0)
        >>> 
        >>> if bucket.acquire():
        ...     # Request allowed
        ...     pass
    """
    
    def __init__(self, capacity: float = 10.0, refill_rate: float = 1.0):
        """
        Initialize token bucket.
        
        Args:
            capacity: Maximum tokens
            refill_rate: Tokens per second
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.time()
        self._lock = threading.Lock()
    
    def acquire(self, tokens: float = 1.0) -> bool:
        """
        Acquire tokens from bucket.
        
        Args:
            tokens: Number of tokens to acquire
            
        Returns:
            True if tokens acquired, False otherwise
        """
        with self._lock:
            # Refill tokens
            now = time.time()
            elapsed = now - self.last_refill
            refill = elapsed * self.refill_rate
            
            self.tokens = min(self.capacity, self.tokens + refill)
            self.last_refill = now
            
            # Check if enough tokens
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            
            return False
    
    def wait_for_token(self, timeout: Optional[float] = None) -> bool:
        """
        Wait until a token is available.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if token acquired, False if timeout
        """
        start = time.time()
        
        while True:
            if self.acquire():
                return True
            
            if timeout is not None:
                elapsed = time.time() - start
                if elapsed >= timeout:
                    return False
            
            # Sleep a bit before retrying
            time.sleep(0.1)

    async def wait_for_token_async(self, timeout: Optional[float] = None) -> bool:
        """
        Async wait until a token is available.

        This avoids blocking the event loop when rate-limit waiting happens
        inside async execution chains.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            True if token acquired, False if timeout
        """
        start = time.time()

        while True:
            if self.acquire():
                return True

            if timeout is not None:
                elapsed = time.time() - start
                if elapsed >= timeout:
                    return False

            # Yield control to event loop instead of blocking sleep.
            await asyncio.sleep(0.1)
    
    def get_tokens(self) -> float:
        """
        Get current token count.
        
        Returns:
            Current token count
        """
        with self._lock:
            # Refill tokens first
            now = time.time()
            elapsed = now - self.last_refill
            refill = elapsed * self.refill_rate
            
            self.tokens = min(self.capacity, self.tokens + refill)
            self.last_refill = now
            
            return self.tokens


class ResourceManager:
    """
    Resource manager for Agent SDK.
    
    Provides:
    - Concurrency control via asyncio.Semaphore
    - Rate limiting via TokenBucket
    - Metrics integration
    
    Example:
        >>> manager = ResourceManager(
        ...     max_concurrent_agents=10,
        ...     max_concurrent_actions=5
        ... )
        >>> 
        >>> async with manager.acquire_concurrency("agent_name"):
        ...     # Execute action with concurrency control
        ...     pass
    """
    
    def __init__(
        self,
        max_concurrent_agents: int = 10,
        max_concurrent_actions: int = 5,
        enable_rate_limiting: bool = True,
        rate_limit_config: Optional[TokenBucketConfig] = None,
        enable_metrics: bool = True
    ):
        """
        Initialize resource manager.
        
        Args:
            max_concurrent_agents: Maximum concurrent agents
            max_concurrent_actions: Maximum concurrent actions per agent
            enable_rate_limiting: Enable rate limiting
            rate_limit_config: Token bucket configuration
            enable_metrics: Enable metrics collection
        """
        self.max_concurrent_agents = max_concurrent_agents
        self.max_concurrent_actions = max_concurrent_actions
        self.enable_rate_limiting = enable_rate_limiting
        
        # Per-agent concurrency control
        self._agent_semaphores: Dict[str, asyncio.Semaphore] = {}
        self._semaphore_lock = asyncio.Lock()
        self._bucket_lock = threading.Lock()
        
        # Rate limiting
        if enable_rate_limiting:
            if rate_limit_config is None:
                rate_limit_config = TokenBucketConfig(
                    capacity=10.0,
                    refill_rate=1.0
                )
            self._token_buckets: Dict[str, TokenBucket] = {}
            self._default_rate_limit = rate_limit_config
        else:
            self._token_buckets = None
            self._default_rate_limit = None
        
        # Metrics (P1-18 lightweight)
        self.enable_metrics = enable_metrics
        if enable_metrics:
            self._init_metrics()
        
        logger.info(
            f"Initialized ResourceManager: "
            f"max_agents={max_concurrent_agents}, "
            f"max_actions={max_concurrent_actions}, "
            f"rate_limiting={enable_rate_limiting}"
        )
    
    def _init_metrics(self):
        """Initialize metrics."""
        registry = MetricsRegistry.get_instance()
        
        # Concurrency metrics
        self._active_agents = registry.gauge(
            name="resource_manager_active_agents",
            description="Number of active agents",
            labels=["agent_name"]
        )
        
        self._active_actions = registry.gauge(
            name="resource_manager_active_actions",
            description="Number of active actions per agent",
            labels=["agent_name"]
        )
        
        self._blocked_requests = registry.counter(
            name="resource_manager_blocked_requests_total",
            description="Total number of blocked requests",
            labels=["reason", "agent_name"]
        )
        
        if self.enable_rate_limiting:
            self._token_bucket_tokens = registry.gauge(
                name="resource_manager_token_bucket_tokens",
                description="Available tokens in rate limiter",
                labels=["agent_name"]
            )
    
    async def acquire_concurrency(
        self,
        agent_name: str,
        timeout: Optional[float] = None
    ) -> 'ConcurrencyContext':
        """
        Acquire concurrency control for an agent.
        
        Args:
            agent_name: Name of the agent
            timeout: Optional timeout in seconds
            
        Returns:
            ConcurrencyContext for the agent
            
        Raises:
            asyncio.TimeoutError: If timeout is reached
        """
        # Get or create semaphore for agent
        async with self._semaphore_lock:
            if agent_name not in self._agent_semaphores:
                self._agent_semaphores[agent_name] = asyncio.Semaphore(
                    self.max_concurrent_actions
                )
                logger.debug(f"Created semaphore for agent: {agent_name}")
            
            semaphore = self._agent_semaphores[agent_name]
        
        # Return a context manager that acquires on __aenter__
        class ConcurrencyContext:
            def __init__(self, sem: asyncio.Semaphore, manager: 'ResourceManager', name: str):
                self.sem = sem
                self.manager = manager
                self.name = name
                self._acquired = False
                self._timeout = timeout
            
            async def __aenter__(self):
                try:
                    # Acquire semaphore in __aenter__
                    await asyncio.wait_for(self.sem.acquire(), timeout=self._timeout)
                    self._acquired = True
                    logger.debug(f"Acquired concurrency for agent: {self.name}")
                    
                    # Update metrics
                    if self.manager.enable_metrics:
                        self.manager._active_actions.inc(labels={"agent_name": self.name})
                    
                    return self.sem
                    
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Concurrency acquisition timeout for agent: {self.name} "
                        f"(timeout={self._timeout}s)"
                    )
                    
                    # Update metrics
                    if self.manager.enable_metrics:
                        self.manager._blocked_requests.inc(
                            labels={"reason": "concurrency_timeout", "agent_name": self.name}
                        )
                    
                    raise
            
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                if self._acquired:
                    self.sem.release()
                    if self.manager.enable_metrics:
                        self.manager._active_actions.dec(labels={"agent_name": self.name})
                    logger.debug(f"Released concurrency for agent: {self.name}")
                return False
        
        return ConcurrencyContext(semaphore, self, agent_name)
    
    def check_rate_limit(self, agent_name: str) -> bool:
        """
        Check if request is allowed by rate limiter.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            True if allowed, False otherwise
        """
        if not self.enable_rate_limiting:
            return True
        
        bucket = self._get_or_create_bucket(agent_name)
        if bucket is None:
            return True
        
        # Try to acquire token
        allowed = bucket.acquire()
        
        if not allowed:
            logger.warning(
                f"Rate limit exceeded for agent: {agent_name}"
            )
            
            # Update metrics
            if self.enable_metrics:
                self._blocked_requests.inc(
                    labels={"reason": "rate_limit", "agent_name": agent_name}
                )
        
        # Update metrics
        if self.enable_metrics:
            tokens = bucket.get_tokens()
            self._token_bucket_tokens.set(
                value=tokens,
                labels={"agent_name": agent_name}
            )
        
        return allowed
    
    async def wait_for_rate_limit(
        self,
        agent_name: str,
        timeout: Optional[float] = None
    ) -> bool:
        """
        Wait until request is allowed by rate limiter.
        
        Args:
            agent_name: Name of the agent
            timeout: Optional timeout in seconds
            
        Returns:
            True if allowed, False if timeout
        """
        if not self.enable_rate_limiting:
            return True
        
        bucket = self._get_or_create_bucket(agent_name)
        if bucket is None:
            return True
        
        # Wait for token without blocking the event loop.
        allowed = await bucket.wait_for_token_async(timeout=timeout)
        
        if not allowed:
            logger.warning(
                f"Rate limit timeout for agent: {agent_name} "
                f"(timeout={timeout}s)"
            )
            
            # Update metrics
            if self.enable_metrics:
                self._blocked_requests.inc(
                    labels={"reason": "rate_limit_timeout", "agent_name": agent_name}
                )
        
        # Update metrics
        if self.enable_metrics:
            tokens = bucket.get_tokens()
            self._token_bucket_tokens.set(
                value=tokens,
                labels={"agent_name": agent_name}
            )
        
        return allowed
    
    def configure_rate_limit(
        self,
        agent_name: str,
        capacity: Optional[float] = None,
        refill_rate: Optional[float] = None
    ):
        """
        Configure rate limit for an agent.
        
        Args:
            agent_name: Name of the agent
            capacity: Maximum tokens
            refill_rate: Tokens per second
        """
        if not self.enable_rate_limiting:
            logger.warning("Rate limiting is not enabled")
            return
        
        if capacity is None:
            capacity = self._default_rate_limit.capacity
        if refill_rate is None:
            refill_rate = self._default_rate_limit.refill_rate

        with self._bucket_lock:
            self._token_buckets[agent_name] = TokenBucket(
                capacity=capacity,
                refill_rate=refill_rate
            )
        
        logger.info(
            f"Configured rate limit for agent: {agent_name} "
            f"(capacity={capacity}, refill_rate={refill_rate})"
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get resource manager statistics.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            "max_concurrent_agents": self.max_concurrent_agents,
            "max_concurrent_actions": self.max_concurrent_actions,
            "active_agents": len(self._agent_semaphores),
            "enable_rate_limiting": self.enable_rate_limiting,
        }
        
        if self.enable_metrics and hasattr(self._blocked_requests, '_values'):
            # Sum all blocked requests across all label combinations
            stats["blocked_requests"] = sum(self._blocked_requests._values.values())
        else:
            stats["blocked_requests"] = 0.0
        
        return stats
    
    def reset(self):
        """
        Reset resource manager state.
        
        Clears all semaphores and token buckets.
        """
        self._agent_semaphores.clear()
        if self._token_buckets is not None:
            with self._bucket_lock:
                self._token_buckets.clear()
        logger.info("Reset resource manager state")

    def _get_or_create_bucket(self, agent_name: str) -> Optional[TokenBucket]:
        """
        Get or create per-agent token bucket under a sync lock.

        check_rate_limit() is synchronous and may be called concurrently by
        multiple threads, so bucket dictionary access must be thread-safe.
        """
        if not self.enable_rate_limiting:
            return None
        if self._token_buckets is None or self._default_rate_limit is None:
            return None

        with self._bucket_lock:
            bucket = self._token_buckets.get(agent_name)
            if bucket is None:
                bucket = TokenBucket(
                    capacity=self._default_rate_limit.capacity,
                    refill_rate=self._default_rate_limit.refill_rate
                )
                self._token_buckets[agent_name] = bucket
            return bucket
