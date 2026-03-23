"""
Resource Management and Isolation Mechanism - Phase 1: Core Infrastructure

This module implements the core infrastructure for resource management
and isolation across multiple agents in the system.

Key components:
- ResourceManager: System-level resource manager
- AgentQuota: Agent resource quota configuration
- ResourceConfig: Global resource configuration
- TokenBucket: Token bucket rate limiter
- ResourceMonitor: Resource usage monitor

Design principles:
- Prevent resource exhaustion (CPU, memory, threads)
- Ensure isolation between agents
- Support priority-based resource allocation
- Provide real-time monitoring and statistics
"""

import asyncio
import threading
import time
import logging
from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field
from enum import Enum
import os

logger = logging.getLogger("agent_sdk.resource_manager")

_PSUTIL_MODULE: Optional[Any] = None
_PSUTIL_IMPORT_FAILED = False


def _get_psutil_module() -> Optional[Any]:
    """Lazily import psutil so runtime package can load without optional dependency."""
    global _PSUTIL_MODULE, _PSUTIL_IMPORT_FAILED

    if _PSUTIL_MODULE is not None:
        return _PSUTIL_MODULE
    if _PSUTIL_IMPORT_FAILED:
        return None

    try:
        import psutil as _psutil
    except ImportError:
        _PSUTIL_IMPORT_FAILED = True
        logger.warning(
            "psutil not installed. ResourceManager will use degraded metrics mode. "
            "Install with: pip install psutil"
        )
        return None

    _PSUTIL_MODULE = _psutil
    return _PSUTIL_MODULE


class ResourceType(Enum):
    """Resource types that can be managed"""
    CPU_THREADS = "cpu_threads"
    MEMORY_BYTES = "memory_bytes"
    TOKEN_BUCKET = "token_bucket"


@dataclass
class ResourceConfig:
    """
    Global resource configuration.
    
    Defines the total available resources in the system.
    """
    total_threads: int
    total_memory_bytes: int
    cpu_cores: int = 4
    cpu_frequency_mhz: int = 2000
    is_edge_device: bool = False
    
    @classmethod
    def for_edge_device(cls, cpu_cores: int = 4, ram_gb: int = 2):
        """
        Create config for edge device (e.g., car infotainment system).
        
        Args:
            cpu_cores: Number of CPU cores
            ram_gb: Total RAM in GB
            
        Returns:
            ResourceConfig instance
        """
        # Edge device: conservative limits
        # Use 80% of cores to leave room for OS
        usable_threads = int(cpu_cores * 2 * 0.8)
        # Use 50% of RAM to leave room for OS and other services
        total_memory = int(ram_gb * 1024 * 1024 * 1024 * 0.5)
        
        return cls(
            total_threads=usable_threads,
            total_memory_bytes=total_memory,
            cpu_cores=cpu_cores,
            cpu_frequency_mhz=2000,
            is_edge_device=True
        )
    
    @classmethod
    def for_cloud(cls, vcpus: int = 16, ram_gb: int = 16):
        """
        Create config for cloud environment.
        
        Args:
            vcpus: Number of virtual CPUs
            ram_gb: Total RAM in GB
            
        Returns:
            ResourceConfig instance
        """
        # Cloud: can use more resources
        # Assume 2 threads per vCPU (hyperthreading)
        total_threads = vcpus * 2
        # Use 80% of RAM
        total_memory = int(ram_gb * 1024 * 1024 * 1024 * 0.8)
        
        return cls(
            total_threads=total_threads,
            total_memory_bytes=total_memory,
            cpu_cores=vcpus,
            cpu_frequency_mhz=2500,
            is_edge_device=False
        )
    
    @classmethod
    def from_system(cls, utilization_factor: float = 0.7):
        """
        Auto-detect system resources.
        
        Args:
            utilization_factor: How much of system resources to use (0-1)
            
        Returns:
            ResourceConfig instance
        """
        try:
            psutil_module = _get_psutil_module()
            if psutil_module is None:
                logger.warning("psutil unavailable, using edge-device fallback config")
                return cls.for_edge_device(cpu_cores=4, ram_gb=4)

            # Get actual system resources
            cpu_count = psutil_module.cpu_count(logical=True) or os.cpu_count() or 4
            mem_info = psutil_module.virtual_memory()

            total_threads = int(cpu_count * utilization_factor)
            total_memory = int(mem_info.total * utilization_factor)

            physical_cores = psutil_module.cpu_count(logical=False) or max(1, cpu_count // 2)
            cpu_freq = psutil_module.cpu_freq()
            cpu_frequency_mhz = cpu_freq.current if cpu_freq else 2000

            logger.info(
                f"Auto-detected system resources: "
                f"{cpu_count} CPUs, {mem_info.total / (1024**3):.2f}GB RAM"
            )
            
            return cls(
                total_threads=total_threads,
                total_memory_bytes=total_memory,
                cpu_cores=physical_cores,
                cpu_frequency_mhz=cpu_frequency_mhz,
                is_edge_device=False
            )
        except Exception as e:
            logger.warning(f"Failed to auto-detect system resources: {e}, using defaults")
            return cls.for_edge_device(cpu_cores=4, ram_gb=4)


@dataclass
class AgentQuota:
    """
    Agent resource quota configuration.
    
    Defines how many resources an agent is allowed to use.
    """
    max_threads: int
    max_memory_bytes: int
    max_rate_rpm: int = 60  # Requests per minute
    priority: int = 0  # Higher priority = more resources
    
    @classmethod
    def high_priority(cls, cpu_cores: int = 1, ram_gb: int = 1):
        """High priority quota (e.g., navigation agent)"""
        return cls(
            max_threads=cpu_cores * 2,  # 2 threads per core
            max_memory_bytes=int(ram_gb * 1024 * 1024 * 1024),
            max_rate_rpm=120,  # 2 requests per second
            priority=100
        )
    
    @classmethod
    def medium_priority(cls, cpu_cores: int = 1, ram_gb: int = 0.5):
        """Medium priority quota (e.g., music agent)"""
        return cls(
            max_threads=cpu_cores * 2,
            max_memory_bytes=int(ram_gb * 1024 * 1024 * 1024),
            max_rate_rpm=60,  # 1 request per second
            priority=50
        )
    
    @classmethod
    def low_priority(cls, cpu_cores: int = 1, ram_gb: int = 0.5):
        """Low priority quota (e.g., background tasks)"""
        return cls(
            max_threads=cpu_cores * 2,
            max_memory_bytes=int(ram_gb * 1024 * 1024 * 1024),
            max_rate_rpm=30,  # 0.5 requests per second
            priority=10
        )
    
    @classmethod
    def default(cls):
        """Default quota"""
        return cls(
            max_threads=2,
            max_memory_bytes=256 * 1024 * 1024,  # 256MB
            max_rate_rpm=60,
            priority=50
        )


class TokenBucket:
    """
    Token bucket rate limiter.
    
    Uses token bucket algorithm to limit request rate.
    """
    
    def __init__(
        self,
        capacity: int,
        refill_rate: float,
        initial_tokens: int = None
    ):
        """
        Initialize token bucket.
        
        Args:
            capacity: Maximum number of tokens (bucket size)
            refill_rate: Tokens per second (refill rate)
            initial_tokens: Initial token count (defaults to capacity)
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = initial_tokens if initial_tokens is not None else capacity
        self.last_refill_time = time.time()
        self._lock = threading.Lock()
        
        # Statistics
        self._stats = {
            "total_requests": 0,
            "allowed_requests": 0,
            "denied_requests": 0,
            "tokens_refilled": 0
        }
    
    def try_consume(self, tokens: int = 1) -> bool:
        """
        Try to consume tokens from the bucket.
        
        Args:
            tokens: Number of tokens to consume
            
        Returns:
            True if tokens were consumed, False if not enough tokens
        """
        with self._lock:
            self._refill()
            self._stats["total_requests"] += 1
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                self._stats["allowed_requests"] += 1
                return True
            else:
                self._stats["denied_requests"] += 1
                return False
    
    def _refill(self):
        """Refill tokens based on time elapsed."""
        now = time.time()
        elapsed = now - self.last_refill_time
        tokens_to_add = int(elapsed * self.refill_rate)
        
        if tokens_to_add > 0:
            self.tokens = min(self.capacity, self.tokens + tokens_to_add)
            self._stats["tokens_refilled"] += tokens_to_add
            self.last_refill_time = now
    
    def get_available_tokens(self) -> int:
        """Get current number of available tokens."""
        with self._lock:
            self._refill()
            return self.tokens
    
    def get_stats(self) -> Dict[str, Any]:
        """Get token bucket statistics."""
        with self._lock:
            return {
                "capacity": self.capacity,
                "available_tokens": self.tokens,
                "refill_rate": self.refill_rate,
                "last_refill_time": self.last_refill_time,
                **self._stats
            }
    
    def reset(self):
        """Reset token bucket to initial state."""
        with self._lock:
            self.tokens = self.capacity
            self.last_refill_time = time.time()
            self._stats = {
                "total_requests": 0,
                "allowed_requests": 0,
                "denied_requests": 0,
                "tokens_refilled": 0
            }


class ResourceMonitor:
    """
    Resource usage monitor.
    
    Tracks resource usage and provides statistics.
    """
    
    def __init__(self, monitor_interval: float = 1.0):
        """
        Initialize resource monitor.
        
        Args:
            monitor_interval: Monitoring interval in seconds
        """
        self.monitor_interval = monitor_interval
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        
        # Historical data
        self._history: List[Dict[str, Any]] = []
        self._max_history_size = 3600  # Keep 1 hour of data at 1 second interval
        
        # Current metrics
        self._current_metrics = {
            "cpu_usage_percent": 0.0,
            "memory_usage_bytes": 0,
            "memory_usage_percent": 0.0,
            "thread_count": 0,
            "process_count": 0
        }
    
    def start(self):
        """Start monitoring."""
        if self._running:
            logger.warning("Resource monitor already running")
            return
        
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info("Resource monitor started")
    
    def stop(self):
        """Stop monitoring."""
        if not self._running:
            return
        
        self._running = False
        self._stop_event.set()
        
        if self._thread:
            self._thread.join(timeout=5.0)
        
        logger.info("Resource monitor stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self._running and not self._stop_event.is_set():
            try:
                # Collect metrics
                metrics = self._collect_metrics()
                
                # Update current metrics
                with self._lock:
                    self._current_metrics = metrics
                    self._history.append({
                        **metrics,
                        "timestamp": time.time()
                    })
                    
                    # Trim history
                    if len(self._history) > self._max_history_size:
                        self._history = self._history[-self._max_history_size:]
                
                # Wait for next interval
                self._stop_event.wait(self.monitor_interval)
                
            except Exception as e:
                logger.error(f"Error in resource monitor loop: {e}", exc_info=True)
    
    def _collect_metrics(self) -> Dict[str, Any]:
        """Collect current system metrics."""
        try:
            psutil_module = _get_psutil_module()
            if psutil_module is None:
                process_count = 0
                thread_count = 0
                try:
                    process_count = len(os.listdir("/proc")) if os.path.isdir("/proc") else 0
                except Exception:
                    process_count = 0
                try:
                    thread_count = threading.active_count()
                except Exception:
                    thread_count = 0

                return {
                    "cpu_usage_percent": 0.0,
                    "memory_usage_bytes": 0,
                    "memory_usage_percent": 0.0,
                    "thread_count": thread_count,
                    "process_count": process_count,
                }

            # CPU usage - use interval=0 to avoid blocking
            cpu_usage = psutil_module.cpu_percent(interval=0)

            # Memory usage
            mem_info = psutil_module.virtual_memory()

            # Process info
            current_process = psutil_module.Process(os.getpid())
            thread_count = current_process.num_threads()

            return {
                "cpu_usage_percent": cpu_usage,
                "memory_usage_bytes": mem_info.used,
                "memory_usage_percent": mem_info.percent,
                "thread_count": thread_count,
                "process_count": len(psutil_module.pids())
            }
        except Exception as e:
            logger.warning(f"Failed to collect metrics: {e}")
            return self._current_metrics
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics."""
        with self._lock:
            return self._current_metrics.copy()
    
    def get_history(self, duration: float = 60.0) -> List[Dict[str, Any]]:
        """
        Get historical metrics.
        
        Args:
            duration: Duration in seconds
            
        Returns:
            List of metric dictionaries
        """
        with self._lock:
            cutoff_time = time.time() - duration
            return [
                m for m in self._history
                if m["timestamp"] >= cutoff_time
            ]
    
    def get_average_metrics(self, duration: float = 60.0) -> Dict[str, float]:
        """
        Get average metrics over a duration.
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Dictionary of average values
        """
        history = self.get_history(duration)
        
        if not history:
            return {
                "cpu_usage_percent": 0.0,
                "memory_usage_percent": 0.0,
                "thread_count": 0.0
            }
        
        cpu_sum = sum(m["cpu_usage_percent"] for m in history)
        mem_sum = sum(m["memory_usage_percent"] for m in history)
        thread_sum = sum(m["thread_count"] for m in history)
        
        count = len(history)
        
        return {
            "cpu_usage_percent": cpu_sum / count,
            "memory_usage_percent": mem_sum / count,
            "thread_count": thread_sum / count
        }


class AgentResourceUsage:
    """
    Track resource usage for a single agent.
    """
    
    def __init__(self, agent_name: str, quota: AgentQuota):
        """
        Initialize agent resource usage tracker.
        
        Args:
            agent_name: Name of the agent
            quota: Resource quota for this agent
        """
        self.agent_name = agent_name
        self.quota = quota
        self._lock = threading.Lock()
        
        # Current usage
        self._allocated_threads = 0
        self._allocated_memory = 0
        
        # Token bucket for rate limiting
        self._token_bucket = TokenBucket(
            capacity=quota.max_rate_rpm,  # 1 minute worth of requests
            refill_rate=quota.max_rate_rpm / 60.0  # per second
        )
        
        # Statistics
        self._stats = {
            "total_requests": 0,
            "rejected_requests": 0,
            "peak_threads": 0,
            "peak_memory": 0
        }
    
    def can_allocate_threads(self, count: int) -> bool:
        """
        Check if agent can allocate threads.
        
        Args:
            count: Number of threads to allocate
            
        Returns:
            True if allocation is allowed
        """
        with self._lock:
            return (self._allocated_threads + count) <= self.quota.max_threads
    
    def allocate_threads(self, count: int) -> bool:
        """
        Allocate threads for the agent.
        
        Args:
            count: Number of threads to allocate
            
        Returns:
            True if allocation succeeded
        """
        with self._lock:
            # Keep reject accounting and allocation in one critical section
            # to avoid read-modify-write races on _stats.
            if (self._allocated_threads + count) > self.quota.max_threads:
                self._stats["rejected_requests"] += 1
                return False
            
            self._allocated_threads += count
            self._stats["peak_threads"] = max(
                self._stats["peak_threads"],
                self._allocated_threads
            )
            return True
    
    def release_threads(self, count: int):
        """
        Release threads allocated to the agent.
        
        Args:
            count: Number of threads to release
        """
        with self._lock:
            self._allocated_threads = max(0, self._allocated_threads - count)
    
    def can_allocate_memory(self, size: int) -> bool:
        """
        Check if agent can allocate memory.
        
        Args:
            size: Size in bytes
            
        Returns:
            True if allocation is allowed
        """
        with self._lock:
            return (self._allocated_memory + size) <= self.quota.max_memory_bytes
    
    def allocate_memory(self, size: int) -> bool:
        """
        Allocate memory for the agent.
        
        Args:
            size: Size in bytes
            
        Returns:
            True if allocation succeeded
        """
        with self._lock:
            # Keep reject accounting and allocation in one critical section
            # to avoid read-modify-write races on _stats.
            if (self._allocated_memory + size) > self.quota.max_memory_bytes:
                self._stats["rejected_requests"] += 1
                return False
            
            self._allocated_memory += size
            self._stats["peak_memory"] = max(
                self._stats["peak_memory"],
                self._allocated_memory
            )
            return True
    
    def release_memory(self, size: int):
        """
        Release memory allocated to the agent.
        
        Args:
            size: Size in bytes
        """
        with self._lock:
            self._allocated_memory = max(0, self._allocated_memory - size)
    
    def can_execute(self) -> bool:
        """
        Check if agent can execute a request (rate limit check).
        
        Returns:
            True if execution is allowed
        """
        with self._lock:
            self._stats["total_requests"] += 1
            return self._token_bucket.try_consume(tokens=1)
    
    def get_usage(self) -> Dict[str, Any]:
        """Get current resource usage."""
        # Get available tokens outside the lock to avoid potential blocking
        available_tokens = self._token_bucket.get_available_tokens()
        
        with self._lock:
            return {
                "agent_name": self.agent_name,
                "allocated_threads": self._allocated_threads,
                "max_threads": self.quota.max_threads,
                "allocated_memory_bytes": self._allocated_memory,
                "max_memory_bytes": self.quota.max_memory_bytes,
                "memory_usage_percent": (
                    self._allocated_memory / self.quota.max_memory_bytes * 100
                    if self.quota.max_memory_bytes > 0
                    else 0
                ),
                "thread_usage_percent": (
                    self._allocated_threads / self.quota.max_threads * 100
                    if self.quota.max_threads > 0
                    else 0
                ),
                "available_tokens": available_tokens,
                **self._stats
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics."""
        with self._lock:
            return {
                "agent_name": self.agent_name,
                "quota": {
                    "max_threads": self.quota.max_threads,
                    "max_memory_bytes": self.quota.max_memory_bytes,
                    "max_rate_rpm": self.quota.max_rate_rpm,
                    "priority": self.quota.priority
                },
                "token_bucket": self._token_bucket.get_stats(),
                **self._stats
            }


class ResourceManager:
    """
    System-level resource manager.
    
    Manages resource allocation across multiple agents.
    Ensures isolation and prevents resource exhaustion.
    """
    
    def __init__(self, config: ResourceConfig):
        """
        Initialize resource manager.
        
        Args:
            config: Global resource configuration
        """
        self.config = config
        self._lock = threading.Lock()
        
        # Registered agents
        self._agents: Dict[str, AgentResourceUsage] = {}
        
        # Global allocation tracking
        self._global_allocated_threads = 0
        self._global_allocated_memory = 0
        
        # Resource monitor
        self._monitor = ResourceMonitor(monitor_interval=1.0)
        
        logger.info(
            f"ResourceManager initialized: "
            f"{config.total_threads} threads, "
            f"{config.total_memory_bytes / (1024**3):.2f}GB RAM"
        )
    
    def register_agent(self, agent_name: str, quota: AgentQuota) -> bool:
        """
        Register an agent with resource manager.
        
        Args:
            agent_name: Unique agent name
            quota: Resource quota for this agent
            
        Returns:
            True if registration succeeded
        """
        with self._lock:
            if agent_name in self._agents:
                logger.warning(f"Agent {agent_name} already registered")
                return False
            
            # Check if quota exceeds global limits
            if self._global_allocated_threads + quota.max_threads > self.config.total_threads:
                logger.error(
                    f"Cannot register agent {agent_name}: "
                    f"exceeds global thread limit"
                )
                return False
            
            if self._global_allocated_memory + quota.max_memory_bytes > self.config.total_memory_bytes:
                logger.error(
                    f"Cannot register agent {agent_name}: "
                    f"exceeds global memory limit"
                )
                return False
            
            # Register agent
            agent_usage = AgentResourceUsage(agent_name, quota)
            self._agents[agent_name] = agent_usage
            
            # Update global allocation
            self._global_allocated_threads += quota.max_threads
            self._global_allocated_memory += quota.max_memory_bytes
            
            logger.info(
                f"Registered agent {agent_name}: "
                f"threads={quota.max_threads}, "
                f"memory={quota.max_memory_bytes / (1024**2):.2f}MB, "
                f"priority={quota.priority}"
            )
            
            return True
    
    def unregister_agent(self, agent_name: str):
        """
        Unregister an agent from resource manager.
        
        Args:
            agent_name: Agent name
        """
        with self._lock:
            if agent_name not in self._agents:
                logger.warning(f"Agent {agent_name} not registered")
                return
            
            agent_usage = self._agents.pop(agent_name)
            
            # Update global allocation
            self._global_allocated_threads -= agent_usage.quota.max_threads
            self._global_allocated_memory -= agent_usage.quota.max_memory_bytes
            
            logger.info(f"Unregistered agent {agent_name}")
    
    def can_allocate_threads(self, agent_name: str, count: int) -> bool:
        """
        Check if agent can allocate threads.
        
        Args:
            agent_name: Agent name
            count: Number of threads
            
        Returns:
            True if allocation is allowed
        """
        with self._lock:
            if agent_name not in self._agents:
                return False
            
            agent_usage = self._agents[agent_name]
            return agent_usage.can_allocate_threads(count)
    
    def allocate_threads(self, agent_name: str, count: int) -> bool:
        """
        Allocate threads for an agent.
        
        Args:
            agent_name: Agent name
            count: Number of threads
            
        Returns:
            True if allocation succeeded
        """
        with self._lock:
            if agent_name not in self._agents:
                logger.error(f"Agent {agent_name} not registered")
                return False
            
            agent_usage = self._agents[agent_name]
            return agent_usage.allocate_threads(count)
    
    def release_threads(self, agent_name: str, count: int):
        """
        Release threads allocated to an agent.
        
        Args:
            agent_name: Agent name
            count: Number of threads
        """
        with self._lock:
            if agent_name not in self._agents:
                return
            
            agent_usage = self._agents[agent_name]
            agent_usage.release_threads(count)
    
    def can_allocate_memory(self, agent_name: str, size: int) -> bool:
        """
        Check if agent can allocate memory.
        
        Args:
            agent_name: Agent name
            size: Size in bytes
            
        Returns:
            True if allocation is allowed
        """
        with self._lock:
            if agent_name not in self._agents:
                return False
            
            agent_usage = self._agents[agent_name]
            return agent_usage.can_allocate_memory(size)
    
    def allocate_memory(self, agent_name: str, size: int) -> bool:
        """
        Allocate memory for an agent.
        
        Args:
            agent_name: Agent name
            size: Size in bytes
            
        Returns:
            True if allocation succeeded
        """
        with self._lock:
            if agent_name not in self._agents:
                logger.error(f"Agent {agent_name} not registered")
                return False
            
            agent_usage = self._agents[agent_name]
            return agent_usage.allocate_memory(size)
    
    def release_memory(self, agent_name: str, size: int):
        """
        Release memory allocated to an agent.
        
        Args:
            agent_name: Agent name
            size: Size in bytes
        """
        with self._lock:
            if agent_name not in self._agents:
                return
            
            agent_usage = self._agents[agent_name]
            agent_usage.release_memory(size)
    
    def can_execute(self, agent_name: str) -> bool:
        """
        Check if agent can execute a request.
        
        Args:
            agent_name: Agent name
            
        Returns:
            True if execution is allowed
        """
        with self._lock:
            if agent_name not in self._agents:
                return False
            
            agent_usage = self._agents[agent_name]
            return agent_usage.can_execute()

    async def acquire_concurrency(
        self,
        agent_name: str,
        timeout: Optional[float] = None
    ):
        """
        Async concurrency admission for runtime execution chain.

        This method provides an async context manager so AsyncExecutor can use
        runtime ResourceManager as the single governance entrypoint.

        Args:
            agent_name: Agent name
            timeout: Optional timeout in seconds

        Returns:
            Async context manager

        Raises:
            asyncio.TimeoutError: If thread quota cannot be acquired in time
            RuntimeError: If agent is not registered
        """
        manager = self

        class _ConcurrencyContext:
            def __init__(self):
                self._acquired = False

            async def __aenter__(self):
                start = time.monotonic()
                sleep_interval = 0.01

                while True:
                    with manager._lock:
                        if agent_name not in manager._agents:
                            raise RuntimeError(
                                f"Agent '{agent_name}' is not registered in ResourceManager"
                            )

                    if manager.allocate_threads(agent_name, 1):
                        self._acquired = True
                        return self

                    if timeout is not None and (time.monotonic() - start) >= timeout:
                        raise asyncio.TimeoutError(
                            f"Concurrency acquisition timeout for agent '{agent_name}' "
                            f"(timeout={timeout}s)"
                        )

                    await asyncio.sleep(sleep_interval)

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                if self._acquired:
                    manager.release_threads(agent_name, 1)
                return False

        return _ConcurrencyContext()
    
    def get_agent_usage(self, agent_name: str) -> Optional[Dict[str, Any]]:
        """
        Get resource usage for an agent.
        
        Args:
            agent_name: Agent name
            
        Returns:
            Usage dictionary or None if agent not found
        """
        with self._lock:
            if agent_name not in self._agents:
                return None
            
            agent_usage = self._agents[agent_name]
            return agent_usage.get_usage()
    
    def get_all_agent_usage(self) -> List[Dict[str, Any]]:
        """Get resource usage for all agents."""
        with self._lock:
            return [agent.get_usage() for agent in self._agents.values()]
    
    def get_resource_stats(self) -> Dict[str, Any]:
        """
        Get global resource statistics.
        
        Returns:
            Dictionary with resource statistics
        """
        with self._lock:
            allocated_threads = sum(
                agent._allocated_threads for agent in self._agents.values()
            )
            allocated_memory = sum(
                agent._allocated_memory for agent in self._agents.values()
            )
            
            return {
                "global": {
                    "total_threads": self.config.total_threads,
                    "allocated_threads": allocated_threads,
                    "available_threads": self.config.total_threads - allocated_threads,
                    "total_memory_mb": self.config.total_memory_bytes / (1024 * 1024),
                    "allocated_memory_mb": allocated_memory / (1024 * 1024),
                    "available_memory_mb": (
                        self.config.total_memory_bytes - allocated_memory
                    ) / (1024 * 1024),
                    "total_memory_bytes": self.config.total_memory_bytes,
                    "allocated_memory_bytes": allocated_memory,
                    "cpu_cores": self.config.cpu_cores,
                    "is_edge_device": self.config.is_edge_device
                },
                "agents": {
                    agent_name: agent.get_stats()
                    for agent_name, agent in self._agents.items()
                },
                "system": self._monitor.get_current_metrics()
            }
    
    def start_monitoring(self):
        """Start resource monitoring."""
        self._monitor.start()
    
    def stop_monitoring(self):
        """Stop resource monitoring."""
        self._monitor.stop()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop_monitoring()
        return False


# Example usage
if __name__ == "__main__":
    # Create resource config for edge device
    config = ResourceConfig.for_edge_device(cpu_cores=4, ram_gb=2)
    
    # Create resource manager
    with ResourceManager(config) as rm:
        # Start monitoring
        rm.start_monitoring()
        
        # Register agents
        nav_quota = AgentQuota.high_priority(cpu_cores=1, ram_gb=0.5)
        music_quota = AgentQuota.medium_priority(cpu_cores=1, ram_gb=0.3)
        
        rm.register_agent("navigation", nav_quota)
        rm.register_agent("music", music_quota)
        
        # Check execution
        print(f"Can navigation execute? {rm.can_execute('navigation')}")
        print(f"Can music execute? {rm.can_execute('music')}")
        
        # Get stats
        stats = rm.get_resource_stats()
        print(f"Global threads: {stats['global']['allocated_threads']} / {stats['global']['total_threads']}")
        print(f"Global memory: {stats['global']['allocated_memory_mb']:.2f}MB / {stats['global']['total_memory_mb']:.2f}MB")
        
        # Get agent usage
        nav_usage = rm.get_agent_usage("navigation")
        print(f"Navigation usage: {nav_usage}")
        
        print("Resource manager example completed")
