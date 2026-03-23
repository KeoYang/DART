"""
Event Bus with bounded queue and async dispatch loop.

Step-3 goals:
- Event publishing must not execute subscriber callbacks inline.
- Queue is bounded and overflow behavior is explicit.
- Supports both sync and async subscribers.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional

logger = logging.getLogger("agent_sdk.event_bus")


class EventType(Enum):
    """Event types for the system."""

    USER_INPUT = "user_input"
    TOOL_OUTPUT = "tool_output"
    MEMORY = "memory"
    STATE_TRANSITION = "state_transition"
    ERROR = "error"


class EventQueueOverflowPolicy(str, Enum):
    """Overflow policy for bounded event queue."""

    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    DROP_LOW_PRIORITY = "drop_low_priority"


@dataclass
class EventMetadata:
    """Event metadata."""

    event_type: EventType
    source: str
    target: Optional[str] = None
    correlation_id: Optional[str] = None
    timestamp: float = 0.0
    priority: int = 5  # 1-10, 10 is highest

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class BaseEvent:
    """Unified event base class."""

    metadata: EventMetadata
    data: Dict[str, Any] = field(default_factory=dict)


class EventBus:
    """
    Bounded async event bus (singleton).

    Publish path only enqueues events. Subscriber callbacks are executed
    by a background dispatcher task to avoid blocking producer path.
    """

    _instance: Optional["EventBus"] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        max_queue_size: int = 1000,
        overflow_policy: EventQueueOverflowPolicy = EventQueueOverflowPolicy.DROP_LOW_PRIORITY,
    ):
        self.max_queue_size = max_queue_size
        self.overflow_policy = overflow_policy

        self._subscribers: Dict[EventType, List[Callable]] = {}
        self._subscribers_lock: Optional[asyncio.Lock] = None

        self._queue: Deque[BaseEvent] = deque()
        self._queue_condition: Optional[asyncio.Condition] = None

        self._dispatcher_task: Optional[asyncio.Task] = None
        self._running = False

        # Lightweight runtime stats
        self._published_total = 0
        self._processed_total = 0
        self._dropped_total = 0
        self._dispatch_failures = 0

    @classmethod
    async def get_instance(cls) -> "EventBus":
        """Get singleton instance."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        await cls._instance._ensure_dispatcher()
        return cls._instance

    @classmethod
    async def reset_instance(cls) -> None:
        """Reset singleton (for tests)."""
        if cls._instance is not None:
            await cls._instance.shutdown(drain=False)
        cls._instance = None

    def _ensure_sync_primitives(self) -> None:
        """Lazily create asyncio primitives inside a running loop."""
        if self._subscribers_lock is None:
            self._subscribers_lock = asyncio.Lock()
        if self._queue_condition is None:
            self._queue_condition = asyncio.Condition()

    async def _ensure_dispatcher(self) -> None:
        self._ensure_sync_primitives()
        if self._dispatcher_task and not self._dispatcher_task.done():
            return
        self._running = True
        self._dispatcher_task = asyncio.create_task(self._dispatch_loop())

    async def subscribe(self, event_type: EventType, callback: Callable[[BaseEvent], Any]) -> None:
        """Subscribe to an event type."""
        await self._ensure_dispatcher()
        assert self._subscribers_lock is not None
        async with self._subscribers_lock:
            self._subscribers.setdefault(event_type, []).append(callback)

    async def unsubscribe(self, event_type: EventType, callback: Callable[[BaseEvent], Any]) -> None:
        """Unsubscribe callback from an event type."""
        self._ensure_sync_primitives()
        assert self._subscribers_lock is not None
        async with self._subscribers_lock:
            callbacks = self._subscribers.get(event_type, [])
            if callback in callbacks:
                callbacks.remove(callback)

    async def publish_async(self, event: BaseEvent) -> None:
        """
        Publish event asynchronously.

        This method only enqueues event; callback execution happens in background.
        """
        await self._ensure_dispatcher()
        self._record_publish_metrics(event)

        assert self._queue_condition is not None
        async with self._queue_condition:
            self._published_total += 1
            if len(self._queue) >= self.max_queue_size:
                self._apply_overflow_policy(event)
            else:
                self._queue.append(event)
            self._queue_condition.notify()

    def publish(self, event: BaseEvent) -> None:
        """
        Schedule publish in an existing async context.

        In synchronous contexts without a running event loop, callers must use
        ``await publish_async(...)`` from their own loop setup.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError(
                "EventBus.publish() requires a running asyncio event loop. "
                "Use 'await event_bus.publish_async(event)' in async code."
            )
        loop.create_task(self.publish_async(event))

    async def _dispatch_loop(self) -> None:
        while self._running:
            event: Optional[BaseEvent] = None
            assert self._queue_condition is not None
            async with self._queue_condition:
                while self._running and not self._queue:
                    await self._queue_condition.wait()
                if self._queue:
                    event = self._queue.popleft()

            if event is None:
                continue
            try:
                await self._dispatch_one(event)
                self._processed_total += 1
            except Exception:
                self._dispatch_failures += 1
                logger.exception("Event dispatch failed")

    async def _dispatch_one(self, event: BaseEvent) -> None:
        assert self._subscribers_lock is not None
        async with self._subscribers_lock:
            subscribers = list(self._subscribers.get(event.metadata.event_type, []))

        if not subscribers:
            return

        tasks = []
        for callback in subscribers:
            try:
                if inspect.iscoroutinefunction(callback):
                    tasks.append(callback(event))
                else:
                    tasks.append(asyncio.to_thread(callback, event))
            except Exception:
                self._dispatch_failures += 1
                logger.exception("Failed to schedule subscriber")

        if not tasks:
            return

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                self._dispatch_failures += 1
                logger.error("Subscriber execution failed: %s", result, exc_info=result)

    def _apply_overflow_policy(self, incoming: BaseEvent) -> None:
        if self.overflow_policy == EventQueueOverflowPolicy.DROP_NEWEST:
            self._dropped_total += 1
            return

        if self.overflow_policy == EventQueueOverflowPolicy.DROP_OLDEST:
            self._queue.popleft()
            self._queue.append(incoming)
            self._dropped_total += 1
            return

        # DROP_LOW_PRIORITY
        lowest_index = -1
        lowest_priority = incoming.metadata.priority
        for idx, queued_event in enumerate(self._queue):
            p = queued_event.metadata.priority
            if p < lowest_priority:
                lowest_priority = p
                lowest_index = idx

        if lowest_index >= 0:
            del self._queue[lowest_index]
            self._queue.append(incoming)
            self._dropped_total += 1
        else:
            self._dropped_total += 1

    def _record_publish_metrics(self, event: BaseEvent) -> None:
        try:
            from .metrics import MetricsRegistry

            registry = MetricsRegistry.get_instance()
            published = registry.counter(
                name="event_bus_published_total",
                description="Total number of events published",
                labels=["event_type"],
            )
            published.inc(labels={"event_type": event.metadata.event_type.value})
        except Exception:
            # Metrics must not block event path.
            pass

    async def clear_subscribers(self, event_type: Optional[EventType] = None) -> None:
        """Clear subscribers for one event type or all."""
        self._ensure_sync_primitives()
        assert self._subscribers_lock is not None
        async with self._subscribers_lock:
            if event_type:
                self._subscribers[event_type] = []
            else:
                self._subscribers.clear()

    def get_subscriber_count(self, event_type: Optional[EventType] = None) -> int:
        """Get subscriber count."""
        if event_type is not None:
            return len(self._subscribers.get(event_type, []))
        return sum(len(items) for items in self._subscribers.values())

    def get_stats(self) -> Dict[str, Any]:
        """Get event bus runtime stats."""
        return {
            "published_total": self._published_total,
            "processed_total": self._processed_total,
            "dropped_total": self._dropped_total,
            "dispatch_failures": self._dispatch_failures,
            "queue_depth": len(self._queue),
            "max_queue_size": self.max_queue_size,
            "overflow_policy": self.overflow_policy.value,
        }

    async def shutdown(self, drain: bool = True) -> None:
        """
        Shutdown dispatcher task.

        Args:
            drain: If True, process queued events before stop.
        """
        if self._dispatcher_task is None:
            return

        if drain:
            while self._queue:
                await asyncio.sleep(0.01)

        # Set flag before awaiting task to keep lifecycle idempotent even
        # when dispatcher was already cancelled by outer event loop shutdown.
        self._running = False
        if self._queue_condition is not None:
            async with self._queue_condition:
                self._queue_condition.notify_all()
        try:
            await self._dispatcher_task
        except asyncio.CancelledError:
            pass
        finally:
            self._dispatcher_task = None
