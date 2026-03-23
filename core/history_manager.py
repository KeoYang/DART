"""
History Manager with bounded queue and background writer thread.

Step-3 goals:
- Event callback must not perform SQLite I/O inline.
- Writes are buffered and persisted by a dedicated writer thread.
- Queue is bounded with explicit overflow policy.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import sqlite3
import threading
import time
from enum import Enum
from typing import Any, Dict, List, Optional

from .event_bus import BaseEvent, EventBus, EventType

logger = logging.getLogger("agent_sdk.history_manager")


class HistoryQueueOverflowPolicy(str, Enum):
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"


class HistoryManager:
    """Asynchronous history recorder backed by a background writer thread."""

    _SENTINEL = object()

    def __init__(
        self,
        db_path: str = "memory_history.db",
        enable_metrics: bool = True,
        queue_size: int = 2000,
        overflow_policy: HistoryQueueOverflowPolicy = HistoryQueueOverflowPolicy.DROP_OLDEST,
        batch_size: int = 50,
        flush_interval: float = 0.1,
    ):
        self.db_path = db_path
        self.enable_metrics = enable_metrics
        self.queue_size = queue_size
        self.overflow_policy = overflow_policy
        self.batch_size = max(1, int(batch_size))
        self.flush_interval = max(0.01, float(flush_interval))

        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        self._writer_lock = threading.Lock()

        # Runtime stats
        self._enqueued_total = 0
        self._written_total = 0
        self._dropped_total = 0
        self._write_failures = 0
        self._commits_total = 0

        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT,
                operation TEXT NOT NULL,
                timestamp REAL NOT NULL,
                metadata TEXT,
                created_at REAL NOT NULL
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_history_key ON memory_history(key)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_history_timestamp ON memory_history(timestamp)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_history_operation ON memory_history(operation)"
        )
        conn.commit()
        conn.close()

    def start(self) -> None:
        with self._writer_lock:
            if self._writer_thread and self._writer_thread.is_alive():
                return
            self._stop_event.clear()
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="history_writer",
                daemon=True,
            )
            self._writer_thread.start()

    async def subscribe(self, event_bus: EventBus) -> None:
        self.start()
        await event_bus.subscribe(EventType.MEMORY, self._on_memory_changed)

    async def unsubscribe(self, event_bus: EventBus) -> None:
        await event_bus.unsubscribe(EventType.MEMORY, self._on_memory_changed)

    async def _on_memory_changed(self, event: BaseEvent) -> None:
        """Event callback: enqueue memory change record, no I/O here."""
        data = event.data
        key = data.get("key")
        operation = data.get("operation")
        if not key or not operation:
            return

        record = {
            "key": key,
            "old_value": data.get("old_value"),
            "new_value": data.get("new_value"),
            "operation": operation,
            "timestamp": event.metadata.timestamp,
            "metadata": {
                "event_type": event.metadata.event_type.value,
                "source": event.metadata.source,
                "target": event.metadata.target,
                "correlation_id": event.metadata.correlation_id,
                "priority": event.metadata.priority,
            },
        }
        self._enqueue_record(record)

    def _enqueue_record(self, record: Dict[str, Any]) -> None:
        self._enqueued_total += 1
        try:
            self._queue.put_nowait(record)
            return
        except queue.Full:
            pass

        if self.overflow_policy == HistoryQueueOverflowPolicy.DROP_NEWEST:
            self._dropped_total += 1
            return

        # DROP_OLDEST
        try:
            _ = self._queue.get_nowait()
        except queue.Empty:
            self._dropped_total += 1
            return

        try:
            self._queue.put_nowait(record)
            self._dropped_total += 1
        except queue.Full:
            self._dropped_total += 1

    def _writer_loop(self) -> None:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        pending: List[Dict[str, Any]] = []
        try:
            while True:
                if self._stop_event.is_set() and self._queue.empty() and not pending:
                    break

                try:
                    item = self._queue.get(timeout=self.flush_interval)
                except queue.Empty:
                    if pending:
                        self._flush_pending(conn, pending)
                    continue

                if item is self._SENTINEL:
                    if pending:
                        self._flush_pending(conn, pending)
                    break

                pending.append(item)
                if len(pending) >= self.batch_size:
                    self._flush_pending(conn, pending)
        finally:
            conn.close()

    def _flush_pending(
        self,
        conn: sqlite3.Connection,
        pending: List[Dict[str, Any]]
    ) -> None:
        if not pending:
            return

        batch = list(pending)
        pending.clear()
        try:
            self._write_batch(conn, batch)
            self._commits_total += 1
            self._written_total += len(batch)
            for record in batch:
                self._record_metrics(record["operation"])
        except Exception:
            self._write_failures += len(batch)
            logger.exception(
                "Failed to persist history batch (batch_size=%s)",
                len(batch)
            )
            try:
                conn.rollback()
            except Exception:
                pass

    def _write_batch(
        self,
        conn: sqlite3.Connection,
        records: List[Dict[str, Any]]
    ) -> None:
        cursor = conn.cursor()
        created_at = time.time()
        for record in records:
            self._write_one(conn, record, cursor=cursor, created_at=created_at)
        conn.commit()

    def _write_one(
        self,
        conn: sqlite3.Connection,
        record: Dict[str, Any],
        cursor: Optional[sqlite3.Cursor] = None,
        created_at: Optional[float] = None,
    ) -> None:
        if cursor is None:
            cursor = conn.cursor()
        if created_at is None:
            created_at = time.time()
        cursor.execute(
            """
            INSERT INTO memory_history (
                key, old_value, new_value, operation, timestamp, metadata, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["key"],
                json.dumps(record["old_value"]) if record["old_value"] is not None else None,
                json.dumps(record["new_value"]) if record["new_value"] is not None else None,
                record["operation"],
                record["timestamp"],
                json.dumps(record["metadata"]),
                created_at,
            ),
        )

    def _record_metrics(self, operation: str) -> None:
        if not self.enable_metrics:
            return
        try:
            from .metrics import MetricsRegistry

            registry = MetricsRegistry.get_instance()
            counter = registry.counter(
                name="history_manager_records_total",
                description="Total number of history records",
                labels=["operation"],
            )
            counter.inc(labels={"operation": operation})
        except Exception:
            pass

    async def get_history(
        self,
        key: Optional[str] = None,
        operation: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(
            self._get_history_sync, key, operation, limit, offset
        )

    def _get_history_sync(
        self,
        key: Optional[str],
        operation: Optional[str],
        limit: int,
        offset: int,
    ) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.cursor()
            query = "SELECT * FROM memory_history WHERE 1=1"
            params: List[Any] = []
            if key:
                query += " AND key = ?"
                params.append(key)
            if operation:
                query += " AND operation = ?"
                params.append(operation)
            query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            cursor.execute(query, params)
            rows = cursor.fetchall()
            result = []
            for row in rows:
                item = dict(row)
                if item["old_value"]:
                    item["old_value"] = json.loads(item["old_value"])
                if item["new_value"]:
                    item["new_value"] = json.loads(item["new_value"])
                if item["metadata"]:
                    item["metadata"] = json.loads(item["metadata"])
                result.append(item)
            return result
        finally:
            conn.close()

    async def get_history_count(
        self,
        key: Optional[str] = None,
        operation: Optional[str] = None,
    ) -> int:
        return await asyncio.to_thread(self._get_history_count_sync, key, operation)

    def _get_history_count_sync(
        self,
        key: Optional[str],
        operation: Optional[str],
    ) -> int:
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            query = "SELECT COUNT(*) FROM memory_history WHERE 1=1"
            params: List[Any] = []
            if key:
                query += " AND key = ?"
                params.append(key)
            if operation:
                query += " AND operation = ?"
                params.append(operation)
            cursor.execute(query, params)
            return int(cursor.fetchone()[0])
        finally:
            conn.close()

    async def clear_history(
        self,
        key: Optional[str] = None,
        before_timestamp: Optional[float] = None,
    ) -> None:
        await asyncio.to_thread(self._clear_history_sync, key, before_timestamp)

    def _clear_history_sync(
        self,
        key: Optional[str],
        before_timestamp: Optional[float],
    ) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            query = "DELETE FROM memory_history WHERE 1=1"
            params: List[Any] = []
            if key:
                query += " AND key = ?"
                params.append(key)
            if before_timestamp is not None:
                query += " AND timestamp < ?"
                params.append(before_timestamp)
            cursor.execute(query, params)
            conn.commit()
        finally:
            conn.close()

    async def shutdown(self, drain: bool = True, timeout: float = 5.0) -> None:
        if drain:
            end = time.time() + timeout
            while not self._queue.empty() and time.time() < end:
                await asyncio.sleep(0.02)

        self._stop_event.set()
        try:
            self._queue.put_nowait(self._SENTINEL)
        except queue.Full:
            pass

        thread = self._writer_thread
        if thread and thread.is_alive():
            await asyncio.to_thread(thread.join, timeout)

    def close(self) -> None:
        """Synchronous shutdown for compatibility."""
        self._stop_event.set()
        try:
            self._queue.put_nowait(self._SENTINEL)
        except queue.Full:
            pass
        if self._writer_thread and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=5.0)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "queue_size": self.queue_size,
            "queue_depth": self._queue.qsize(),
            "overflow_policy": self.overflow_policy.value,
            "batch_size": self.batch_size,
            "flush_interval": self.flush_interval,
            "enqueued_total": self._enqueued_total,
            "written_total": self._written_total,
            "commits_total": self._commits_total,
            "dropped_total": self._dropped_total,
            "write_failures": self._write_failures,
        }
