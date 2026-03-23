"""
Trigger state persistence for crash protection.

This module implements a state store for trigger mechanisms
that persists to disk, preventing state loss during
process crashes (OOM, Deep Sleep, etc.).

Improvements:
- Inherits from BaseAsyncSQLiteStore (DRY architecture)
- Queue-based read connection pool (100% leak-free)
- Lazy loading (no startup memory spike)
- Cache invalidation on write failure (consistency)
- Graceful shutdown (main thread safe)
- WAL mode optimization

Key characteristics:
- Memory cache for fast access
- Asynchronous debounced writes for performance
- SQLite backend for reliability
- Automatic recovery on startup
- Memory-efficient (LRU cache)

Architect's Note:
- Vehicle eMMC/UFS lifespan is limited
- Uses "memory cache + async debounced write" strategy
- Reduces disk I/O and write amplification
"""

import sqlite3
import threading
import time

from typing import Optional, Dict, Any
from dataclasses import dataclass

import logging

from .storage.base_sqlite_store import BaseAsyncSQLiteStore

logger = logging.getLogger("agent_sdk.trigger_state_store")


@dataclass
class TriggerState:
    """
    Represents the state of a trigger.
    
    Attributes:
        feature_id: Unique identifier for the feature/trigger
        trigger_count: Number of times this trigger has fired
        last_trigger_time: Timestamp of last trigger (Unix epoch)
        last_reset_time: Timestamp of last state reset (Unix epoch)
        metadata: Additional metadata (optional)
    """
    feature_id: str
    trigger_count: int = 0
    last_trigger_time: float = 0.0
    last_reset_time: float = 0.0
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class TriggerStateStore(BaseAsyncSQLiteStore[TriggerState]):
    """
    Persistent store for trigger states (P0-3-FINAL-3).
    
    This store provides crash protection for trigger mechanisms
    by persisting state to disk. It uses a three-tier architecture:
    
    1. **Memory Cache (LRU)**: Fast access, limited size
    2. **Pending Buffer**: Accumulates updates for batching
    3. **SQLite Database**: Persistent storage on disk
    
    Features:
    - Automatic recovery on startup
    - Debounced writes for performance
    - Memory-efficient (LRU cache)
    - Thread-safe operations
    - Graceful degradation on disk errors
    - Queue-based read connection pool (100% leak-free)
    - WAL mode optimization
    - Lazy loading (no startup memory spike)
    
    Example:
        >>> store = TriggerStateStore("trigger_states.db")
        >>> store.initialize()
        >>> 
        >>> # Get state (loads from cache or disk)
        >>> state = store.get_state("weather_broadcast")
        >>> print(state.trigger_count)
        0
        >>> 
        >>> # Update state
        >>> state.trigger_count += 1
        >>> state.last_trigger_time = time.time()
        >>> store.save_state(state)
        >>> 
        >>> # Force flush (optional, normally done automatically)
        >>> store.flush()
    """
    
    def __init__(
        self,
        db_path: str = "trigger_states.db",
        cache_size: int = 100,
        debounce_interval: float = 1.0
    ):
        """
        Initialize trigger state store.
        
        Args:
            db_path: Path to SQLite database file
            cache_size: Maximum number of states to cache in memory
            debounce_interval: Seconds to wait before flushing updates (default: 1.0)
        """
        super().__init__(
            db_path=db_path,
            cache_size=cache_size,
            debounce_interval=debounce_interval,
            preload_on_init=False  # P0-3-FINAL: Lazy load by default
        )
    
    # ============ Abstract Methods Implementation ============
    
    def _get_key(self, item: TriggerState) -> str:
        """Get key for a trigger state."""
        return item.feature_id

    def _get_table_name(self) -> str:
        """Get database table name."""
        return "trigger_states"

    def _get_primary_key_column(self) -> str:
        """Get table primary key column for generic delete path."""
        return "feature_id"
    
    def _create_schema(self):
        """Create database schema if not exists."""
        cursor = self._write_conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trigger_states (
                feature_id TEXT PRIMARY KEY,
                trigger_count INTEGER NOT NULL DEFAULT 0,
                last_trigger_time REAL NOT NULL DEFAULT 0.0,
                last_reset_time REAL NOT NULL DEFAULT 0.0,
                metadata TEXT,
                created_at REAL NOT NULL DEFAULT (strftime('%s', 'now')),
                updated_at REAL NOT NULL DEFAULT (strftime('%s', 'now'))
            )
        """)
        
        # Create index for faster lookups
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_trigger_states_updated
            ON trigger_states(updated_at)
        """)
        
        self._write_conn.commit()
    
    def _get_upsert_sql(self) -> str:
        """Get SQL for upsert."""
        return """
            INSERT OR REPLACE INTO trigger_states
            (feature_id, trigger_count, last_trigger_time, last_reset_time, metadata, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """
    
    def _get_select_sql(self) -> str:
        """Get SQL for select by key."""
        return """
            SELECT feature_id, trigger_count, last_trigger_time, last_reset_time, metadata
            FROM trigger_states
            WHERE feature_id = ?
        """
    
    def _get_count_sql(self) -> str:
        """Get SQL for counting states."""
        return "SELECT COUNT(*) FROM trigger_states"
    
    def _item_to_tuple(self, item: TriggerState) -> tuple:
        """Convert TriggerState to tuple for SQL."""
        now = time.time()
        return (
            item.feature_id,
            item.trigger_count,
            item.last_trigger_time,
            item.last_reset_time,
            self._serialize_metadata(item.metadata),
            now
        )
    
    def _row_to_item(self, row: sqlite3.Row) -> TriggerState:
        """Convert database row to TriggerState."""
        return TriggerState(
            feature_id=row["feature_id"],
            trigger_count=row["trigger_count"],
            last_trigger_time=row["last_trigger_time"],
            last_reset_time=row["last_reset_time"],
            metadata=self._parse_metadata(row["metadata"])
        )
    
    # ============ Public Methods ============
    
    def get_state(self, feature_id: str) -> TriggerState:
        """
        Get trigger state for a feature.
        
        First checks memory cache, then loads from disk if needed.
        Creates a new state with defaults if not found.
        
        Args:
            feature_id: Unique identifier for the feature
            
        Returns:
            TriggerState (creates new state with defaults if not found)
        """
        if not self._initialized:
            logger.warning("TriggerStateStore not initialized, returning empty state")
            return TriggerState(feature_id=feature_id)
        
        # Try to get from cache or DB
        state = self.get(feature_id)
        
        if state is not None:
            return state
        
        # Create new state and save it
        state = TriggerState(feature_id=feature_id)
        self.set(state)
        
        return state
    
    def save_state(self, state: TriggerState) -> bool:
        """
        Save trigger state (cached and scheduled for disk write).
        
        The state is immediately cached and scheduled for
        debounced write to disk. Use `flush()` for
        immediate persistence if needed.
        
        Args:
            state: TriggerState to save
            
        Returns:
            True if save was queued successfully
        """
        return self.set(state)
    
    def reset_state(self, feature_id: str) -> bool:
        """
        Reset trigger state for a feature.
        
        Args:
            feature_id: Unique identifier for the feature
            
        Returns:
            True if reset succeeded
        """
        if not self._initialized:
            return False
        
        try:
            # Get current state
            state = self.get_state(feature_id)
            
            # Reset values
            state.trigger_count = 0
            state.last_trigger_time = 0.0
            state.last_reset_time = time.time()
            
            # Save
            return self.save_state(state)
            
        except Exception as e:
            logger.error(f"Failed to reset state for {feature_id}: {e}", exc_info=True)
            return False
    
    # ============ Static Methods ============
    
    @staticmethod
    def _serialize_metadata(metadata: Dict[str, Any]) -> Optional[str]:
        """Serialize metadata to JSON string."""
        import json
        return json.dumps(metadata) if metadata else None
    
    @staticmethod
    def _parse_metadata(metadata_str: Optional[str]) -> Dict[str, Any]:
        """Parse metadata from JSON string."""
        import json
        if not metadata_str:
            return {}
        try:
            return json.loads(metadata_str)
        except Exception as e:
            logger.warning(f"Failed to parse metadata: {e}")
            return {}


# ============ Singleton Instance ============

_global_store: Optional[TriggerStateStore] = None
_global_lock = threading.Lock()


def get_global_store(
    db_path: str = "trigger_states.db",
    cache_size: int = 100,
    debounce_interval: float = 1.0
) -> TriggerStateStore:
    """
    Get the global trigger state store instance.
    
    Args:
        db_path: Path to database (only used on first call)
        cache_size: Maximum cache size (only used on first call)
        debounce_interval: Debounce interval (only used on first call)
        
    Returns:
        Global TriggerStateStore instance
    """
    global _global_store
    
    with _global_lock:
        if _global_store is None:
            _global_store = TriggerStateStore(
                db_path=db_path,
                cache_size=cache_size,
                debounce_interval=debounce_interval
            )
            if not _global_store.initialize():
                logger.error("Failed to initialize global trigger state store")
        return _global_store


def close_global_store():
    """Close the global trigger state store instance."""
    global _global_store
    
    with _global_lock:
        if _global_store:
            _global_store.close()
            _global_store = None
