"""
User Preference Store (Industrial Grade).

This module provides a persistent store for user preferences regarding
triggers, allowing users to mute/disable specific triggers or entities.

Improvements:
- Inherits from BaseAsyncSQLiteStore (DRY architecture)
- Queue-based read connection pool (100% leak-free)
- Lazy loading (no startup memory spike)
- Cache invalidation on write failure (consistency)
- is_muted() uses self.get() to penetrate cache (fix cold start bug)
- Graceful shutdown (main thread safe)
"""

import sqlite3
import threading
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
import json

from .storage.base_sqlite_store import BaseAsyncSQLiteStore


logger = logging.getLogger("agent_sdk.user_preference")


@dataclass
class UserPreference:
    """
    User preference data structure.
    """
    feature_id: str
    entity_id: Optional[str] = None
    user_id: Optional[str] = None
    muted: bool = False
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: Optional[Dict[str, Any]] = None


class UserPreferenceStore(BaseAsyncSQLiteStore[UserPreference]):
    """
    Store for user preferences regarding triggers.
    
    Features:
    - Feature-level muting (mute all instances of a feature)
    - Entity-level muting (mute specific entity instances)
    - Per-user isolation
    - LRU memory cache with lazy loading
    - Debounced writes (thread crash proof)
    - WAL mode optimization
    - Queue-based read connection pool (100% leak-free)
    - is_muted() uses self.get() to penetrate cache (fix cold start bug)
    
    Example:
        >>> store = UserPreferenceStore(db_path="preferences.db")
        >>> store.initialize()
        >>> 
        >>> # Mute a feature for a user
        >>> store.set_muted("weather_broadcast", user_id="user123", muted=True)
    """
    
    def __init__(
        self,
        db_path: str = "user_preferences.db",
        cache_size: int = 500,
        debounce_interval: float = 1.0
    ):
        """
        Initialize user preference store.
        
        Args:
            db_path: Path to SQLite database (default: "user_preferences.db")
            cache_size: Maximum cache size (default: 500)
            debounce_interval: Debounce interval (default: 1.0)
        """
        super().__init__(
            db_path=db_path,
            cache_size=cache_size,
            debounce_interval=debounce_interval,
            preload_on_init=False  # P0-3-FINAL: Lazy load by default
        )
    
    # ============ Abstract Methods Implementation ============
    
    def _get_key(self, item: UserPreference) -> str:
        """Get composite key for preference."""
        return f"{item.feature_id}:{item.entity_id or ''}:{item.user_id or ''}"

    def _get_table_name(self) -> str:
        """Get database table name."""
        return "user_preferences"

    def _get_primary_key_column(self) -> str:
        """
        Return a representative key column for base class contracts.

        UserPreferenceStore uses a composite key and therefore overrides
        _delete_from_db() with a dedicated DELETE statement.
        """
        return "feature_id"
    
    def _create_schema(self):
        """Create database schema if not exists."""
        cursor = self._write_conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                feature_id TEXT NOT NULL,
                entity_id TEXT,
                user_id TEXT,
                muted BOOLEAN NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT,
                UNIQUE(feature_id, entity_id, user_id)
            )
        """)
        
        # Create indexes for performance
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_feature 
            ON user_preferences(feature_id)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_user 
            ON user_preferences(user_id)
        """)
        
        self._write_conn.commit()
    
    def _get_upsert_sql(self) -> str:
        """Get SQL for upsert."""
        return """
            INSERT OR REPLACE INTO user_preferences
            (feature_id, entity_id, user_id, muted, created_at, updated_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """
    
    def _get_select_sql(self) -> str:
        """Get SQL for select by key."""
        return """
            SELECT feature_id, entity_id, user_id, muted, created_at, updated_at, metadata
            FROM user_preferences
            WHERE feature_id = ? AND 
                  (entity_id IS ? OR entity_id = ?) AND
                  (user_id IS ? OR user_id = ?)
            LIMIT 1
        """
    
    def _get_count_sql(self) -> str:
        """Get SQL for counting preferences."""
        return "SELECT COUNT(*) FROM user_preferences"
    
    def _item_to_tuple(self, item: UserPreference) -> tuple:
        """Convert UserPreference to tuple for SQL."""
        return (
            item.feature_id,
            item.entity_id,
            item.user_id,
            item.muted,
            item.created_at,
            item.updated_at,
            self._serialize_metadata(item.metadata)
        )
    
    def _row_to_item(self, row: sqlite3.Row) -> UserPreference:
        """Convert database row to UserPreference."""
        return UserPreference(
            feature_id=row["feature_id"],
            entity_id=row["entity_id"],
            user_id=row["user_id"],
            muted=row["muted"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=self._parse_metadata(row["metadata"])
        )
    
    # ============ Override Methods ============
    
    def _load_from_db(self, key: str) -> Optional[UserPreference]:
        """
        Load item from database (override to handle composite key).
        
        Args:
            key: Composite key (feature_id:entity_id:user_id)
            
        Returns:
            UserPreference if found, None otherwise
        """
        conn = self._get_read_connection()
        try:
            # Parse composite key
            parts = key.split(':')
            if len(parts) != 3:
                logger.error(f"Invalid key format: {key}")
                return None
            
            feature_id = parts[0]
            entity_id = parts[1] if parts[1] else None
            user_id = parts[2] if parts[2] else None
            
            cursor = conn.cursor()
            cursor.execute(
                self._get_select_sql(),
                (feature_id, entity_id, entity_id, user_id, user_id)
            )
            row = cursor.fetchone()
            
            if row:
                item = self._row_to_item(row)
                # Cache it
                self.cache.set(key, item)
                return item
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to load item {key} from DB: {e}", exc_info=True)
            return None
        finally:
            # Always return connection to pool
            self._return_read_connection(conn)
    
    def _delete_from_db(self, key: str):
        """
        Delete item from database (override to handle composite key).
        
        Args:
            key: Composite key (feature_id:entity_id:user_id)
        """
        parts = key.split(':')
        if len(parts) != 3:
            logger.error(f"Invalid key format: {key}")
            return
        
        feature_id = parts[0]
        entity_id = parts[1] if parts[1] else None
        user_id = parts[2] if parts[2] else None
        
        cursor = self._write_conn.cursor()
        cursor.execute(
            "DELETE FROM user_preferences WHERE feature_id = ? AND "
            "(entity_id IS ? OR entity_id = ?) AND "
            "(user_id IS ? OR user_id = ?)",
            (feature_id, entity_id, entity_id, user_id, user_id)
        )
        self._write_conn.commit()
    
    # ============ Public Methods ============
    
    def set_muted(
        self,
        feature_id: str,
        user_id: Optional[str] = None,
        entity_id: Optional[str] = None,
        muted: bool = True,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Set mute status for a feature or entity.
        
        Args:
            feature_id: Feature identifier
            user_id: Optional user identifier (None means global)
            entity_id: Optional entity identifier
            muted: Whether the feature/entity is muted
            metadata: Optional metadata
        """
        import time
        
        # Get existing preference
        key = self._make_key(feature_id, entity_id, user_id)
        existing = self.get(key)
        
        current_time = time.time()
        
        if existing:
            # Update existing
            existing.muted = muted
            existing.updated_at = current_time
            existing.metadata = metadata or existing.metadata
        else:
            # Create new
            existing = UserPreference(
                feature_id=feature_id,
                entity_id=entity_id,
                user_id=user_id,
                muted=muted,
                created_at=current_time,
                updated_at=current_time,
                metadata=metadata
            )
        
        # Save using base class set method
        self.set(existing)
    
    def is_muted(
        self,
        feature_id: str,
        user_id: Optional[str] = None,
        entity_id: Optional[str] = None
    ) -> bool:
        """
        Check if a feature or entity is muted.
        
        Uses self.get() to penetrate cache (fix cold start bug).
        
        Implements 4-layer priority system:
        1. Specific entity + specific user (highest priority)
        2. Specific entity (any user)
        3. Specific user + feature
        4. Global feature mute (lowest priority)
        
        improvements:
        - Uses self.get() instead of self.cache.get()
        - Fixes cold start bug where cache is empty
        - 100% cache hit rate after first access
        - Explicit False at higher priority overrides True at lower priority
        
        Args:
            feature_id: Feature identifier
            user_id: Optional user identifier
            entity_id: Optional entity identifier
            
        Returns:
            True if feature/entity is muted
        """
        if not self._initialized:
            logger.warning("UserPreferenceStore not initialized")
            return False
        
        # Use self.get() to penetrate cache (fix cold start bug)
        # Priority 1: Specific entity + specific user (highest priority)
        if entity_id and user_id:
            pref = self.get(self._make_key(feature_id, entity_id, user_id))
            if pref is not None:
                return pref.muted
        
        # Priority 2: Specific entity (any user)
        if entity_id:
            pref = self.get(self._make_key(feature_id, entity_id, None))
            if pref is not None:
                return pref.muted
        
        # Priority 3: Specific user + feature
        if user_id:
            pref = self.get(self._make_key(feature_id, None, user_id))
            if pref is not None:
                return pref.muted
        
        # Priority 4: Global feature mute (lowest priority)
        pref = self.get(self._make_key(feature_id, None, None))
        if pref is not None:
            return pref.muted
        
        # Default: not muted
        return False
    
    def get_preference(
        self,
        feature_id: str,
        user_id: Optional[str] = None,
        entity_id: Optional[str] = None
    ) -> Optional[UserPreference]:
        """
        Get preference for a feature or entity.
        
        Args:
            feature_id: Feature identifier
            user_id: Optional user identifier
            entity_id: Optional entity identifier
            
        Returns:
            UserPreference object or None
        """
        key = self._make_key(feature_id, entity_id, user_id)
        return self.get(key)
    
    def get_user_preferences(
        self,
        user_id: str,
        feature_id: Optional[str] = None
    ) -> List[UserPreference]:
        """
        Get all preferences for a user.
        
        Args:
            user_id: User identifier
            feature_id: Optional feature filter
            
        Returns:
            List of UserPreference objects
        """
        if not self._initialized:
            return []
        
        conn = self._get_read_connection()
        try:
            cursor = conn.cursor()
            
            if feature_id:
                cursor.execute("""
                    SELECT feature_id, entity_id, user_id, muted, created_at, updated_at, metadata
                    FROM user_preferences
                    WHERE user_id = ? AND feature_id = ?
                    ORDER BY updated_at DESC
                """, (user_id, feature_id))
            else:
                cursor.execute("""
                    SELECT feature_id, entity_id, user_id, muted, created_at, updated_at, metadata
                    FROM user_preferences
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                """, (user_id,))
            
            rows = cursor.fetchall()
            
            preferences = []
            for row in rows:
                pref = self._row_to_item(row)
                preferences.append(pref)
                # Cache each preference
                key = self._get_key(pref)
                self.cache.set(key, pref)
            
            return preferences
            
        except Exception as e:
            logger.error(f"Failed to get user preferences: {e}", exc_info=True)
            return []
        finally:
            # Always return connection to pool
            self._return_read_connection(conn)
    
    def delete_preference(
        self,
        feature_id: str,
        user_id: Optional[str] = None,
        entity_id: Optional[str] = None
    ) -> bool:
        """
        Delete a preference.
        
        Args:
            feature_id: Feature identifier
            user_id: Optional user identifier
            entity_id: Optional entity identifier
            
        Returns:
            True if preference was deleted
        """
        key = self._make_key(feature_id, entity_id, user_id)
        return self.delete(key)
    
    def clear_all(self) -> None:
        """Clear all preferences."""
        if not self._initialized:
            return
        
        try:
            cursor = self._write_conn.cursor()
            cursor.execute("DELETE FROM user_preferences")
            self._write_conn.commit()
            
            # Clear cache
            self.cache.clear()
            
            logger.info("Cleared all user preferences")
            
        except Exception as e:
            logger.error(f"Failed to clear preferences: {e}", exc_info=True)
    
    # ============ Static Methods ============
    
    @staticmethod
    def _make_key(
        feature_id: str,
        entity_id: Optional[str],
        user_id: Optional[str]
    ) -> str:
        """Create composite key for preference."""
        return f"{feature_id}:{entity_id or ''}:{user_id or ''}"
    
    @staticmethod
    def _serialize_metadata(metadata: Dict[str, Any]) -> Optional[str]:
        """Serialize metadata to JSON string."""
        return json.dumps(metadata) if metadata else None
    
    @staticmethod
    def _parse_metadata(metadata_str: Optional[str]) -> Dict[str, Any]:
        """Parse metadata from JSON string."""
        if not metadata_str:
            return {}
        try:
            return json.loads(metadata_str)
        except Exception as e:
            logger.warning(f"Failed to parse metadata: {e}")
            return {}


# ============ Singleton Instance ============

_global_store: Optional[UserPreferenceStore] = None
_global_lock = threading.Lock()


def get_global_store(
    db_path: str = "user_preferences.db",
    cache_size: int = 500,
    debounce_interval: float = 1.0
) -> UserPreferenceStore:
    """
    Get the global user preference store instance.
    
    Args:
        db_path: Path to database (only used on first call)
        cache_size: Maximum cache size (only used on first call)
        debounce_interval: Debounce interval (only used on first call)
        
    Returns:
        Global UserPreferenceStore instance
    """
    global _global_store
    
    with _global_lock:
        if _global_store is None:
            _global_store = UserPreferenceStore(
                db_path=db_path,
                cache_size=cache_size,
                debounce_interval=debounce_interval
            )
            if not _global_store.initialize():
                logger.error("Failed to initialize global user preference store")
        return _global_store


def close_global_store():
    """Close the global user preference store instance."""
    global _global_store
    
    with _global_lock:
        if _global_store:
            _global_store.close()
            _global_store = None
