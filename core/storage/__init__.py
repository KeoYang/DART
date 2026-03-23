"""
Unified Storage Infrastructure for Agent SDK.

This package provides industrial-grade storage components for managing
trigger states and user preferences with:

- Thread-safe LRU caching
- Debounced batch writes (thread crash proof)
- Queue-based connection pooling (100% leak-free)
- Lazy loading for fast startup
- WAL mode optimization for SQLite
- Graceful shutdown handling

Components:
- LRUCache: Thread-safe LRU cache implementation
- DebouncedWriter: Batch write manager that never crashes
- BaseAsyncSQLiteStore: Unified base class for SQLite stores

P0-3-FINAL-3: All threading issues resolved with Queue-based pooling.
"""

from .lru_cache import LRUCache
from .debounced_writer import (
    DebouncedWriter,
    BatchWriter,
    BatchWriteError
)
from .base_sqlite_store import BaseAsyncSQLiteStore

__all__ = [
    'LRUCache',
    'DebouncedWriter',
    'BatchWriter',
    'BatchWriteError',
    'BaseAsyncSQLiteStore',
]

__version__ = '1.0.0'