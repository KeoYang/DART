"""
Unified LRU Cache implementation for state stores.

This module provides a thread-safe LRU (Least Recently Used) cache
that can be reused across different state stores.

Features:
- Thread-safe operations with lightweight locks
- Automatic eviction when capacity is reached
- Efficient get/set/delete operations
- Batch invalidation support
"""

import threading
from typing import Generic, TypeVar, Optional, List
from collections import OrderedDict

T = TypeVar('T')


class LRUCache(Generic[T]):
    """
    Thread-safe LRU (Least Recently Used) cache.
    
    Automatically evicts least recently used items when
    capacity is reached to prevent memory leaks.
    
    Generic type T allows storing any type of data.
    
    Example:
        >>> cache = LRUCache[int](capacity=100)
        >>> cache.set("key1", 42)
        >>> value = cache.get("key1")  # Returns 42
        >>> value = cache.get("nonexistent")  # Returns None
    """
    
    def __init__(self, capacity: int = 500):
        """
        Initialize LRU cache.
        
        Args:
            capacity: Maximum number of items to cache (default: 500)
        """
        self.capacity = capacity
        self.cache: OrderedDict[str, T] = OrderedDict()
        self._lock = threading.Lock()  # Light-weight lock for cache only
    
    def get(self, key: str) -> Optional[T]:
        """
        Get item from cache.
        
        When an item is accessed, it's moved to the end of the OrderedDict
        (most recently used position).
        
        Args:
            key: Cache key
            
        Returns:
            Cached item if found, None otherwise
        """
        with self._lock:
            if key not in self.cache:
                return None
            
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            return self.cache[key]
    
    def set(self, key: str, value: T) -> None:
        """
        Set item in cache.
        
        If the key already exists, the value is updated and the item
        is moved to the most recently used position.
        
        If the cache is at capacity, the least recently used item
        is automatically evicted.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        with self._lock:
            # Update existing or add new
            self.cache[key] = value
            self.cache.move_to_end(key)
            
            # Evict if over capacity
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
    
    def delete(self, key: str) -> bool:
        """
        Delete item from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if item was deleted, False if not found
        """
        with self._lock:
            if key in self.cache:
                del self.cache[key]
                return True
            return False
    
    def clear(self) -> None:
        """Clear all items from cache."""
        with self._lock:
            self.cache.clear()
    
    def size(self) -> int:
        """
        Get number of items in cache.
        
        Returns:
            Current cache size
        """
        with self._lock:
            return len(self.cache)
    
    def keys(self) -> List[str]:
        """
        Get all keys in cache.
        
        Returns:
            List of all cache keys (in no particular order)
        """
        with self._lock:
            return list(self.cache.keys())
    
    def invalidate(self, keys: List[str]) -> None:
        """
        Invalidate multiple keys (for consistency rollback).
        
        This is useful when a batch write fails and we need to
        invalidate the corresponding cache entries to prevent
        cache-database inconsistency (brain split).
        
        Args:
            keys: List of keys to invalidate
        """
        with self._lock:
            for key in keys:
                self.cache.pop(key, None)
    
    def peek(self, key: str) -> Optional[T]:
        """
        Peek at item without updating its "recently used" status.
        
        Unlike get(), this does not move the item to the most
        recently used position.
        
        Args:
            key: Cache key
            
        Returns:
            Cached item if found, None otherwise
        """
        with self._lock:
            return self.cache.get(key)
    
    def contains(self, key: str) -> bool:
        """
        Check if key exists in cache (without updating access order).
        
        Args:
            key: Cache key
            
        Returns:
            True if key exists, False otherwise
        """
        with self._lock:
            return key in self.cache
    
    def update_capacity(self, new_capacity: int) -> None:
        """
        Update cache capacity.
        
        If the new capacity is smaller than current size,
        the least recently used items are evicted until
        the cache fits within the new capacity.
        
        Args:
            new_capacity: New maximum number of items to cache
        """
        with self._lock:
            self.capacity = new_capacity
            # Evict if over new capacity
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)