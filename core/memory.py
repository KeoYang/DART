"""
Agent working memory abstraction.

This module defines the Memory object used by Agent
to store and retrieve intermediate data during task execution.

Key characteristics:
- Key-value based (dict-like).
- Explicitly passed between planner and executor.
- Serves as single source of truth for data completeness.

Design principles:
- Memory is data, not logic.
- Memory should be inspectable and serializable.
- No hidden side effects.

Typical contents:
- User inputs
- Tool outputs
- Confirmed decisions
- Intermediate results

Example:
    memory["user_input"] = "Navigate to Beijing West Station"
    memory["city_code"] = "010"
"""

from typing import Any, Dict, List, Optional, Mapping
from copy import deepcopy
from collections import OrderedDict
import logging
import pickle
from .exceptions import MemoryError

logger = logging.getLogger("agent_sdk.memory")


class Memory:
    """
    Agent working memory for storing task execution data.
    
    Memory provides a dict-like interface with additional safety
    features for tracking changes and ensuring immutability where needed.
    """
    
    def __init__(
        self,
        initial_data: Optional[Dict[str, Any]] = None,
        max_size: Optional[int] = None,
        enable_history: bool = False,
        deep_copy_history: bool = False,
        max_history_size: int = 20,
        max_memory_bytes: Optional[int] = None  # P0-6 Phase 4: Maximum memory limit (bytes)
    ):
        """
        Initialize memory with optional initial data.
        
        P0-6 Phase 4: Added memory limit functionality
        
        Args:
            initial_data: Optional dictionary of initial key-value pairs
            max_size: Maximum number of items to store (LRU eviction when exceeded)
            enable_history: Whether to track change history (default: False for edge devices)
            deep_copy_history: Whether to use deepcopy for history (default: False)
            max_history_size: Maximum number of history records to keep (default: 200)
            max_memory_bytes: Maximum memory usage in bytes (P0-6 Phase 4)
        """
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._history: List[Dict[str, Any]] = []
        self.max_size = max_size
        self.enable_history = enable_history
        self.deep_copy_history = deep_copy_history
        self.max_history_size = max_history_size
        
        # P0-6 Phase 4: Memory limit
        self.max_memory_bytes = max_memory_bytes
        self.current_memory_bytes = 0  # Current memory usage in bytes
        self.eviction_count = 0  # Number of evictions
        self.memory_limit_reached_count = 0  # Number of times memory limit was reached
        
        if initial_data:
            self.update(initial_data, track=False)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get value by key with optional default.
        
        Args:
            key: The key to retrieve
            default: Default value if key not found
            
        Returns:
            The value associated with key, or default if not found
        """
        # Move to end to mark as recently used (LRU)
        if key in self._data:
            self._data.move_to_end(key)
        return self._data.get(key, default)
    
    def set(self, key: str, value: Any, track: bool = True) -> None:
        """
        Set value for a key.
        
        P0-6 Phase 4: Added memory limit check
        
        Args:
            key: The key to set
            value: The value to store
            track: Whether to track this change in history
        """
        if track:
            self._track_change(key, self._data.get(key), value)
        
        # LRU eviction if max_size reached
        if self.max_size and len(self._data) >= self.max_size and key not in self._data:
            # Remove oldest item
            old_key, old_value = self._data.popitem(last=False)
            # P0-6 Phase 4: Update memory count
            old_size = self._estimate_size(old_value)
            self.current_memory_bytes -= old_size
        
        # P0-6 Phase 4: Memory limit check
        if self.max_memory_bytes:
            # Estimate new value size
            new_size = self._estimate_size(value)
            
            # If key already exists, subtract old value size
            if key in self._data:
                old_size = self._estimate_size(self._data[key])
                self.current_memory_bytes -= old_size
            
            # Check if it would exceed memory limit
            if self.current_memory_bytes + new_size > self.max_memory_bytes:
                self.memory_limit_reached_count += 1
                # Evict oldest items to make space
                self._evict_for_memory(new_size)
            
            # Update memory count
            self.current_memory_bytes += new_size
            self._data[key] = value
        else:
            # No memory limit, store directly
            self._data[key] = value
        
        # Move to end to mark as recently used
        self._data.move_to_end(key)
    
    def update(self, data: Dict[str, Any], track: bool = True) -> None:
        """
        Update memory with multiple key-value pairs.
        
        Args:
            data: Dictionary of key-value pairs to update
            track: Whether to track these changes in history
        """
        # Step-0: 统一写入漏斗，避免绕过 set() 的预算与驱逐逻辑
        for key, value in data.items():
            self.set(key, value, track=track)
    
    def delete(self, key: str) -> None:
        """
        Delete a key from memory.
        
        P0-6 Phase 4: Update memory count
        
        Args:
            key: The key to delete
            
        Raises:
            MemoryError: If key does not exist
        """
        if key not in self._data:
            raise MemoryError(f"Key '{key}' not found in memory")
        
        value = self._data.pop(key)
        
        # P0-6 Phase 4: Update memory count
        if self.max_memory_bytes:
            old_size = self._estimate_size(value)
            self.current_memory_bytes -= old_size
        
        self._track_change(key, value, None)
    
    def contains(self, key: str) -> bool:
        """Check if key exists in memory."""
        return key in self._data
    
    def keys(self) -> List[str]:
        """Get all keys in memory."""
        return list(self._data.keys())
    
    def values(self) -> List[Any]:
        """Get all values in memory."""
        return list(self._data.values())
    
    def items(self) -> List[tuple]:
        """Get all key-value pairs in memory."""
        return list(self._data.items())
    
    def clear(self) -> None:
        """Clear all data from memory.
        
        P0-6 Phase 4: Reset memory count
        """
        self._data.clear()
        self._history.clear()
        # P0-6 Phase 4: Reset memory count
        if self.max_memory_bytes:
            self.current_memory_bytes = 0
    
    def to_dict(self, deep_copy: bool = False) -> Dict[str, Any]:
        """
        Convert memory to dictionary.
        
        Args:
            deep_copy: Whether to perform deep copy (default: False for performance)
        
        Returns:
            Dictionary of internal data
        """
        if deep_copy:
            try:
                return deepcopy(dict(self._data))
            except (TypeError, pickle.PickleError) as e:
                logger.warning(
                    f"Failed to deep copy memory (non-serializable objects detected): {e}. "
                    f"Falling back to shallow copy."
                )
                return dict(self._data)
        return dict(self._data)
    
    def to_readonly_dict(self) -> Mapping[str, Any]:
        """
        Get a read-only view of memory without copying.
        
        This is more efficient than to_dict() for read-only access.
        
        Returns:
            Read-only mapping of memory data
        """
        from types import MappingProxyType
        return MappingProxyType(self._data)
    
    def snapshot(self) -> Dict[str, Any]:
        """
        Create a snapshot of current memory state.
        
        Returns:
            Current memory data dictionary (shallow copy)
        """
        return dict(self._data)
    
    def restore(self, snapshot: Dict[str, Any]) -> None:
        """
        Restore memory from a previous snapshot.
        
        Args:
            snapshot: The snapshot dictionary to restore from
        """
        self._data.clear()
        self._history.clear()

        # Step-0: restore 必须回到统一预算口径
        if self.max_memory_bytes:
            self.current_memory_bytes = 0

        for key, value in snapshot.items():
            self.set(key, value, track=False)
    
    def get_history(self) -> List[Dict[str, Any]]:
        """
        Get change history.
        
        Returns:
            List of change records
        """
        return list(self._history)
    
    def _estimate_size(self, value: Any) -> int:
        """
        P0-6 Phase 4: Estimate memory usage of an object
        
        Uses pickle serialization to estimate size, which is the most accurate method in Python
        
        Args:
            value: The object to estimate size for
            
        Returns:
            Estimated size in bytes
        """
        try:
            return len(pickle.dumps(value))
        except (pickle.PickleError, TypeError, AttributeError) as e:
            # If serialization fails, return a conservative estimate
            logger.warning(f"Failed to estimate size for {type(value).__name__}: {e}")
            # Return a conservative estimate for non-serializable objects (1KB)
            return 1024
    
    def _evict_for_memory(self, required_bytes: int) -> None:
        """
        P0-6 Phase 4: Evict oldest items to free memory space
        
        Uses LRU strategy to evict oldest items until there is enough memory space
        
        Args:
            required_bytes: Number of bytes to free up
        """
        if not self.max_memory_bytes:
            return
        
        freed_bytes = 0
        evicted_keys = []
        
        # Evict oldest items one by one
        while (
            self._data and 
            (self.current_memory_bytes + required_bytes) > self.max_memory_bytes
        ):
            # Remove oldest item
            key, value = self._data.popitem(last=False)
            
            # Estimate and update memory usage
            old_size = self._estimate_size(value)
            self.current_memory_bytes -= old_size
            freed_bytes += old_size
            evicted_keys.append(key)
            self.eviction_count += 1
        
        if evicted_keys:
            logger.info(
                f"Evicted {len(evicted_keys)} items from memory "
                f"(freed {freed_bytes} bytes): {evicted_keys[:5]}"
            )
    
    def _track_change(self, key: str, old_value: Any, new_value: Any) -> None:
        """
        Track a change to memory.
        
        Args:
            key: The key that changed
            old_value: The previous value
            new_value: The new value
        """
        # History tracking is disabled by default to save resources on edge devices
        if not self.enable_history:
            return
            
        change = {
            "key": key,
            "old_value": deepcopy(old_value) if self.deep_copy_history and old_value is not None else old_value,
            "new_value": deepcopy(new_value) if self.deep_copy_history and new_value is not None else new_value
        }
        self._history.append(change)
        
        # Enforce history limit to prevent memory leaks
        if len(self._history) > self.max_history_size:
            self._history.pop(0)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        P0-6 Phase 4: Get memory statistics
        
        Returns:
            Dictionary with statistics
        """
        return {
            "item_count": len(self._data),
            "max_size": self.max_size,
            "current_memory_bytes": self.current_memory_bytes,
            "max_memory_bytes": self.max_memory_bytes,
            "eviction_count": self.eviction_count,
            "memory_limit_reached_count": self.memory_limit_reached_count,
            "history_enabled": self.enable_history,
            "history_count": len(self._history),
        }
    
    def __getitem__(self, key: str) -> Any:
        """Enable bracket notation for getting values."""
        if key not in self._data:
            raise MemoryError(f"Key '{key}' not found in memory")
        self.get(key)  # Update LRU
        return self._data[key]
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Enable bracket notation for setting values."""
        self.set(key, value)
    
    def __delitem__(self, key: str) -> None:
        """Enable bracket notation for deleting values."""
        self.delete(key)
    
    def __contains__(self, key: str) -> bool:
        """Enable 'in' operator for checking key existence."""
        return key in self._data
    
    def __len__(self) -> int:
        """Get number of items in memory."""
        return len(self._data)
    
    def __repr__(self) -> str:
        return f"Memory(keys={list(self._data.keys())}, max_size={self.max_size})"
    
    def __str__(self) -> str:
        return str(dict(self._data))
