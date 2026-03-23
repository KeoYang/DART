"""
Unified Debounced Writer for batch writes (Thread Crash Proof).

This module provides a debounced writer that accumulates
updates and flushes to disk after a cooldown period.

P0-3-FINAL-2 improvements:
- Background thread never crashes on write failure
- Top-level exception handling in flush loop
- Graceful degradation with logging
"""

import threading
import time
import logging
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger("agent_sdk.storage.debounced_writer")


class BatchWriter(ABC):
    """Abstract base class for batch writers."""
    
    @abstractmethod
    def write_batch(self, items: Dict[str, Any]) -> None:
        """
        Write a batch of items to storage.
        
        Args:
            items: Dictionary of key -> item to write
        """
        pass


class BatchWriteError(Exception):
    """
    Error raised when batch write fails.
    
    Contains information about which keys failed and the original error.
    """
    
    def __init__(self, failed_keys: list, original_error: Exception):
        """
        Initialize batch write error.
        
        Args:
            failed_keys: List of keys that failed to write
            original_error: Original exception that caused the failure
        """
        self.failed_keys = failed_keys
        self.original_error = original_error
        super().__init__(f"Batch write failed for {len(failed_keys)} keys")
    
    def __str__(self):
        return (
            f"{super().__str__()}: {len(self.failed_keys)} keys failed. "
            f"Original error: {type(self.original_error).__name__}: {self.original_error}"
        )


class DebouncedWriter:
    """
    Debounced writer for batch writes (Thread Crash Proof).
    
    Accumulates updates and flushes to disk after a cooldown
    period or when forced.
    
    Benefits:
    - Reduces disk I/O operations
    - Minimizes write amplification on eMMC/UFS
    - Improves performance for high-frequency updates
    
    P0-3-FINAL-2 improvements:
    - Background thread never crashes (top-level exception handling)
    - Logs all failures but continues running
    - Thread-safe: Uses locks to protect pending items
    
    Example:
        >>> class MyBatchWriter(BatchWriter):
        ...     def write_batch(self, items):
        ...         # Write items to database
        ...         pass
        >>> writer = DebouncedWriter(MyBatchWriter(), debounce_interval=1.0)
        >>> writer.start()
        >>> writer.add("key1", {"data": "value1"})
        >>> writer.add("key2", {"data": "value2"})
        >>> # Items will be flushed after 1 second
        >>> writer.flush()  # Or force immediate flush
        >>> writer.stop()
    """
    
    def __init__(
        self,
        batch_writer: BatchWriter,
        debounce_interval: float = 1.0
    ):
        """
        Initialize debounced writer.
        
        Args:
            batch_writer: BatchWriter instance to handle writes
            debounce_interval: Cooldown period in seconds before writing (default: 1.0)
        """
        self.batch_writer = batch_writer
        self.debounce_interval = debounce_interval
        self.pending_items: Dict[str, Any] = {}
        self.last_write_time = 0.0
        self._lock = threading.Lock()  # Light-weight lock for pending items
        self._flush_event = threading.Event()
        self._running = False
        self._thread: Optional[threading.Thread] = None
    
    def add(self, key: str, item: Any) -> None:
        """
        Add item to pending writes.
        
        The item will be queued and written during the next flush cycle.
        If an item with the same key is added multiple times before flush,
        only the latest version will be written.
        
        Args:
            key: Item key
            item: Item to write
        """
        with self._lock:
            self.pending_items[key] = item
            self._flush_event.set()  # Signal that there's pending work
    
    def flush(self) -> None:
        """
        Force immediate flush of all pending items.
        
        This is typically called on shutdown or when
        immediate persistence is needed.
        
        Raises:
            BatchWriteError: If write fails (contains failed keys)
        """
        with self._lock:
            if not self.pending_items:
                return
            
            # Create a copy to avoid holding lock during write
            items_to_write = dict(self.pending_items)
            self.pending_items.clear()
        
        # Perform write outside lock
        try:
            self.batch_writer.write_batch(items_to_write)
            self.last_write_time = time.time()
            logger.debug(f"Flushed {len(items_to_write)} items to disk")
        except Exception as e:
            logger.error(f"Failed to flush items: {e}", exc_info=True)
            # Return failed keys for cache invalidation
            raise BatchWriteError(list(items_to_write.keys()), e)
    
    def _flush_loop(self):
        """
        Background thread that periodically flushes pending items.
        
        P0-3-FINAL-2: Top-level exception handling to prevent thread crash.
        Thread never dies, continues running after write failures.
        """
        while self._running:
            # Wait for pending work or timeout
            self._flush_event.wait(timeout=self.debounce_interval)
            self._flush_event.clear()
            
            if not self._running:
                break
            
            # Check if it's time to flush
            now = time.time()
            with self._lock:
                should_flush = bool(
                    self.pending_items and 
                    (now - self.last_write_time >= self.debounce_interval)
                )
            
            if should_flush:
                # Top-level exception handling
                try:
                    self.flush()
                except BatchWriteError as e:
                    # Thread must not die! Only log, cache is invalidated in flush()
                    logger.critical(
                        f"Background flush failed but thread will continue. "
                        f"Failed keys: {e.failed_keys}. Error: {e.original_error}"
                    )
                except Exception as e:
                    # Catch any other unexpected errors
                    logger.critical(
                        f"Unexpected error in background flush loop: {e}", 
                        exc_info=True
                    )
                    # Continue running despite error
    
    def start(self):
        """Start the background flush thread."""
        with self._lock:
            if self._running:
                logger.warning("Debounced writer already started")
                return
            
            self._running = True
            self._thread = threading.Thread(
                target=self._flush_loop, 
                daemon=False  # P0-3-FINAL: Use non-daemon for graceful shutdown
            )
            self._thread.start()
            logger.debug("Debounced writer started")
    
    def stop(self, timeout: float = 5.0) -> None:
        """
        Stop the background flush thread and flush all pending items.
        
        Args:
            timeout: Maximum time to wait for thread to finish (seconds)
        """
        with self._lock:
            if not self._running:
                return
            
            self._running = False
            self._flush_event.set()  # Wake up thread
        
        # Wait for thread to finish
        if self._thread:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    f"Debounced writer thread did not stop within {timeout}s timeout"
                )
        
        # Final flush
        try:
            self.flush()
        except BatchWriteError as e:
            logger.error(f"Final flush failed on shutdown: {e}")
        except Exception as e:
            logger.error(f"Unexpected error during final flush: {e}", exc_info=True)
        
        logger.debug("Debounced writer stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the writer.
        
        Returns:
            Dictionary with statistics
        """
        with self._lock:
            return {
                "running": self._running,
                "pending_items": len(self.pending_items),
                "last_write_time": self.last_write_time,
                "thread_alive": self._thread.is_alive() if self._thread else False,
                "debounce_interval": self.debounce_interval
            }
    
    def force_flush_now(self) -> int:
        """
        Force immediate flush and return number of items flushed.
        
        Convenience method that flushes and returns the count.
        
        Returns:
            Number of items flushed
        """
        with self._lock:
            count = len(self.pending_items)
        
        self.flush()
        return count
    
    def clear_pending(self) -> int:
        """
        Clear all pending items without writing.
        
        WARNING: This will lose data! Use only in recovery scenarios.
        
        Returns:
            Number of items cleared
        """
        with self._lock:
            count = len(self.pending_items)
            self.pending_items.clear()
            return count
