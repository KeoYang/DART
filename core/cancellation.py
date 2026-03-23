"""
CancellationToken module for cooperative cancellation.

This module implements a cooperative cancellation token pattern
similar to C# and Go, which is the industry-standard approach
for cancelling long-running operations in a thread-safe manner.

Key characteristics:
- Cooperative: Operations must check the token periodically
- Thread-safe: Uses locks for thread-safe operations
- No forced termination: Avoids memory leaks and crashes from force-killing threads
- Optional: Can be enabled/disabled per-tool or globally

Use cases:
- Tool execution timeouts
- Cancel LLM requests
- Interrupt long-running computations
"""

import threading
from typing import Optional


class CancelledError(Exception):
    """
    Exception raised when an operation is cancelled via CancellationToken.
    
    This is a custom exception to distinguish cancellation from
    other types of errors.
    """
    pass


class CancellationToken:
    """
    Cooperative cancellation token for thread-safe operation cancellation.
    
    The token allows one thread to signal cancellation while another
    thread periodically checks the token and aborts if cancelled.
    
    This is the industry-standard approach (used in C# and Go) for
    cancelling operations without forcing thread termination, which
    can cause memory leaks or crashes.
    
    Example:
        >>> # Create a token
        >>> token = CancellationToken()
        >>> 
        >>> # In the worker thread (tool execution)
        >>> def long_running_tool(inputs, memory, token):
        ...     for i in range(1000):
        ...         # Check if cancelled before each iteration
        ...         token.throw_if_cancelled()
        ...         # Do expensive work...
        ...         time.sleep(0.01)
        ...     return {"status": "success"}
        >>> 
        >>> # In the main thread (timeout handling)
        >>> try:
        ...     result = long_running_tool(inputs, memory, token)
        >>> except CancelledError:
        ...     print("Operation was cancelled")
        >>> 
        >>> # To cancel from outside (e.g., on timeout)
        >>> token.cancel()
    """
    
    def __init__(self):
        """
        Initialize a new cancellation token.
        
        The token starts in the non-cancelled state.
        """
        self._is_cancelled = False
        self._lock = threading.Lock()
    
    def cancel(self) -> None:
        """
        Signal that the operation should be cancelled.
        
        This method is thread-safe and can be called from any thread.
        Once cancelled, the token remains cancelled forever.
        
        Example:
            >>> token = CancellationToken()
            >>> token.cancel()
            >>> token.is_cancelled  # True
            True
        """
        with self._lock:
            self._is_cancelled = True
    
    @property
    def is_cancelled(self) -> bool:
        """
        Check if the operation has been cancelled.
        
        Returns:
            True if the token has been cancelled, False otherwise
        
        Example:
            >>> token = CancellationToken()
            >>> token.is_cancelled
            False
            >>> token.cancel()
            >>> token.is_cancelled
            True
        """
        with self._lock:
            return self._is_cancelled
    
    def throw_if_cancelled(self) -> None:
        """
        Raise CancelledError if the token has been cancelled.
        
        This is a convenience method that combines checking the token
        and raising an exception in one call.
        
        Raises:
            CancelledError: If the token has been cancelled
        
        Example:
            >>> token = CancellationToken()
            >>> token.throw_if_cancelled()  # No exception
            >>> token.cancel()
            >>> token.throw_if_cancelled()  # Raises CancelledError
            Traceback (most recent call last):
            ...
            agent_sdk.core.cancellation.CancelledError: Operation was cancelled
        """
        if self.is_cancelled:
            raise CancelledError("Operation was cancelled")
    
    def __repr__(self) -> str:
        """String representation of the token."""
        return f"CancellationToken(cancelled={self.is_cancelled})"


class CancellationTokenSource:
    """
    Factory for creating CancellationToken instances.
    
    This class provides additional control over cancellation tokens,
    such as linking multiple tokens together.
    
    Example:
        >>> # Create a token source
        >>> source = CancellationTokenSource()
        >>> token = source.token
        >>> 
        >>> # Cancel via the source
        >>> source.cancel()
        >>> token.is_cancelled
        True
    """
    
    def __init__(self):
        """Initialize a new cancellation token source."""
        self._token = CancellationToken()
    
    @property
    def token(self) -> CancellationToken:
        """
        Get the cancellation token.
        
        Returns:
            The cancellation token controlled by this source
        """
        return self._token
    
    def cancel(self) -> None:
        """
        Cancel all tokens created by this source.
        
        Example:
            >>> source = CancellationTokenSource()
            >>> source.cancel()
            >>> source.token.is_cancelled
            True
        """
        self._token.cancel()
    
    def __repr__(self) -> str:
        """String representation of the source."""
        return f"CancellationTokenSource(cancelled={self.token.is_cancelled})"


class CancellationTokenRegistry:
    """
    Registry for managing multiple cancellation tokens.
    
    This class is useful for tracking cancellation tokens
    across multiple operations or tools.
    
    Example:
        >>> # Create a registry
        >>> registry = CancellationTokenRegistry()
        >>> 
        >>> # Register a new token
        >>> token = registry.create_token("operation_1")
        >>> 
        >>> # Cancel a specific operation
        >>> registry.cancel("operation_1")
        >>> 
        >>> # Cancel all operations
        >>> registry.cancel_all()
    """
    
    def __init__(self):
        """Initialize a new token registry."""
        self._tokens: dict = {}
        self._lock = threading.Lock()
    
    def create_token(self, operation_id: str) -> CancellationToken:
        """
        Create and register a new cancellation token.
        
        Args:
            operation_id: Unique identifier for the operation
        
        Returns:
            The newly created cancellation token
        
        Example:
            >>> registry = CancellationTokenRegistry()
            >>> token = registry.create_token("operation_1")
        """
        with self._lock:
            token = CancellationToken()
            self._tokens[operation_id] = token
            return token
    
    def cancel(self, operation_id: str) -> bool:
        """
        Cancel a specific operation.
        
        Args:
            operation_id: ID of the operation to cancel
        
        Returns:
            True if the operation was found and cancelled, False otherwise
        
        Example:
            >>> registry = CancellationTokenRegistry()
            >>> registry.create_token("operation_1")
            >>> registry.cancel("operation_1")
            True
        """
        with self._lock:
            if operation_id in self._tokens:
                self._tokens[operation_id].cancel()
                return True
            return False
    
    def cancel_all(self) -> None:
        """
        Cancel all registered operations.
        
        Example:
            >>> registry = CancellationTokenRegistry()
            >>> registry.create_token("operation_1")
            >>> registry.create_token("operation_2")
            >>> registry.cancel_all()
        """
        with self._lock:
            for token in self._tokens.values():
                token.cancel()
    
    def remove(self, operation_id: str) -> Optional[CancellationToken]:
        """
        Remove and return a token from the registry.
        
        Args:
            operation_id: ID of the operation to remove
        
        Returns:
            The removed token, or None if not found
        """
        with self._lock:
            return self._tokens.pop(operation_id, None)
    
    def clear(self) -> None:
        """
        Clear all tokens from the registry.
        
        Example:
            >>> registry = CancellationTokenRegistry()
            >>> registry.create_token("operation_1")
            >>> registry.clear()
            >>> len(registry._tokens)
            0
        """
        with self._lock:
            self._tokens.clear()