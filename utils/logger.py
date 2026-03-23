"""
Logging utilities for Agent SDK.

This module provides logging functionality
with configurable levels and formatters.

Optimized for edge devices with limited resources:
- Environment variable support for level configuration
- Rotating file handler to prevent oversized log files
- Sensitive data sanitization
"""

import logging
import sys
import os
from typing import Optional, Dict, Any, Set
from pathlib import Path
from datetime import datetime
from logging.handlers import RotatingFileHandler


# Default sensitive keys to redact in logs
DEFAULT_SENSITIVE_KEYS = {
    "password", "token", "api_key", "secret",
    "phone", "id_card", "credit_card",
    "ssn", "passport", "authorization"
}


class AgentSDKLogger:
    """
    Logger for Agent SDK.
    
    Provides configured logging with multiple
    handlers and formatting options.
    
    Features:
    - Environment variable configuration support
    - Rotating file handler to prevent oversized logs
    - Sensitive data sanitization
    - Configurable log levels per handler
    """
    
    _instance: Optional['AgentSDKLogger'] = None
    _logger: Optional[logging.Logger] = None
    
    def __new__(cls, *args, **kwargs):
        """Ensure singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        name: str = "agent_sdk",
        level: Optional[int] = None,
        log_file: Optional[str] = None,
        console_output: bool = True,
        max_bytes: int = 5 * 1024 * 1024,  # 5MB default
        backup_count: int = 3,
        sensitive_keys: Optional[Set[str]] = None,
        sanitize_logs: bool = True
    ):
        """
        Initialize or Re-configure logger.
        
        Args:
            name: Logger name
            level: Logging level (default: from env var or INFO)
            log_file: Optional file path for logging
            console_output: Whether to output to console
            max_bytes: Maximum size of log file before rotation
            backup_count: Number of backup log files to keep
            sensitive_keys: Set of keys to redact from logs
            sanitize_logs: Whether to sanitize sensitive data
        """
        # Get log level from environment if not provided
        if level is None:
            level_str = os.getenv("LOG_LEVEL", "INFO").upper()
            level = getattr(logging, level_str, logging.INFO)
        
        self.sensitive_keys = sensitive_keys or DEFAULT_SENSITIVE_KEYS
        self.sanitize_logs = sanitize_logs
        
        # Get logger object
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)

        # Clear existing handlers before reconfiguring
        if self._logger.hasHandlers():
            self._logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            console_handler.setFormatter(formatter)
            self._logger.addHandler(console_handler)
        
        # File handler with rotation
        if log_file:
            # Create log directory if it doesn't exist
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding='utf-8'
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            self._logger.addHandler(file_handler)

        # Prevent propagation to root logger to avoid duplicate logs
        self._logger.propagate = False
    
    @classmethod
    def get_logger(cls, name: str = "agent_sdk") -> logging.Logger:
        """
        Get or create logger instance.
        
        Args:
            name: Logger name
            
        Returns:
            Logger instance
        """
        if cls._logger is None:
            # Initialize with default parameters if not yet initialized
            cls(name=name)
        return cls._logger
    
    def _sanitize_message(self, message: str) -> str:
        """
        Sanitize sensitive data from log message.
        
        Args:
            message: Original log message
            
        Returns:
            Sanitized message
        """
        if not self.sanitize_logs:
            return message
        
        # Simple redaction for sensitive patterns
        # This is a basic implementation; more sophisticated sanitization
        # can be added as needed
        import re
        
        # Redact patterns matching both single and double quotes
        # Matches: "password": "value", 'password': 'value', password=value, etc.
        for key in self.sensitive_keys:
            pattern = rf'[\'"]?{key}[\'"]?\s*[:=]\s*[\'"]?[^\'",\s}}]*[\'"]?'
            message = re.sub(pattern, f'"{key}": "***REDACTED***"', message, flags=re.IGNORECASE)
            
        return message
    
    def debug(self, message: str) -> None:
        """Log debug message with sanitization."""
        self._logger.debug(self._sanitize_message(message))
    
    def info(self, message: str) -> None:
        """Log info message with sanitization."""
        self._logger.info(self._sanitize_message(message))
    
    def warning(self, message: str) -> None:
        """Log warning message with sanitization."""
        self._logger.warning(self._sanitize_message(message))
    
    def error(self, message: str) -> None:
        """Log error message with sanitization."""
        self._logger.error(self._sanitize_message(message))
    
    def critical(self, message: str) -> None:
        """Log critical message with sanitization."""
        self._logger.critical(self._sanitize_message(message))
    
    def exception(self, message: str) -> None:
        """Log exception with traceback and sanitization."""
        self._logger.exception(self._sanitize_message(message))
    
    def set_level(self, level: int) -> None:
        """
        Set logging level for all handlers.
        
        Args:
            level: Logging level
        """
        self._logger.setLevel(level)
        for handler in self._logger.handlers:
            handler.setLevel(level)
    
    def set_sensitive_keys(self, keys: Set[str]) -> None:
        """
        Update the set of sensitive keys to redact.
        
        Args:
            keys: Set of sensitive key names
        """
        self.sensitive_keys = keys
    
    def set_log_sanitization(self, enable: bool) -> None:
        """
        Enable or disable log sanitization.
        
        Args:
            enable: True to enable sanitization, False to disable
        """
        self.sanitize_logs = enable


# Convenience functions
def get_logger(name: str = "agent_sdk") -> logging.Logger:
    """
    Get logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return AgentSDKLogger.get_logger(name)


def setup_logger(
    name: str = "agent_sdk",
    level: Optional[int] = None,
    log_file: Optional[str] = None,
    console_output: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    sensitive_keys: Optional[Set[str]] = None,
    sanitize_logs: bool = True
) -> AgentSDKLogger:
    """
    Setup and configure logger with advanced options.
    
    Args:
        name: Logger name
        level: Logging level (default: from env var or INFO)
        log_file: Optional file path for logging
        console_output: Whether to output to console
        max_bytes: Maximum size of log file before rotation (default: 5MB)
        backup_count: Number of backup log files to keep
        sensitive_keys: Set of keys to redact from logs
        sanitize_logs: Whether to sanitize sensitive data
        
    Returns:
        Configured logger instance
        
    Example:
        >>> logger = setup_logger(
        ...     log_file="logs/agent.log",
        ...     level=logging.DEBUG,
        ...     max_bytes=10*1024*1024,  # 10MB
        ...     backup_count=5
        ... )
    """
    logger = AgentSDKLogger(
        name=name,
        level=level,
        log_file=log_file,
        console_output=console_output,
        max_bytes=max_bytes,
        backup_count=backup_count,
        sensitive_keys=sensitive_keys,
        sanitize_logs=sanitize_logs
    )
    return logger


def sanitize_dict(data: Dict[str, Any], sensitive_keys: Set[str]) -> Dict[str, Any]:
    """
    Sanitize a dictionary by redacting sensitive values.
    
    Args:
        data: Dictionary to sanitize
        sensitive_keys: Set of keys to redact
        
    Returns:
        Sanitized dictionary
        
    Example:
        >>> data = {"username": "john", "password": "secret"}
        >>> sanitize_dict(data, {"password"})
        {'username': 'john', 'password': '***REDACTED***'}
    """
    sanitized = {}
    for key, value in data.items():
        if key.lower() in sensitive_keys:
            sanitized[key] = "***REDACTED***"
        elif isinstance(value, dict):
            sanitized[key] = sanitize_dict(value, sensitive_keys)
        else:
            sanitized[key] = value
    return sanitized