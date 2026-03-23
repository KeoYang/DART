"""
Base classes for builtin tools.

This module provides base functionality for
builtin tools included with Agent SDK.
"""

from typing import Any, Dict, Optional
from abc import ABC, abstractmethod

from agent_sdk.tools.base import BaseTool, ToolConfig


class BuiltinTool(BaseTool, ABC):
    """
    Base class for builtin tools.
    
    All builtin tools should inherit from this class
    to ensure consistent behavior and configuration.
    """
    
    @property
    @abstractmethod
    def config(self) -> ToolConfig:
        """
        Get tool configuration.
        
        Returns:
            ToolConfig for this tool
        """
        pass
    
    @abstractmethod
    def execute(
        self,
        inputs: Dict[str, Any],
        memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute the tool.
        
        Args:
            inputs: Input parameters
            memory: Current memory state
            
        Returns:
            Dictionary of outputs
        """
        pass


class APITool(BuiltinTool, ABC):
    """
    Base class for API-based builtin tools.
    
    This provides common functionality for tools
    that interact with external APIs.
    """
    
    def __init__(self, api_key: Optional[str] = None, api_base: Optional[str] = None):
        """
        Initialize API tool.
        
        Args:
            api_key: Optional API key for authentication
            api_base: Optional base URL for API
        """
        self.api_key = api_key
        self.api_base = api_base
    
    def _build_headers(self) -> Dict[str, str]:
        """
        Build headers for API requests.
        
        Returns:
            Dictionary of HTTP headers
        """
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        return headers
    
    def _build_url(self, endpoint: str) -> str:
        """
        Build full URL for API endpoint.
        
        Args:
            endpoint: The API endpoint
            
        Returns:
            Full URL for the endpoint
        """
        if self.api_base:
            return f"{self.api_base.rstrip('/')}/{endpoint.lstrip('/')}"
        return endpoint