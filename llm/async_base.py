"""
Native async LLM interface (原生异步LLM).

This module extends the BaseLLM interface with native async implementations,
avoiding the overhead of run_in_executor and thread pools.

Key improvements:
- True async LLM API calls (using async/await directly)
- No thread pool overhead
- Better concurrency performance
- Reduced CPU usage in multi-Agent scenarios

Design principles:
- Backward compatible (fallback to sync implementation)
- Progressive enhancement (start with sync, migrate to async)
- Provider-specific optimizations (OpenAI, Anthropic, etc.)
"""

import asyncio
import logging
from typing import Any, Dict, List
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .base import BaseLLM, LLMConfig, LLMResponse

logger = logging.getLogger("agent_sdk.llm.async_base")


@dataclass
class AsyncLLMConfig(LLMConfig):
    """
    Configuration for async LLM implementations.
    
    Extends LLMConfig with async-specific settings:
    - max_concurrent: Maximum number of concurrent requests
    - queue_timeout: Timeout for queuing requests
    
    Example:
        >>> config = AsyncLLMConfig(
        ...     model="gpt-4",
        ...     timeout=30.0,
        ...     max_concurrent=4
        ... )
    """
    max_concurrent: int = 1
    """Maximum concurrent requests (default: 1 for single-core NPU)"""
    
    queue_timeout: float = 5.0
    """Timeout for queue operations (seconds)"""


class NativeAsyncLLM(BaseLLM, ABC):
    """
    Abstract base class for native async LLM implementations.
    
    This class extends BaseLLM with true async implementations
    that avoid run_in_executor overhead.
    
    Key differences from BaseLLM:
    1. aplan() must be implemented (not using run_in_executor)
    2. async_chat() and async_complete() methods
    3. Better resource utilization in multi-Agent scenarios
    
    Example:
        >>> class OpenAIAPI(NativeAsyncLLM):
        ...     async def aplan(self, context: Dict[str, Any]) -> PlanningResult:
        ...         # Use async API directly
        ...         response = await openai.ChatCompletion.acreate(...)
        ...         return self._parse_response(response)
    """
    
    @abstractmethod
    async def aplan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Plan next action using native async LLM API.
        
        This method MUST be implemented by subclasses.
        It should use true async APIs (e.g., openai.acompletion)
        instead of wrapping sync code in run_in_executor.
        
        Args:
            context: Planning context (same as BaseLLM.plan())
            
        Returns:
            PlanningResult with selected action and next state
        """
        pass
    
    @abstractmethod
    async def async_chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """
        Send chat messages using async API.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Additional parameters to pass to LLM
            
        Returns:
            LLMResponse with the LLM's reply
        """
        pass
    
    @abstractmethod
    async def async_complete(
        self,
        prompt: str,
        **kwargs
    ) -> LLMResponse:
        """
        Complete a text prompt using async API.
        
        Args:
            prompt: The prompt to complete
            **kwargs: Additional parameters to pass to LLM
            
        Returns:
            LLMResponse with the completion
        """
        pass
    
    # ============ Fallback to sync methods (backward compatibility) ============
    
    def plan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Synchronous plan method (fallback).
        
        This method runs the async aplan() method in an event loop.
        It's provided for backward compatibility when async is not available.
        
        Args:
            context: Planning context
            
        Returns:
            PlanningResult with selected action and next state
        """
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "NativeAsyncLLM.plan() cannot be called from a running event loop. "
                "Use 'await aplan(...)' in async contexts."
            )
        except RuntimeError as e:
            # RuntimeError from get_running_loop() means no running loop.
            if str(e).startswith("NativeAsyncLLM.plan()"):
                raise
            return asyncio.run(self.aplan(context))
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """
        Synchronous chat method (fallback).
        
        Args:
            messages: List of message dictionaries
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse
        """
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "NativeAsyncLLM.chat() cannot be called from a running event loop. "
                "Use 'await async_chat(...)' in async contexts."
            )
        except RuntimeError as e:
            if str(e).startswith("NativeAsyncLLM.chat()"):
                raise
            return asyncio.run(self.async_chat(messages, **kwargs))
    
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Synchronous complete method (fallback).
        
        Args:
            prompt: The prompt to complete
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse
        """
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "NativeAsyncLLM.complete() cannot be called from a running event loop. "
                "Use 'await async_complete(...)' in async contexts."
            )
        except RuntimeError as e:
            if str(e).startswith("NativeAsyncLLM.complete()"):
                raise
            return asyncio.run(self.async_complete(prompt, **kwargs))


class AsyncLLMFactory:
    """
    Factory for creating async LLM instances.
    
    This factory provides a convenient way to create native async
    LLM instances with proper configuration.
    
    Example:
        >>> factory = AsyncLLMFactory()
        >>> openai_llm = factory.create("openai", model="gpt-4")
        >>> result = await openai_llm.aplan(context)
    """
    
    _llm_registry = {}
    
    @classmethod
    def register_llm(cls, provider: str, llm_class: type):
        """
        Register an async LLM class.
        
        Args:
            provider: Provider name (e.g., "openai", "anthropic")
            llm_class: The LLM class (must inherit from NativeAsyncLLM)
        """
        cls._llm_registry[provider] = llm_class
        logger.info(f"Registered async LLM: {provider} -> {llm_class.__name__}")
    
    @classmethod
    def create(
        cls,
        provider: str,
        config: LLMConfig
    ) -> NativeAsyncLLM:
        """
        Create an async LLM instance.
        
        Args:
            provider: Provider name
            config: LLM configuration
            
        Returns:
            NativeAsyncLLM instance
            
        Raises:
            ValueError: If provider is not registered
        """
        if provider not in cls._llm_registry:
            raise ValueError(
                f"Unknown LLM provider: {provider}. "
                f"Available: {list(cls._llm_registry.keys())}"
            )
        
        llm_class = cls._llm_registry[provider]
        return llm_class(config)
    
    @classmethod
    def get_available_providers(cls) -> List[str]:
        """
        Get list of available LLM providers.
        
        Returns:
            List of provider names
        """
        return list(cls._llm_registry.keys())
