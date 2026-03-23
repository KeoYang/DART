"""
OpenAI native async LLM implementation

This module provides a true async implementation of OpenAI's LLM API,
avoiding run_in_executor overhead.

Example:
    >>> from agent_sdk.llm.async_base import AsyncLLMFactory, LLMConfig
    >>> from agent_sdk.llm.openai_async import OpenAIAsyncLLM
    >>> 
    >>> # Register the async LLM
    >>> AsyncLLMFactory.register_llm("openai", OpenAIAsyncLLM)
    >>> 
    >>> # Create an instance
    >>> config = LLMConfig(model="gpt-4", api_key="sk-...")
    >>> llm = AsyncLLMFactory.create("openai", config)
    >>> 
    >>> # Use async API
    >>> result = await llm.aplan(context)
"""

import logging
from typing import Any, Dict, List

from .async_base import NativeAsyncLLM, LLMConfig, LLMResponse


logger = logging.getLogger("agent_sdk.llm.openai_async")


class OpenAIAsyncLLM(NativeAsyncLLM):
    """
    Native async OpenAI LLM implementation
    
    This implementation uses OpenAI's async API directly,
    avoiding run_in_executor overhead.
    
    Key features:
    - True async API calls (openai.ChatCompletion.acreate)
    - No thread pool overhead
    - Better concurrency in multi-Agent scenarios
    - Backward compatible with sync methods
    
    Requirements:
        pip install openai>=1.0.0
    
    Example:
        >>> from agent_sdk.llm.openai_async import OpenAIAsyncLLM
        >>> config = LLMConfig(
        ...     model="gpt-4",
        ...     api_key="sk-...",
        ...     temperature=0.7
        ... )
        >>> llm = OpenAIAsyncLLM(config)
        >>> result = await llm.aplan(context)
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize OpenAI async LLM.
        
        Args:
            config: LLM configuration
        """
        super().__init__(config)
        
        # Import OpenAI client
        try:
            import openai
            self._openai = openai
        except ImportError:
            raise ImportError(
                "OpenAI package not found. "
                "Install it with: pip install openai>=1.0.0"
            )
        
        # Initialize async client
        self._async_client = None
        self._sync_client = None
        self._init_clients()
    
    def _init_clients(self):
        """Initialize OpenAI clients."""
        # Async client
        self._async_client = self._openai.AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base,
            timeout=self.config.timeout
        )
        
        # Sync client (for fallback)
        self._sync_client = self._openai.OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base,
            timeout=self.config.timeout
        )
        
        logger.info(f"Initialized OpenAI async LLM: model={self.config.model}")
    
    async def aplan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Plan next action using native async OpenAI API
        
        This method uses true async API calls instead of
        run_in_executor, avoiding thread pool overhead.
        
        Args:
            context: Planning context
            
        Returns:
            PlanningResult with selected action and next state
        """
        # Build prompt
        prompt = self._build_planning_prompt(context)
        
        # Build messages for chat API
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        # Call async API
        try:
            response = await self._async_client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **self.config.metadata
            )
            
            # Parse response
            content = response.choices[0].message.content
            llm_response = LLMResponse(content=content, reasoning=content)
            
            # Convert to PlanningResult
            return llm_response.to_planning_result(
                self._action_specs,
                self._state_enum
            )
            
        except Exception as e:
            logger.error(f"OpenAI async plan() error: {e}", exc_info=True)
            raise
    
    async def async_chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """
        Send chat messages using async OpenAI API
        
        Args:
            messages: List of message dictionaries
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse with the reply
        """
        try:
            # Merge kwargs with config
            params = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                **self.config.metadata,
                **kwargs
            }
            
            # Call async API
            response = await self._async_client.chat.completions.create(
                messages=messages,
                **params
            )
            
            # Parse response
            content = response.choices[0].message.content
            return LLMResponse(content=content, reasoning=content)
            
        except Exception as e:
            logger.error(f"OpenAI async chat() error: {e}", exc_info=True)
            raise
    
    async def async_complete(
        self,
        prompt: str,
        **kwargs
    ) -> LLMResponse:
        """
        Complete a text prompt using async OpenAI API
        
        Args:
            prompt: The prompt to complete
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse with the completion
        """
        try:
            # Merge kwargs with config
            params = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                **self.config.metadata,
                **kwargs
            }
            
            # Call async API
            response = await self._async_client.completions.create(
                prompt=prompt,
                **params
            )
            
            # Parse response
            content = response.choices[0].text
            return LLMResponse(content=content, reasoning=content)
            
        except Exception as e:
            logger.error(f"OpenAI async complete() error: {e}", exc_info=True)
            raise
    
    # ============ Fallback sync methods (backward compatibility) ============
    
    def plan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Synchronous plan method using sync OpenAI API.
        
        This is a fallback for backward compatibility.
        The async methods should be preferred in async contexts.
        
        Args:
            context: Planning context
            
        Returns:
            PlanningResult with selected action and next state
        """
        # Build prompt
        prompt = self._build_planning_prompt(context)
        
        # Build messages for chat API
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        # Call sync API
        try:
            response = self._sync_client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **self.config.metadata
            )
            
            # Parse response
            content = response.choices[0].message.content
            llm_response = LLMResponse(content=content, reasoning=content)
            
            # Convert to PlanningResult
            return llm_response.to_planning_result(
                self._action_specs,
                self._state_enum
            )
            
        except Exception as e:
            logger.error(f"OpenAI sync plan() error: {e}", exc_info=True)
            raise
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """
        Send chat messages using sync OpenAI API.
        
        Args:
            messages: List of message dictionaries
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse with the reply
        """
        try:
            # Merge kwargs with config
            params = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                **self.config.metadata,
                **kwargs
            }
            
            # Call sync API
            response = self._sync_client.chat.completions.create(
                messages=messages,
                **params
            )
            
            # Parse response
            content = response.choices[0].message.content
            return LLMResponse(content=content, reasoning=content)
            
        except Exception as e:
            logger.error(f"OpenAI sync chat() error: {e}", exc_info=True)
            raise
    
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Complete a text prompt using sync OpenAI API.
        
        Args:
            prompt: The prompt to complete
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse with the completion
        """
        try:
            # Merge kwargs with config
            params = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                **self.config.metadata,
                **kwargs
            }
            
            # Call sync API
            response = self._sync_client.completions.create(
                prompt=prompt,
                **params
            )
            
            # Parse response
            content = response.choices[0].text
            return LLMResponse(content=content, reasoning=content)
            
        except Exception as e:
            logger.error(f"OpenAI sync complete() error: {e}", exc_info=True)
            raise


# Auto-register with factory
from .async_base import AsyncLLMFactory
AsyncLLMFactory.register_llm("openai", OpenAIAsyncLLM)