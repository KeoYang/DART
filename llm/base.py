"""
LLM abstraction interface.

This module defines the BaseLLM interface that all LLM
implementations must follow. This allows the SDK to work
with different LLM providers (OpenAI, Anthropic, local models, etc.)
through a consistent interface.

The LLM module is responsible for:
- Interfacing with LLM APIs
- Formatting prompts and parsing responses
- Handling LLM-specific configurations
"""

import asyncio
import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Union, TYPE_CHECKING
from abc import ABC, abstractmethod
from dataclasses import dataclass

from agent_sdk.core.action import Action, ActionSpec
from agent_sdk.core.state import AgentState
from agent_sdk.core.planner import PlanningError


if TYPE_CHECKING:
    from agent_sdk.core.planner import PlanningResult

logger = logging.getLogger("agent_sdk.llm")


@dataclass
class LLMResourceBudget:
    """
    Resource budget constraints for LLM execution.

    These limits are provider-agnostic and can be used by local/edge backends
    to reject or clamp expensive requests before they hit runtime resources.
    """

    max_input_tokens: Optional[int] = None
    """Hard limit for estimated input tokens per request"""

    max_output_tokens: Optional[int] = None
    """Hard limit for generated tokens per request"""

    max_total_tokens: Optional[int] = None
    """Hard limit for input+output token budget per request"""


@dataclass
class LLMConfig:
    """
    Configuration for LLM connections.
    """
    model: str
    """Model name or identifier"""
    
    api_key: Optional[str] = None
    """API key for authentication"""
    
    api_base: Optional[str] = None
    """Base URL for API endpoints"""
    
    temperature: float = 0.7
    """Sampling temperature (0.0 to 1.0)"""
    
    max_tokens: Optional[int] = None
    """Maximum tokens to generate"""
    
    timeout: int = 30
    """Request timeout in seconds"""

    backend: Optional[str] = None
    """Optional backend selector (e.g. mock/openai_compatible/llama_cpp/vllm)"""

    quantization: Optional[str] = None
    """Optional quantization profile (e.g. q4_k_m, int8, fp16)"""

    context_window: Optional[int] = None
    """Optional context window token limit"""

    resource_budget: Optional[Union["LLMResourceBudget", Dict[str, Any]]] = None
    """Optional resource budget for request token limits"""
    
    metadata: Dict[str, Any] = None
    """Additional configuration metadata"""
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.resource_budget is None:
            self.resource_budget = LLMResourceBudget()
        elif isinstance(self.resource_budget, dict):
            self.resource_budget = LLMResourceBudget(**self.resource_budget)
        elif not isinstance(self.resource_budget, LLMResourceBudget):
            raise TypeError(
                "resource_budget must be LLMResourceBudget, dict, or None"
            )


@dataclass
class LLMResponse:
    """
    Response from an LLM.
    """
    content: str
    """The text content of the response"""
    
    action_name: Optional[str] = None
    """Name of the action to execute (if any)"""
    
    action_inputs: Optional[Dict[str, Any]] = None
    """Inputs for the action (if any)"""
    
    next_state: Optional[str] = None
    """Name of the next state (if any)"""
    
    reasoning: Optional[str] = None
    """Explanation for the decision"""
    
    metadata: Dict[str, Any] = None
    """Additional response metadata"""
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_planning_result(
        self,
        action_specs: Dict[str, ActionSpec],
        state_enum: type
    ) -> "PlanningResult":
        """
        Convert LLM response to PlanningResult.
        
        Args:
            action_specs: Dictionary mapping action names to specs
            state_enum: The state enum class
            
        Returns:
            PlanningResult converted from LLM response
        """
        from agent_sdk.core.planner import PlanningResult
        
        # Get action spec if action name provided
        action = None
        if self.action_name and self.action_name in action_specs:
            spec = action_specs[self.action_name]
            action = Action(
                spec=spec,
                inputs=self.action_inputs or {}
            )
        
        # Get next state if provided (P0-2 fix: add warning for invalid state)
        next_state = None
        if self.next_state:
            try:
                next_state = state_enum[self.next_state]
            except (KeyError, AttributeError) as e:
                # Log warning instead of silently ignoring
                logger.warning(
                    f"LLM returned invalid next state '{self.next_state}'. "
                    f"Valid states: {[s.name for s in state_enum]}. "
                    f"Error: {e}"
                )
                # Store invalid state in metadata for debugging
                self.metadata['invalid_next_state'] = self.next_state
                self.metadata['invalid_state_error'] = str(e)
                raise PlanningError(
                    f"LLM hallucinated invalid state: {self.next_state}. "
                    f"Valid states: {[s.name for s in state_enum]}. "
                    f"Error: {e}"
                )
        
        return PlanningResult(
            action=action,
            next_state=next_state,
            reasoning=self.reasoning or self.content,
            metadata=self.metadata
        )


class BaseLLM(ABC):
    """
    Abstract base class for LLM implementations.
    
    All LLM providers (OpenAI, Anthropic, local models, etc.)
    must implement this interface to be used with the SDK.
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize the LLM with configuration.
        
        Args:
            config: LLM configuration
        """
        self.config = config
        self._action_specs: Dict[str, ActionSpec] = {}
        self._state_enum: Optional[type[Enum]] = None
    
    def register_actions(self, action_specs: List[ActionSpec]) -> None:
        """
        Register available actions for the LLM.
        
        Args:
            action_specs: List of action specifications
        """
        self._action_specs = {spec.name: spec for spec in action_specs}
    
    def register_states(self, state_enum: type[Enum]) -> None:
        """
        Register the state enum for the LLM.
        
        Args:
            state_enum: The state enum class
        """
        self._state_enum = state_enum
    
    @abstractmethod
    def plan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Plan next action using the LLM (synchronous version).
        
        This is the main method called by the planner engine.
        It should:
        1. Build a prompt from the context
        2. Call the LLM
        3. Parse the response
        4. Return a PlanningResult
        
        Args:
            context: Planning context containing:
                - current_state: Current FSM state
                - valid_next_states: List of valid next states
                - memory: Current memory state
                - available_actions: List of available actions
                - completeness: Optional completeness report
            
        Returns:
            PlanningResult with the selected action and next state
        """
        pass
    
    async def aplan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Plan next action using the LLM (asynchronous version).
        
        Default implementation wraps the synchronous plan() method
        in asyncio.run_in_executor for backward compatibility.
        
        Subclasses should override this method to provide
        true async implementations that use async LLM APIs.
        
        Args:
            context: Planning context (same as plan())
            
        Returns:
            PlanningResult with the selected action and next state
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.plan, context)
    
    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """
        Send chat messages to the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Additional parameters to pass to the LLM
            
        Returns:
            LLMResponse with the LLM's reply
        """
        pass
    
    @abstractmethod
    def complete(
        self,
        prompt: str,
        **kwargs
    ) -> LLMResponse:
        """
        Complete a text prompt.
        
        Args:
            prompt: The prompt to complete
            **kwargs: Additional parameters to pass to the LLM
            
        Returns:
            LLMResponse with the completion
        """
        pass
    
    def _build_planning_prompt(
        self,
        context: Dict[str, Any]
    ) -> str:
        """
        Build a planning prompt from the context.
        
        This method can be overridden by subclasses to customize
        the prompt format for specific LLMs.
        
        Args:
            context: Planning context
            
        Returns:
            Prompt string for the LLM
        """
        current_state = context.get("current_state", "UNKNOWN")
        valid_next_states = context.get("valid_next_states", [])
        memory = context.get("memory", {})
        available_actions = context.get("available_actions", [])
        completeness = context.get("completeness")
        
        prompt_parts = [
            f"Current State: {current_state}",
            f"\nValid Next States: {', '.join(valid_next_states) if valid_next_states else 'None'}",
            f"\nMemory Contents:",
        ]
        
        # Add memory contents
        for key, value in memory.items():
            prompt_parts.append(f"  - {key}: {value}")
        
        # Add completeness information
        if completeness:
            prompt_parts.append(f"\nData Completeness: {completeness.get('level', 'unknown')}")
            missing = completeness.get('missing_keys', [])
            if missing:
                prompt_parts.append(f"  Missing Keys: {', '.join(missing)}")
        
        # Add available actions
        prompt_parts.append("\nAvailable Actions:")
        for i, action in enumerate(available_actions, 1):
            prompt_parts.append(f"  {i}. {action['name']}: {action['description']}")
            prompt_parts.append(f"     Required Inputs: {', '.join(action.get('required_inputs', []))}")
            prompt_parts.append(f"     Produces Outputs: {', '.join(action.get('produces_outputs', []))}")
        
        # Add instructions
        prompt_parts.append("\n" + "="*50)
        prompt_parts.append("INSTRUCTIONS:")
        prompt_parts.append("Based on the current state, memory, and available actions,")
        prompt_parts.append("decide what to do next. Choose from the available actions")
        prompt_parts.append("or indicate if the task is complete.")
        prompt_parts.append("="*50)
        
        return "\n".join(prompt_parts)
    
    def _parse_planning_response(
        self,
        response: str
    ) -> LLMResponse:
        """
        Parse an LLM response into an LLMResponse object.
        
        This is a default implementation that can be overridden
        by subclasses for specific LLM response formats.
        
        Args:
            response: Raw response string from LLM
            
        Returns:
            Parsed LLMResponse
        """
        # Default implementation returns the raw response as content
        # Subclasses should implement more sophisticated parsing
        return LLMResponse(
            content=response,
            reasoning=response
        )


class MockLLM(BaseLLM):
    """
    Mock LLM for testing purposes.
    
    This mock returns predefined responses without calling
    an actual LLM API, useful for testing and development.
    """
    
    def __init__(self, config: LLMConfig, predefined_responses: Optional[Dict[str, Any]] = None):
        """
        Initialize the mock LLM.
        
        Args:
            config: LLM configuration
            predefined_responses: Optional dictionary mapping states to predefined responses
        """
        super().__init__(config)
        self.predefined_responses = predefined_responses or {}
        self._response_index = 0
    
    def plan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        Return a predefined planning result.
        
        Args:
            context: Planning context
            
        Returns:
            PlanningResult from predefined responses or a default result
        """
        from agent_sdk.core.planner import PlanningResult
        
        current_state = context.get("current_state", "")
        
        # Check for predefined response
        if current_state in self.predefined_responses:
            response_data = self.predefined_responses[current_state]
            
            if isinstance(response_data, PlanningResult):
                return response_data
            
            # If it's a dict, convert to PlanningResult
            if isinstance(response_data, dict):
                action_name = response_data.get("action_name")
                next_state_name = response_data.get("next_state")
                
                action = None
                if action_name and action_name in self._action_specs:
                    action = Action(
                        spec=self._action_specs[action_name],
                        inputs=response_data.get("action_inputs", {})
                    )
                
                next_state = None
                if next_state_name and self._state_enum:
                    try:
                        next_state = self._state_enum[next_state_name]
                    except (KeyError, AttributeError):
                        pass
                
                return PlanningResult(
                    action=action,
                    next_state=next_state,
                    reasoning=response_data.get("reasoning", "Mock response"),
                    metadata=response_data.get("metadata", {})
                )
        
        # Default: return stop action
        return PlanningResult(
            action=None,
            next_state=None,
            reasoning="Mock LLM: No predefined response for this state",
            metadata={"mock_response": True}
        )
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """Return mock chat response."""
        return LLMResponse(
            content="Mock chat response",
            reasoning="Mock response"
        )
    
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """Return mock completion."""
        return LLMResponse(
            content="Mock completion",
            reasoning="Mock completion"
        )
