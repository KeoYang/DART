"""
Tool and action registry.

This module manages the collection of available actions/tools
that the Agent is allowed to use during planning.

Responsibilities:
- Register ActionSpec definitions.
- Provide filtered action lists to the planner.
- Act as a capability boundary for the Agent.

Why this matters:
- Prevents the LLM from hallucinating tools.
- Makes Agent capabilities explicit and inspectable.
- Enables dynamic capability loading in the future.
"""

from typing import Any, Dict, List, Optional
from agent_sdk.core.action import ActionSpec
from agent_sdk.core.exceptions import ToolError
from agent_sdk.tools.base import BaseTool, ToolExecutor


class ToolRegistry:
    """
    Registry for managing available tools and actions.
    
    This registry maintains a collection of ActionSpecs
    that define what actions the agent can perform.
    """
    
    def __init__(self):
        """Initialize the registry."""
        self._action_specs: Dict[str, ActionSpec] = {}
        self._tools: Dict[str, BaseTool] = {}
    
    def register_action_spec(self, action_spec: ActionSpec) -> None:
        """
        Register an action specification.
        
        Args:
            action_spec: The action specification to register
            
        Raises:
            ToolError: If an action with the same name is already registered
        """
        if action_spec.name in self._action_specs:
            raise ToolError(
                f"Action '{action_spec.name}' is already registered"
            )
        
        self._action_specs[action_spec.name] = action_spec
    
    def register_action_specs(self, action_specs: List[ActionSpec]) -> None:
        """
        Register multiple action specifications.
        
        Args:
            action_specs: List of action specifications to register
        """
        for action_spec in action_specs:
            self.register_action_spec(action_spec)
    
    def register_tool(self, tool: BaseTool) -> None:
        """
        Register a tool.
        
        Args:
            tool: The tool to register
        """
        action_spec = tool.config.to_action_spec()
        self.register_action_spec(action_spec)
        self._tools[tool.config.name] = tool
    
    def register_tools(self, tools: List[BaseTool]) -> None:
        """
        Register multiple tools.
        
        Args:
            tools: List of tools to register
        """
        for tool in tools:
            self.register_tool(tool)
    
    def unregister_action(self, action_name: str) -> bool:
        """
        Unregister an action by name.
        
        Args:
            action_name: Name of the action to unregister
            
        Returns:
            True if action was unregistered, False if not found
        """
        if action_name in self._action_specs:
            del self._action_specs[action_name]
            if action_name in self._tools:
                del self._tools[action_name]
            return True
        return False
    
    def get_action_spec(self, action_name: str) -> Optional[ActionSpec]:
        """
        Get an action specification by name.
        
        Args:
            action_name: Name of the action to get
            
        Returns:
            ActionSpec if found, None otherwise
        """
        return self._action_specs.get(action_name)
    
    def get_tool(self, tool_name: str) -> Optional[BaseTool]:
        """
        Get a tool by name.
        
        Args:
            tool_name: Name of the tool to get
            
        Returns:
            BaseTool if found, None otherwise
        """
        return self._tools.get(tool_name)
    
    def get_all_action_specs(self) -> List[ActionSpec]:
        """
        Get all registered action specifications.
        
        Returns:
            List of all ActionSpecs
        """
        return list(self._action_specs.values())
    
    def get_all_tools(self) -> List[BaseTool]:
        """
        Get all registered tools.
        
        Returns:
            List of all BaseTools
        """
        return list(self._tools.values())
    
    def get_available_actions(
        self,
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Get list of actions available given current memory state.
        
        This filters actions based on their preconditions
        and memory requirements.
        
        Args:
            memory: Current memory state
            
        Returns:
            List of actions that can be executed
        """
        available = []
        
        for action_spec in self._action_specs.values():
            # Check if action can be run given current memory
            if action_spec.check_precondition(memory):
                available.append(action_spec)
        
        return available
    
    def create_executor(self) -> Dict[str, ToolExecutor]:
        """
        Create executors for all registered tools.
        
        Returns:
            Dictionary mapping action names to ToolExecutors
        """
        executors = {}
        
        for tool in self._tools.values():
            executor = ToolExecutor(tool)
            executors[tool.config.name] = executor
        
        return executors
    
    def list_actions(self) -> List[str]:
        """
        Get list of registered action names.
        
        Returns:
            List of action names
        """
        return list(self._action_specs.keys())
    
    def list_tools(self) -> List[str]:
        """
        Get list of registered tool names.
        
        Returns:
            List of tool names
        """
        return list(self._tools.keys())
    
    def has_action(self, action_name: str) -> bool:
        """
        Check if an action is registered.
        
        Args:
            action_name: Name of the action to check
            
        Returns:
            True if action is registered
        """
        return action_name in self._action_specs
    
    def has_tool(self, tool_name: str) -> bool:
        """
        Check if a tool is registered.
        
        Args:
            tool_name: Name of the tool to check
            
        Returns:
            True if tool is registered
        """
        return tool_name in self._tools
    
    def get_action_count(self) -> int:
        """Get number of registered actions."""
        return len(self._action_specs)
    
    def get_tool_count(self) -> int:
        """Get number of registered tools."""
        return len(self._tools)
    
    def clear(self) -> None:
        """Clear all registered actions and tools."""
        self._action_specs.clear()
        self._tools.clear()
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert registry to dictionary representation.
        
        Returns:
            Dictionary with registry information
        """
        return {
            "action_count": self.get_action_count(),
            "tool_count": self.get_tool_count(),
            "actions": [
                action_spec.to_dict()
                for action_spec in self._action_specs.values()
            ],
            "tools": [
                {
                    "name": tool.config.name,
                    "description": tool.config.description
                }
                for tool in self._tools.values()
            ]
        }