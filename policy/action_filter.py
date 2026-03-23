"""
Action filtering policies.

This module provides mechanisms for filtering available actions
based on various criteria before they are presented to the planner.

Action filters are used to:
- Enforce business rules
- Limit action availability based on context
- Improve planner efficiency by reducing action space
"""

from typing import Any, Dict, List, Callable, Optional
from abc import ABC, abstractmethod

from agent_sdk.core.action import ActionSpec


class ActionFilter(ABC):
    """
    Abstract base class for action filters.
    
    Action filters determine which actions are available
    to the planner at any given time.
    """
    
    @abstractmethod
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Filter actions based on current context.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state
            
        Returns:
            Filtered list of actions
        """
        pass


class CompositeFilter(ActionFilter):
    """
    Filter that combines multiple filters using AND logic.
    
    An action must pass all sub-filters to be included.
    """
    
    def __init__(self, filters: List[ActionFilter]):
        """
        Initialize the composite filter.
        
        Args:
            filters: List of filters to apply in order
        """
        self.filters = filters
    
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Apply all filters in sequence.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state
            
        Returns:
            Actions that pass all filters
        """
        filtered = actions
        for action_filter in self.filters:
            filtered = action_filter.filter(filtered, memory)
        return filtered


class NameFilter(ActionFilter):
    """
    Filter that includes only actions with specific names.
    """
    
    def __init__(self, allowed_names: List[str]):
        """
        Initialize the name filter.
        
        Args:
            allowed_names: List of allowed action names
        """
        self.allowed_names = set(allowed_names)
    
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Filter by action name.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state (unused)
            
        Returns:
            Actions with names in the allowed list
        """
        return [
            action for action in actions
            if action.name in self.allowed_names
        ]


class ExcludeNameFilter(ActionFilter):
    """
    Filter that excludes actions with specific names.
    """
    
    def __init__(self, excluded_names: List[str]):
        """
        Initialize the exclude filter.
        
        Args:
            excluded_names: List of action names to exclude
        """
        self.excluded_names = set(excluded_names)
    
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Exclude actions by name.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state (unused)
            
        Returns:
            Actions not in the excluded list
        """
        return [
            action for action in actions
            if action.name not in self.excluded_names
        ]


class MetadataFilter(ActionFilter):
    """
    Filter based on action metadata.
    
    Filters actions based on key-value pairs in their metadata.
    """
    
    def __init__(
        self,
        key: str,
        required_value: Any,
        allow_missing: bool = True
    ):
        """
        Initialize the metadata filter.
        
        Args:
            key: Metadata key to check
            required_value: Value that the key must have
            allow_missing: Whether to include actions missing the key
        """
        self.key = key
        self.required_value = required_value
        self.allow_missing = allow_missing
    
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Filter by metadata.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state (unused)
            
        Returns:
            Actions with matching metadata
        """
        filtered = []
        for action in actions:
            if self.key in action.metadata:
                if action.metadata[self.key] == self.required_value:
                    filtered.append(action)
            elif self.allow_missing:
                filtered.append(action)
        return filtered


class CustomFilter(ActionFilter):
    """
    Filter that uses a custom function.
    
    Allows arbitrary filtering logic.
    """
    
    def __init__(self, filter_func: Callable[[ActionSpec, Dict[str, Any]], bool]):
        """
        Initialize the custom filter.
        
        Args:
            filter_func: Function that takes (action, memory) and returns True to include
        """
        self.filter_func = filter_func
    
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Filter using custom function.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state
            
        Returns:
            Actions that pass the custom filter
        """
        return [
            action for action in actions
            if self.filter_func(action, memory)
        ]


class MaxActionCountFilter(ActionFilter):
    """
    Filter that limits the number of actions.
    
    Useful for preventing overwhelming the planner with too many options.
    """
    
    def __init__(self, max_count: int, priority_key: Optional[str] = None):
        """
        Initialize the max count filter.
        
        Args:
            max_count: Maximum number of actions to return
            priority_key: Metadata key to use for prioritization (higher = higher priority)
        """
        self.max_count = max_count
        self.priority_key = priority_key
    
    def filter(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Limit number of actions.
        
        Args:
            actions: List of all available action specifications
            memory: Current memory state (unused)
            
        Returns:
            At most max_count actions, prioritized if priority_key is set
        """
        if len(actions) <= self.max_count:
            return actions
        
        if self.priority_key:
            # Sort by priority (higher first)
            sorted_actions = sorted(
                actions,
                key=lambda a: a.metadata.get(self.priority_key, 0),
                reverse=True
            )
            return sorted_actions[:self.max_count]
        else:
            # Just take the first max_count actions
            return actions[:self.max_count]