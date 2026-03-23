"""
Action specification and constraints.

This module defines ActionSpec, a declarative description
of an executable action (tool call or special operation).

An ActionSpec describes:
- What the action does.
- What inputs it requires from memory.
- What outputs it will produce.
- Under what conditions it is allowed to run.

Why ActionSpec matters:
- Makes actions self-describing.
- Enables automatic action filtering.
- Prevents invalid tool calls before execution.

Typical usage:
    ActionSpec(
        name="search_poi",
        required_inputs=["city_code", "query"],
        produces_outputs=["poi_candidates"],
        precondition=lambda memory: "city_code" in memory
    )
"""
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

# Avoid circular import
if TYPE_CHECKING:
    from .cancellation import CancellationToken


class ExecutionStatus(Enum):
    OK = "OK"
    ERROR = "ERROR"
    INTERACTION_REQUIRED = "INTERACTION_REQUIRED"


@dataclass
class InteractionFallback:
    """
    人机协同的回退策略配置
    
    当工具返回INTERACTION_REQUIRED但UI不可用时，SDK可以采用以下回退策略：
    - 'skip': 跳过交互，使用默认值继续
    - 'default': 使用预定义的默认选择
    - 'voice': 通过语音播报选项，等待语音输入
    - 'custom': 使用自定义的回退函数
    """
    mode: str = 'skip'  # 'skip', 'default', 'voice', 'custom'
    default_choice: Any = None  # default模式下的默认值
    voice_prompt: str = None  # voice模式下的语音提示文案
    voice_options: List[str] = None  # voice模式下的可读选项列表
    custom_handler: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None
    # custom_handler: 函数接收(interaction_data, memory)，返回处理后的数据
    
    def apply(
        self,
        interaction_data: Dict[str, Any],
        memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        应用回退策略
        
        Args:
            interaction_data: 工具返回的交互数据
            memory: 当前内存状态
            
        Returns:
            处理后的数据，将合并到memory中
        """
        if self.mode == 'skip':
            # 跳过交互，返回空数据
            return {}
        
        elif self.mode == 'default':
            # 使用默认值
            if self.default_choice is None:
                return {}
            return {"_default_selection": self.default_choice}
        
        elif self.mode == 'voice':
            # 语音模式：将选项信息返回，由外部系统处理语音交互
            result = {
                "_voice_mode": True,
                "_voice_prompt": self.voice_prompt or "请选择一个选项",
                "_voice_options": self.voice_options or [],
                "_interaction_data": interaction_data
            }
            return result
        
        elif self.mode == 'custom' and self.custom_handler:
            # 自定义处理函数
            return self.custom_handler(interaction_data, memory)
        
        else:
            # 未知模式，返回空数据
            return {}


@dataclass
class ActionExecutionResult:
    """
    Standardized result object for action execution.
    Wraps the raw data or error information.
    """
    tool_name: str
    status: ExecutionStatus
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    interaction_schema: Optional[Dict[str, Any]] = None
    interaction_fallback: Optional[InteractionFallback] = None  # 回退策略配置

    @classmethod
    def tool_ok(cls, tool_name: str, data: Optional[Dict[str, Any]] = None) -> "ActionExecutionResult":
        """Factory method for successful execution.
        
        Args:
            tool_name: Name of the tool that executed
            data: Output data from the tool (must be dict or None)
            
        Raises:
            ValueError: If data is not a dictionary or None
        """
        # Validate data parameter
        if data is None:
            data = {}
        elif not isinstance(data, dict):
            raise ValueError(f"data must be a dictionary or None, got {type(data).__name__}")
            
        return cls(
            tool_name=tool_name,
            status=ExecutionStatus.OK,
            data=data,
            error=None
        )

    @classmethod
    def tool_error(cls, tool_name: str, message: str) -> "ActionExecutionResult":
        """Factory method for failed execution."""
        return cls(
            tool_name=tool_name,
            status=ExecutionStatus.ERROR,
            data=None,
            error=message
        )

    @classmethod
    def interaction_required(
        cls,
        tool_name: str,
        data: Dict[str, Any],
        schema: Dict[str, Any] = None,
        fallback: Optional[InteractionFallback] = None
    ) -> "ActionExecutionResult":
        """
        请求人机协同
        
        Args:
            tool_name: 工具名称
            data: 需要展示给用户的数据（如POI列表）
            schema: 交互的描述（如：需要用户选择其一）
            fallback: 回退策略配置
        """
        return cls(
            tool_name=tool_name,
            status=ExecutionStatus.INTERACTION_REQUIRED,
            data=data,
            interaction_schema=schema,
            interaction_fallback=fallback
        )

    @property
    def is_success(self) -> bool:
        return self.status == ExecutionStatus.OK

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "tool": self.tool_name,
            "status": self.status.value,
            "data": self.data,
            "error": self.error
        }


@dataclass
class ActionSpec:
    """
    Specification for an executable action.
    
    An ActionSpec is a declarative description of what an action does,
    what it needs, what it produces, and when it can run.
    """
    
    name: str
    """Unique identifier for this action"""
    
    description: str
    """Human-readable description of what this action does"""
    
    required_inputs: List[str] = field(default_factory=list)
    """Keys from memory that this action requires as input"""
    
    produces_outputs: List[str] = field(default_factory=list)
    """Keys that this action will write to memory upon completion"""
    
    precondition: Optional[Callable[[Dict[str, Any]], bool]] = None
    """
    Optional function that evaluates if action can run.
    Takes memory dict, returns bool.
    """
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata about this action"""
    
    def check_precondition(self, memory: Dict[str, Any]) -> bool:
        """
        Check if this action can run given current memory state.
        
        Args:
            memory: Current memory state as dictionary
            
        Returns:
            True if action can run, False otherwise
        """
        # Check required inputs
        for key in self.required_inputs:
            if key not in memory:
                return False
        
        # Check custom precondition if provided
        if self.precondition is not None:
            return self.precondition(memory)
        
        return True
    
    def get_missing_inputs(self, memory: Dict[str, Any]) -> List[str]:
        """
        Get list of required inputs that are missing from memory.
        
        Args:
            memory: Current memory state as dictionary
            
        Returns:
            List of missing input keys
        """
        missing = []
        for key in self.required_inputs:
            if key not in memory:
                missing.append(key)
        return missing
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert ActionSpec to dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "required_inputs": self.required_inputs,
            "produces_outputs": self.produces_outputs,
            "metadata": self.metadata
        }
    
    def __repr__(self) -> str:
        return f"ActionSpec(name={self.name}, inputs={self.required_inputs}, outputs={self.produces_outputs})"


@dataclass
class Action:
    """
    An instantiated action ready for execution.
    
    An Action is an ActionSpec with specific input parameters bound to it.
    """
    
    spec: ActionSpec
    """The specification for this action"""
    
    inputs: Dict[str, Any] = field(default_factory=dict)
    """Input parameters for this execution"""
    
    def validate_inputs(self, memory: Dict[str, Any]) -> bool:
        """
        Validate that all required inputs are provided.
        
        Args:
            memory: Optional current memory state to check for implicit inputs

        Returns:
            True if all required inputs are present
        """
        mem_dict = memory or {}
        for key in self.spec.required_inputs:
            # 允许参数在 inputs 中，或在 memory 中，或者是特指注入整个 'memory'
            if key not in self.inputs and key not in mem_dict and key != 'memory':
                return False
        return True

    def get_missing_inputs(self, memory: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Get list of required inputs that are not provided.

        Returns:
            List of missing input keys
        """
        missing = []
        mem_dict = memory or {}
        for key in self.spec.required_inputs:
            if key not in self.inputs and key not in mem_dict and key != 'memory':
                missing.append(key)
        return missing
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert Action to dictionary representation."""
        return {
            "spec": self.spec.to_dict(),
            "inputs": self.inputs
        }
    
    def __repr__(self) -> str:
        return f"Action(spec={self.spec.name}, inputs={list(self.inputs.keys())})"


class BaseActionExecutor(ABC):
    """
    Abstract base class for action executors.
    
    Concrete implementations must implement execute method
    which performs actual action logic.
    
    Note: For cooperative cancellation support, executors can
    optionally accept a CancellationToken parameter. If they do,
    they should check token.throw_if_cancelled() periodically.
    """
    
    @abstractmethod
    def execute(
        self,
        action: Action,
        memory: Dict[str, Any],
        token: Optional["CancellationToken"] = None
    ) -> Dict[str, Any]:
        """
        Execute an action and return outputs.
        
        Args:
            action: The action to execute
            memory: Current memory state
            token: Optional cancellation token for cooperative cancellation
            
        Returns:
            Dictionary of outputs to be merged into memory
            
        Raises:
            ExecutionError: If execution fails
            CancelledError: If operation is cancelled via token
        """
        pass
    
    @abstractmethod
    def can_execute(self, action: Action, memory: Dict[str, Any]) -> bool:
        """
        Check if this executor can handle the given action.
        
        Args:
            action: The action to check
            memory: Current memory state
            
        Returns:
            True if this executor can handle the action
        """
        pass