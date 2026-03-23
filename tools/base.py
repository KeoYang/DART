"""
Base classes for tools.

This module defines the base classes that all tools
must implement to be used with the Agent SDK.

Tools are executable actions that the agent can call
to perform specific tasks (API calls, computations, etc.).
"""
import inspect
from typing import Any, Dict, Callable, Union, Optional, List, get_args, get_origin
from abc import ABC, abstractmethod
from dataclasses import dataclass

from agent_sdk.core.action import ActionSpec, Action, BaseActionExecutor, ActionExecutionResult
from agent_sdk.core.exceptions import ToolError


@dataclass
class ToolConfig:
    """
    Configuration for a tool.
    """
    name: str
    """Tool name"""
    
    description: str
    """Description of what tool does"""
    
    required_inputs: Dict[str, type] = None
    """Required inputs and their types"""
    
    optional_inputs: Dict[str, Any] = None
    """Optional inputs and their default values"""
    
    outputs: Dict[str, type] = None
    """Outputs and their types"""
    
    metadata: Dict[str, Any] = None
    """Additional metadata"""
    
    required_memory_keys: set = None
    """Keys to read from global memory (explicitly declared to avoid naming conflicts)"""
    
    # 新增：上下文感知支持
    accepts_context: bool = False
    """是否接受完整的上下文对象（包括memory、user_input等）"""
    
    context_extractor: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    """从上下文中提取所需数据的函数"""
    
    # 新增：偏好提取支持
    preference_fields: Optional[List[str]] = None
    """工具可以从memory中读取的偏好字段列表（如route_preference、avoid_tolls等）"""
    
    def __post_init__(self):
        if self.required_inputs is None:
            self.required_inputs = {}
        if self.optional_inputs is None:
            self.optional_inputs = {}
        if self.outputs is None:
            self.outputs = {}
        if self.metadata is None:
            self.metadata = {}
        if self.required_memory_keys is None:
            self.required_memory_keys = set()
        if self.preference_fields is None:
            self.preference_fields = []
    
    def to_action_spec(self) -> ActionSpec:
        """
        Convert tool configuration to ActionSpec.
        
        Returns:
            ActionSpec for this tool
        """
        return ActionSpec(
            name=self.name,
            description=self.description,
            required_inputs=list(self.required_inputs.keys()),
            produces_outputs=list(self.outputs.keys()),
            metadata=self.metadata
        )


class BaseTool(ABC):
    """
    Abstract base class for tools.
    
    All tools must implement this interface to be
    used with the Agent SDK.
    """
    
    @property
    @abstractmethod
    def config(self) -> ToolConfig:
        """
        Get the tool's configuration.
        
        Returns:
            ToolConfig describing this tool
        """
        pass
    
    @abstractmethod
    def execute(
        self,
        inputs: Dict[str, Any],
        memory: Dict[str, Any]
    ) -> Union[Dict[str, Any], ActionExecutionResult]:
        """
        Execute the tool.
        Returns either a raw dictionary (implicit OK) or an ActionExecutionResult.
        
        Args:
            inputs: Input parameters for the tool
            memory: Current memory state
            
        Returns:
            Dictionary of outputs to be merged into memory
            
        Raises:
            ToolError: If tool execution fails
        """
        pass
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> None:
        """
        Validate tool inputs against configuration.
        
        Args:
            inputs: Input parameters to validate
            
        Raises:
            ToolError: If inputs are invalid
        """
        # Check required inputs
        for key, expected_type in self.config.required_inputs.items():
            if not isinstance(key, str) or not key.strip():
                raise ToolError(
                    f"Invalid required input schema key: {key!r}"
                )
            if key not in inputs:
                raise ToolError(f"Missing required input: {key}")

            # Check type if specified (supports typing generics)
            value = inputs[key]
            if expected_type and not self._is_type_compatible(value, expected_type):
                raise ToolError(
                    f"Invalid type for {key}: expected {expected_type}, got {type(value)}"
                )
        
        # Check unknown inputs (warn but allow)
        unknown_inputs = set(inputs.keys()) - set(self.config.required_inputs.keys()) - set(self.config.optional_inputs.keys())
        if unknown_inputs:
            # Could log a warning here
            pass

    def _is_type_compatible(self, value: Any, expected_type: Any) -> bool:
        """Type compatibility checker with typing generic support."""
        if expected_type is Any:
            return True

        # Keep existing behavior: int is accepted for float.
        if expected_type is float and isinstance(value, int):
            return True

        origin = get_origin(expected_type)
        args = get_args(expected_type)

        if origin is None:
            try:
                return isinstance(value, expected_type)
            except TypeError:
                # Unsupported runtime typing object: fail-open for compatibility.
                return True

        if origin is Union:
            return any(self._is_type_compatible(value, option) for option in args)

        if origin is list:
            if not isinstance(value, list):
                return False
            item_type = args[0] if args else Any
            return all(self._is_type_compatible(item, item_type) for item in value)

        if origin is dict:
            if not isinstance(value, dict):
                return False
            key_type = args[0] if len(args) > 0 else Any
            value_type = args[1] if len(args) > 1 else Any
            return all(
                self._is_type_compatible(item_key, key_type)
                and self._is_type_compatible(item_value, value_type)
                for item_key, item_value in value.items()
            )

        try:
            return isinstance(value, origin)
        except TypeError:
            return True


class SimpleTool(BaseTool):
    """
    Simple tool that wraps a function.
    
    This allows easy creation of tools from Python functions
    without creating a full class.
    And supports native python function signatures.
    
    参数注入策略：
    1. 优先从 inputs 中获取参数（显式传入）
    2. 如果没有，且参数名是 'memory'，注入整个 memory 对象
    3. 如果没有，且参数名在 tool_config.required_memory_keys 中，从 memory 中获取
    4. 否则报错
    """
    
    def __init__(
        self,
        config: ToolConfig,
        handler:  Callable
    ):
        """
        Initialize the simple tool.
        
        Args:
            config: Tool configuration
            handler: Function to call when executing the tool
        """
        self._config = config
        self.handler = handler
        # 预先分析签名
        self._sig = inspect.signature(handler)
        self._params = self._sig.parameters
        
        # 获取需要从 memory 读取的参数（显式声明）
        self.required_memory_keys = getattr(config, 'required_memory_keys', set())
        
        # P1-4 fix: Validate handler signature matches config
        self._validate_handler_signature()
    
    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config
    
    def execute(
        self,
        inputs: Dict[str, Any],
        memory: Dict[str, Any]
    ) -> Union[Dict[str, Any], ActionExecutionResult]:
        """
        Execute tool by calling handler function.
        
        Args:
            inputs: Input parameters
            memory: Current memory state
            
        Returns:
            Dictionary of outputs
        """
        self.validate_inputs(inputs)
        
        # --- 安全的参数注入逻辑 ---
        call_kwargs = {}
        
        # 检查handler是否期望接收整个inputs字典作为第一个参数
        param_list = list(self._params.keys())
        if param_list and param_list[0] in ('inputs', 'kwargs', 'args'):
            # 特殊处理：如果第一个参数名是inputs，传入整个inputs字典
            # 如果是kwargs或args，也传入整个inputs字典（兼容性）
            first_param = param_list[0]
            if first_param not in inputs:
                call_kwargs[first_param] = inputs
            else:
                # 如果inputs里有同名键，使用inputs中的值（优先级更高）
                call_kwargs[first_param] = inputs[first_param]
            
            # 处理memory参数
            if 'memory' in param_list and 'memory' not in inputs:
                call_kwargs['memory'] = memory
            
            # 执行函数
            return self.handler(**call_kwargs)
        
        # 标准处理：逐个匹配参数
        for param_name, param in self._params.items():
            # 1. 如果函数显式需要 'memory' 参数，且不在 inputs 里，则注入整个 memory
            if param_name == 'memory' and param_name not in inputs:
                call_kwargs['memory'] = memory
                continue

            # 2. 优先从 inputs 中获取对应参数（显式传入，最安全）
            if param_name in inputs:
                call_kwargs[param_name] = inputs[param_name]
                continue

            # 3. 检查是否启用了上下文感知
            if self.config.accepts_context and param_name == 'context' and param_name not in inputs:
                # 构建上下文对象
                context = {
                    'memory': memory,
                    'user_input': memory.get('user_input', ''),
                    'tool_name': self.config.name
                }
                
                # 如果配置了context_extractor，提取额外信息
                if self.config.context_extractor:
                    extracted = self.config.context_extractor(memory)
                    context.update(extracted)
                
                # 如果配置了preference_fields，提取偏好信息
                if self.config.preference_fields:
                    preferences = {}
                    for field in self.config.preference_fields:
                        if field in memory:
                            preferences[field] = memory[field]
                    if preferences:
                        context['preferences'] = preferences
                
                call_kwargs[param_name] = context
                continue

            # 4. 只有在显式声明的情况下，才从 memory 中获取参数
            # 避免隐式依赖导致的命名冲突
            if param_name in self.required_memory_keys and param_name in memory:
                call_kwargs[param_name] = memory[param_name]
                continue

            # 5. 新增：检查是否在preference_fields中（软依赖）
            # 如果参数在preference_fields中，且在memory中存在，则自动注入
            if (self.config.preference_fields and 
                param_name in self.config.preference_fields and 
                param_name in memory):
                call_kwargs[param_name] = memory[param_name]
                continue

            # 6. 处理默认值
            if param.default != inspect.Parameter.empty:
                # 使用默认值
                continue

            # 7. 必须参数缺失，抛出错误
            raise ToolError(
                f"Tool {self.config.name} missing required argument: {param_name}. "
                f"Either provide it in inputs, add it to required_memory_keys or preference_fields, "
                f"enable accepts_context, or set a default value."
            )

        # 执行函数
        return self.handler(**call_kwargs)

    def _validate_handler_signature(self):
        """验证handler函数签名是否匹配config (P1-4 fix)"""
        handler_params = set(self._params.keys())
        
        # 特殊参数不需要在config中声明
        special_params = {'inputs', 'memory', 'context', 'kwargs', 'args'}
        
        # 检查config中声明但handler中没有的参数
        required_in_config = set(self.config.required_inputs.keys())
        missing_in_handler = required_in_config - handler_params - special_params
        
        if missing_in_handler:
            raise ToolError(
                f"Handler signature missing required parameters from config: "
                f"{missing_in_handler}. "
                f"Handler params: {handler_params}, "
                f"Config required_inputs: {required_in_config}"
            )


class ToolExecutor(BaseActionExecutor):
    """
    Executor for tools.
    
    This executor bridges the Action system with the Tool system.
    """
    
    def __init__(self, tool: BaseTool):
        """
        Initialize the tool executor.
        
        Args:
            tool: The tool to execute
        """
        self.tool = tool
        self.action_spec = tool.config.to_action_spec()
    
    def execute(
        self,
        action: Action,
        memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute the tool.
        
        Args:
            action: The action to execute
            memory: Current memory state
            
        Returns:
            Dictionary of outputs
        """
        try:
            return self.tool.execute(action.inputs, memory)
        except Exception as e:
            raise ToolError(
                f"Tool {self.tool.config.name} execution failed: {str(e)}"
            ) from e
    
    def can_execute(
        self,
        action: Action,
        memory: Dict[str, Any]
    ) -> bool:
        """
        Check if this executor can handle the action.
        
        Args:
            action: The action to check
            memory: Current memory state
            
        Returns:
            True if action name matches tool name
        """
        return action.spec.name == self.tool.config.name
