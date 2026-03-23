"""
Multi-Agent Orchestrator for coordinating multiple Agent instances.

This module provides AgentOrchestrator which manages multiple agents,
providing communication, shared memory, and scheduling functionality.

Key components:
- AgentRegistry: Register and manage agent instances
- SharedMemory: Global shared memory accessible by all agents (P0-4-FINAL-2 optimized)
- MessageBus: Inter-agent communication system
- Scheduler: Agent execution scheduler

✅ P0-4-FINAL-2: Implemented write-time deep freezing + zero-copy read + explicit mutability
"""

from types import MappingProxyType
from typing import Any, Dict, List, Optional, Callable, Mapping, Sequence
from collections import deque
import threading
import time
import asyncio
import pickle
from copy import deepcopy
import logging

from agent_sdk.runtime.agent import Agent
from agent_sdk.core.memory import Memory
from agent_sdk.core.action import ExecutionStatus
from agent_sdk.core.driving_context_guard import DrivingContextGuard, TriggerPriority
from agent_sdk.core.handoff import (
    HandoffCoordinator,
    HandoffResult,
    IntentRegistry
)
from agent_sdk.core.router_agent import RouterAgent
from agent_sdk.core.trace_context import get_trace_manager, trace_span

logger = logging.getLogger("agent_sdk.orchestrator")


class AgentMessage:
    """
    Agent 消息，支持 Correlation ID 追踪（P1-2）。
    
    ✅ NEW: 添加 correlation_id 字段，支持请求-响应匹配和调用链追踪。
    """
    
    def __init__(
        self,
        sender: str,
        recipient: str,
        content: Dict[str, Any],
        message_type: str = "default",
        correlation_id: Optional[str] = None,
        parent_span_id: Optional[str] = None
    ):
        """
        Initialize a message.
        
        Args:
            sender: Name of the sending agent
            recipient: Name of the receiving agent
            content: Message content dictionary
            message_type: Type of message (e.g., 'request', 'response', 'broadcast')
            correlation_id: Correlation ID for request-response matching
            parent_span_id: Parent span ID for distributed tracing
        """
        self.sender = sender
        self.recipient = recipient
        self.content = content
        self.message_type = message_type
        self.timestamp = time.time()
        
        # ✅ NEW: Correlation ID 追踪
        self.correlation_id = correlation_id
        self.parent_span_id = parent_span_id
    
    def __repr__(self) -> str:
        cid = f" [cid={self.correlation_id[:8]}]" if self.correlation_id else ""
        return f"AgentMessage({self.sender}->{self.recipient}: {self.message_type}{cid})"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "message_type": self.message_type,
            "timestamp": self.timestamp,
            "correlation_id": self.correlation_id,
            "parent_span_id": self.parent_span_id
        }


# 保持向后兼容的别名
Message = AgentMessage


class SharedMemory(Memory):
    """
    共享内存工业级优化版（P0-4-FINAL-2）。
    
    核心架构哲学：
    1. 写时深度冻结（Write-time Deep Freezing）：
       - 在数据存入SharedMemory的那一刻，递归冻结所有嵌套结构
       - 将所有dict转为MappingProxyType，所有list转为tuple
       - 彻底封死"嵌套修改污染数据"的风险
    
    2. 零拷贝读取（Zero-copy Read）：
       - 读取时直接返回已冻结的不可变对象
       - 完全零开销，性能最优
    
    3. 显式可变性（Explicit Mutability）：
       - get()：只读视图，零拷贝，推荐使用
       - get_mutable_copy()：显式深拷贝，明确声明有开销
       - 通过API设计强制隔离读写语义，防呆设计
    
    防呆设计（Poka-yoke）：
    - API层面强制隔离读写语义
    - 静态类型提示在编译期拦截错误
    - 运行时任何修改尝试都会抛出TypeError
    """
    
    def __init__(
        self,
        initial_data: Optional[Dict[str, Any]] = None,
        max_size: int = 1000,
        enable_history: bool = True
    ):
        """
        初始化共享内存。
        
        Args:
            initial_data: 可选的初始数据（会被自动深度冻结）
            max_size: 最大条目数（比私有内存更大）
            enable_history: 是否启用变更追踪（共享内存默认True）
        """
        super().__init__(
            initial_data=None,  # 初始数据稍后冻结后再存入
            max_size=max_size,
            enable_history=enable_history
        )
        # Use a single reentrant lock for all operations to prevent data races
        self._lock = threading.RLock()
        
        # 初始数据需要深度冻结
        if initial_data:
            frozen_data = {k: self._deep_freeze(v) for k, v in initial_data.items()}
            with self._lock:
                for key, value in frozen_data.items():
                    super().set(key, value, track=False)
    
    def _deep_freeze(self, value: Any, memo: Optional[Dict[int, Any]] = None) -> Any:
        """
        递归深度冻结（写时深度冻结）。
        
        这是安全保证的核心：在写入时递归冻结所有嵌套结构，
        彻底封死"修改嵌套字段污染数据"的风险。
        
        ✅ 架构师建议：加入循环引用防御（Circular Reference Defense）
        
        Args:
            value: 要冻结的值
            memo: 循环引用检测字典（内部使用）
        
        Returns:
            100%不可变对象
        
        Examples:
            >>> data = {"pois": [{"name": "A"}, {"name": "B"}]}
            >>> frozen = self._deep_freeze(data)
            >>> frozen  # MappingProxyType({'pois': ({'name': 'A'}, {'name': 'B'})})
            >>> frozen["pois"][0]["name"] = "C"  # TypeError!
        """
        if memo is None:
            memo = {}
        
        # ✅ 架构师建议：循环引用防御
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        
        # 处理可变容器类型
        if isinstance(value, dict):
            # 递归冻结字典的所有value，并返回MappingProxyType
            memo[obj_id] = {}  # 先占位
            frozen_dict = MappingProxyType({
                k: self._deep_freeze(v, memo) for k, v in value.items()
            })
            memo[obj_id] = frozen_dict
            return frozen_dict
        elif isinstance(value, list):
            # 递归冻结列表的所有元素，并转为tuple
            memo[obj_id] = None  # 先占位
            frozen_list = tuple(self._deep_freeze(x, memo) for x in value)
            memo[obj_id] = frozen_list
            return frozen_list
        elif isinstance(value, set):
            # 递归冻结集合的所有元素，并转为frozenset
            memo[obj_id] = None  # 先占位
            frozen_set = frozenset(self._deep_freeze(x, memo) for x in value)
            memo[obj_id] = frozen_set
            return frozen_set
        
        # ✅ 架构师建议：自定义对象不可变性警告
        if hasattr(value, '__dict__'):
            logger.warning(
                f"SharedMemory 接收到非标准且未冻结的自定义对象: {type(value)}。 "
                f"请使用 Pydantic(frozen=True) 或基础数据结构，否则无法保证数据隔离安全！"
            )
        
        # 原子类型（int, str, bool）或已经是不可变的对象，直接返回
        return value
    
    def _deep_copy_mutable(self, value: Any, memo: Optional[Dict[int, Any]] = None) -> Any:
        """
        深拷贝不可变对象为可变对象（内部辅助方法）。
        
        将 MappingProxyType 转为 dict，tuple 转为 list，frozenset 转为 set，
        然后递归深拷贝所有嵌套结构。
        
        Args:
            value: 要拷贝的值
            memo: 循环引用检测字典（内部使用）
        
        Returns:
            可修改的深拷贝副本
        """
        if memo is None:
            memo = {}
        
        # 循环引用检测
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        
        if isinstance(value, MappingProxyType):
            # 递归转换为 dict
            memo[obj_id] = {}  # 先占位
            dict_value = {}
            for k, v in value.items():
                dict_value[k] = self._deep_copy_mutable(v, memo)
            memo[obj_id] = dict_value
            return dict_value
        elif isinstance(value, tuple):
            # 递归转换为 list
            memo[obj_id] = []  # 先占位
            list_value = [self._deep_copy_mutable(item, memo) for item in value]
            memo[obj_id] = list_value
            return list_value
        elif isinstance(value, frozenset):
            # 递归转换为 set
            memo[obj_id] = set()  # 先占位
            set_value = {self._deep_copy_mutable(item, memo) for item in value}
            memo[obj_id] = set_value
            return set_value
        else:
            # 其他类型（包括原子类型和已解冻的dict/list/set）
            # 使用 deepcopy 处理
            try:
                return deepcopy(value)
            except (TypeError, pickle.PickleError) as e:
                logger.warning(f"Failed to deepcopy {type(value)}: {e}, returning shallow copy")
                return value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        【默认且唯一推荐的读取方式】
        获取数据的绝对只读视图（彻底零拷贝）。
        
        返回的数据在底层已被完全冻结，任何修改尝试都会引发TypeError。
        这是性能最优的方式，适合所有只读场景（占90%以上）。
        
        Args:
            key: 键名
            default: 默认值（如果键不存在）
        
        Returns:
            不可变对象（MappingProxyType/tuple/frozenset/原子类型）
        
        Examples:
            >>> # 只读访问（推荐，性能最优）
            >>> poi_list = shared_memory.get("poi_list")
            >>> type(poi_list)  # tuple
            >>> poi_list[0]["name"] = "New"  # TypeError: 'mappingproxy' does not support item assignment
        """
        with self._lock:
            value = super().get(key, default)
        
        # 直接返回已冻结的不可变对象，彻底零拷贝
        return value
    
    def get_mutable_copy(self, key: str, default: Any = None) -> Any:
        """
        【显式意图】获取可修改的深拷贝副本。
        
        如果Agent确实需要基于原数据进行修改，必须调用此API。
        这明确告知开发者：你正在产生CPU和内存开销（深拷贝）。
        
        ✅ 架构师建议：对 MappingProxyType 的深拷贝支持
        
        Args:
            key: 键名
            default: 默认值
        
        Returns:
            可修改的深拷贝副本（dict/list/set）
        
        Examples:
            >>> # 需要修改（显式深拷贝）
            >>> poi_list = shared_memory.get_mutable_copy("poi_list")
            >>> type(poi_list)  # list
            >>> poi_list[0]["name"] = "New"  # ✅ 安全修改
            >>> shared_memory.set("poi_list", poi_list)  # 更新回SharedMemory
        """
        with self._lock:
            value = super().get(key, default)
        
        if value is None:
            return default
        
        # 使用辅助方法递归转换和深拷贝
        return self._deep_copy_mutable(value)
    
    def get_dict(self, key: str) -> Optional[Mapping[str, Any]]:
        """
        【类型提示安全获取】获取字典类型的只读视图。
        
        提供带类型提示的安全获取方法，返回类型为Mapping[str, Any]
        而非Dict[str, Any]，在静态类型检查时拦截修改操作。
        
        Args:
            key: 键名
        
        Returns:
            只读字典映射，如果不存在或类型不匹配则返回None
        
        Examples:
            >>> # 类型安全的只读访问
            >>> poi_dict: Optional[Mapping[str, Any]] = shared_memory.get_dict("poi_data")
            >>> if poi_dict:
            >>>     name = poi_dict["name"]  # ✅ 只读，IDE不会报错
            >>>     # poi_dict["name"] = "New"  # ❌ 类型错误（静态检查拦截）
        """
        with self._lock:
            value = super().get(key, None)
        
        return value if isinstance(value, Mapping) else None
    
    def get_list(self, key: str) -> Optional[Sequence[Any]]:
        """
        【类型提示安全获取】获取列表类型的只读视图。
        
        提供带类型提示的安全获取方法，返回类型为Sequence[Any]
        而非List[Any]，在静态类型检查时拦截修改操作。
        
        Args:
            key: 键名
        
        Returns:
            只读序列，如果不存在或类型不匹配则返回None
        """
        with self._lock:
            value = super().get(key, None)
        
        return value if isinstance(value, Sequence) else None
    
    def set(self, key: str, value: Any, track: bool = True) -> None:
        """
        设置值（自动深度冻结为不可变对象）。
        
        在数据存入的那一刻，执行一次性的深度冻结，将所有dict转为
        MappingProxyType，所有list转为tuple，确保数据100%不可变。
        
        Args:
            key: 键名
            value: 值（会被自动深度冻结）
            track: 是否记录历史
        """
        # 【架构精髓】：写入时递归深度冻结，读取时彻底零拷贝
        frozen_value = self._deep_freeze(value)
        
        with self._lock:
            super().set(key, frozen_value, track)
    
    def update(self, data: Dict[str, Any], track: bool = True) -> None:
        """
        批量更新（自动深度冻结为不可变对象）。
        
        Args:
            data: 要更新的字典（会被自动深度冻结）
            track: 是否记录历史
        """
        # 深度冻结所有值
        frozen_data = {k: self._deep_freeze(v) for k, v in data.items()}
        
        with self._lock:
            super().update(frozen_data, track)
    
    def get_readonly_dict(self) -> Mapping[str, Any]:
        """
        获取整个共享内存的只读字典视图（零拷贝）。
        
        Returns:
            只读字典映射（MappingProxyType）
        """
        with self._lock:
            return MappingProxyType(dict(self._data))
    
    def to_dict(self, deep_copy: bool = False) -> Dict[str, Any]:
        """
        获取快照（深拷贝）。
        
        用于需要完整数据副本的场景（如回滚、调试）。
        
        Args:
            deep_copy: 是否深拷贝（默认False，兼容旧接口）
        
        Returns:
            数据字典
        
        Note:
            默认返回普通dict（可修改），这是为了兼容旧接口。
            如需只读视图，请使用 get_readonly_dict()
        """
        with self._lock:
            if deep_copy:
                # 使用辅助方法递归转换和深拷贝
                return {k: self._deep_copy_mutable(v) for k, v in self._data.items()}
            return dict(self._data)
    
    def snapshot(self) -> Mapping[str, Any]:
        """
        创建快照（深拷贝）。
        
        用于需要完整数据副本的场景（如回滚、调试）。
        
        Returns:
            数据字典深拷贝
        """
        with self._lock:
            # 使用辅助方法递归转换和深拷贝
            return {k: self._deep_copy_mutable(v) for k, v in self._data.items()}


class MessageBus:
    """
    Message bus for inter-agent communication.
    
    Each agent has a private mailbox. Messages are routed
    through this message bus.
    
    ✅ NEW (P1-2): 支持基于 Correlation ID 的请求-响应匹配和调用链追踪。
    """
    
    def __init__(self):
        """Initialize message bus."""
        self._mailboxes: Dict[str, deque] = {}
        self._response_waiters: Dict[str, deque] = {}  # 等待响应的队列
        self._lock = threading.Lock()
    
    def register_agent(self, agent_name: str) -> None:
        """
        Register an agent with message bus.
        
        Args:
            agent_name: Name of agent
        """
        with self._lock:
            if agent_name not in self._mailboxes:
                self._mailboxes[agent_name] = deque(maxlen=100)  # Limit mailbox size
    
    def unregister_agent(self, agent_name: str) -> None:
        """
        Unregister an agent.
        
        Args:
            agent_name: Name of agent
        """
        with self._lock:
            self._mailboxes.pop(agent_name, None)
    
    def send(self, message: Message) -> bool:
        """
        Send a message to a recipient.
        
        Args:
            message: Message to send
            
        Returns:
            True if message was sent successfully
        """
        recipient = message.recipient
        
        with self._lock:
            if recipient not in self._mailboxes:
                return False
            
            self._mailboxes[recipient].append(message)
            return True
    
    def send_broadcast(self, sender: str, content: Dict[str, Any]) -> int:
        """
        Broadcast a message to all agents except sender.
        
        Args:
            sender: Name of the sending agent
            content: Message content
            
        Returns:
            Number of agents the message was sent to
        """
        message = Message(
            sender=sender,
            recipient="*",
            content=content,
            message_type="broadcast"
        )
        
        count = 0
        with self._lock:
            for agent_name, mailbox in self._mailboxes.items():
                if agent_name != sender:
                    mailbox.append(message)
                    count += 1
        
        return count
    
    def receive(self, agent_name: str) -> List[Message]:
        """
        Receive all messages for an agent.
        
        Args:
            agent_name: Name of the receiving agent
            
        Returns:
            List of messages received
        """
        with self._lock:
            if agent_name not in self._mailboxes:
                return []
            
            mailbox = self._mailboxes[agent_name]
            messages = list(mailbox)
            mailbox.clear()
            return messages
    
    def peek(self, agent_name: str) -> List[Message]:
        """
        Peek at messages without clearing mailbox.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            List of messages (without clearing)
        """
        with self._lock:
            if agent_name not in self._mailboxes:
                return []
            
            return list(self._mailboxes[agent_name])
    
    def has_messages(self, agent_name: str) -> bool:
        """
        Check if an agent has pending messages.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            True if there are pending messages
        """
        with self._lock:
            if agent_name not in self._mailboxes:
                return False
            
            return len(self._mailboxes[agent_name]) > 0
    
    # ============ P1-2: Correlation ID 支持 ============
    
    def send_with_correlation(
        self,
        sender: str,
        recipient: str,
        content: Dict[str, Any],
        message_type: str = "default",
        correlation_id: Optional[str] = None,
        parent_span_id: Optional[str] = None
    ) -> Optional[str]:
        """
        发送带 Correlation ID 的消息（P1-2）。
        
        如果没有提供 correlation_id，则自动生成一个。
        
        Args:
            sender: 发送 Agent 名称
            recipient: 接收 Agent 名称
            content: 消息内容
            message_type: 消息类型
            correlation_id: 关联 ID（可选，不提供则自动生成）
            parent_span_id: 父跨度 ID（用于分布式追踪）
            
        Returns:
            Correlation ID，如果发送失败则返回 None
        """
        # 自动生成 Correlation ID
        if not correlation_id:
            trace_manager = get_trace_manager()
            correlation_id = trace_manager._id_generator.generate()
        
        # 创建消息
        message = AgentMessage(
            sender=sender,
            recipient=recipient,
            content=content,
            message_type=message_type,
            correlation_id=correlation_id,
            parent_span_id=parent_span_id
        )
        
        # 发送消息
        if self.send(message):
            return correlation_id
        
        return None
    
    def get_responses(
        self,
        agent_name: str,
        correlation_id: str,
        timeout: float = 5.0
    ) -> List[AgentMessage]:
        """
        获取指定 Correlation ID 的响应消息（P1-2）。
        
        Args:
            agent_name: Agent 名称
            correlation_id: Correlation ID
            timeout: 超时时间（秒）
            
        Returns:
            匹配的消息列表
        """
        start_time = time.time()
        responses = []
        
        while time.time() - start_time < timeout:
            # 检查邮箱
            messages = self.peek(agent_name)
            
            # 过滤匹配的消息
            matching = [msg for msg in messages if msg.correlation_id == correlation_id]
            
            if matching:
                # 移除已匹配的消息
                with self._lock:
                    mailbox = self._mailboxes.get(agent_name)
                    if mailbox:
                        self._mailboxes[agent_name] = deque(
                            [msg for msg in mailbox if msg.correlation_id != correlation_id],
                            maxlen=100
                        )
                
                responses.extend(matching)
                break
            
            # 等待一小段时间
            time.sleep(0.01)
        
        return responses
    
    def get_messages_by_correlation(
        self,
        agent_name: str,
        correlation_id: str
    ) -> List[AgentMessage]:
        """
        获取指定 Correlation ID 的所有消息（非阻塞，P1-2）。
        
        Args:
            agent_name: Agent 名称
            correlation_id: Correlation ID
            
        Returns:
            匹配的消息列表
        """
        messages = self.peek(agent_name)
        return [msg for msg in messages if msg.correlation_id == correlation_id]


class AgentRegistry:
    """
    Registry for managing agent instances.
    """
    
    def __init__(self):
        """Initialize agent registry."""
        self._agents: Dict[str, Agent] = {}
        self._agent_configs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
    
    def register(
        self,
        name: str,
        agent: Agent,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Register an agent.
        
        Args:
            name: Name of the agent
            agent: Agent instance
            config: Optional configuration (priority, capabilities, etc.)
        """
        with self._lock:
            self._agents[name] = agent
            self._agent_configs[name] = config or {}
            if hasattr(agent, "set_display_name"):
                agent.set_display_name(name)
            else:
                agent.name = name  # Backward compatibility
    
    def unregister(self, name: str) -> Optional[Agent]:
        """
        Unregister an agent.
        
        Args:
            name: Name of the agent
            
        Returns:
            The unregistered agent, or None if not found
        """
        with self._lock:
            agent = self._agents.pop(name, None)
            self._agent_configs.pop(name, None)
            return agent
    
    def get(self, name: str) -> Optional[Agent]:
        """
        Get an agent by name.
        
        Args:
            name: Name of the agent
            
        Returns:
            Agent instance or None
        """
        with self._lock:
            return self._agents.get(name)
    
    def get_config(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get agent configuration.
        
        Args:
            name: Name of the agent
            
        Returns:
            Configuration dict or None
        """
        with self._lock:
            return self._agent_configs.get(name)
    
    def list_agents(self) -> List[str]:
        """
        List all registered agent names.
        
        Returns:
            List of agent names
        """
        with self._lock:
            return list(self._agents.keys())
    
    def get_all(self) -> Dict[str, Agent]:
        """
        Get all registered agents.
        
        Returns:
            Dictionary mapping names to agents
        """
        with self._lock:
            return dict(self._agents)


class Scheduler:
    """
    Scheduler for multi-agent execution.
    
    Supports different scheduling strategies:
    - round_robin: Simple fair scheduling
    - priority: Priority-based scheduling
    - event_driven: Only schedule active agents
    """
    
    def __init__(self, strategy: str = "round_robin"):
        """
        Initialize scheduler.
        
        Args:
            strategy: Scheduling strategy ('round_robin', 'priority', 'event_driven')
        """
        self.strategy = strategy
        self._current_index = 0
        self._lock = threading.Lock()
    
    def get_next_agent(
        self,
        agent_names: List[str],
        agent_configs: Dict[str, Dict[str, Any]],
        active_agents: Optional[set] = None,
        registry: Optional[Any] = None
    ) -> Optional[str]:
        """
        Get the next agent to execute.
        
        Args:
            agent_names: List of all agent names
            agent_configs: Agent configuration dictionaries
            active_agents: Set of active agent names (for event-driven scheduling)
            registry: AgentRegistry instance to check sleep status
            
        Returns:
            Name of the next agent to execute, or None
        """
        if not agent_names:
            return None
        
        # Filter out sleeping agents (cooperative scheduling for recovery)
        available_agents = self._filter_sleeping_agents(agent_names, registry)
        
        if not available_agents:
            return None
        
        if self.strategy == "round_robin":
            return self._round_robin(available_agents)
        elif self.strategy == "priority":
            return self._priority(available_agents, agent_configs)
        elif self.strategy == "event_driven":
            return self._event_driven(available_agents, active_agents)
        else:
            return self._round_robin(available_agents)
    
    def _round_robin(self, agent_names: List[str]) -> Optional[str]:
        """Round-robin scheduling."""
        with self._lock:
            if not agent_names:
                return None
            
            agent = agent_names[self._current_index % len(agent_names)]
            self._current_index += 1
            return agent
    
    def _priority(
        self,
        agent_names: List[str],
        agent_configs: Dict[str, Dict[str, Any]]
    ) -> Optional[str]:
        """Priority-based scheduling."""
        # Sort by priority (higher priority first)
        sorted_agents = sorted(
            agent_names,
            key=lambda name: agent_configs.get(name, {}).get("priority", 0),
            reverse=True
        )
        return sorted_agents[0] if sorted_agents else None
    
    def _event_driven(
        self,
        agent_names: List[str],
        active_agents: Optional[set]
    ) -> Optional[str]:
        """Event-driven scheduling."""
        if not active_agents:
            return None
        
        # Only schedule active agents
        active_list = [name for name in agent_names if name in active_agents]
        return self._round_robin(active_list) if active_list else None
    
    def _filter_sleeping_agents(
        self,
        agent_names: List[str],
        registry: Optional[Any]
    ) -> List[str]:
        """
        Filter out agents that are sleeping due to recovery delay.
        
        ✅ FIXED: Added logic to wake up agents with pending input/messages
        to prevent "sensory deadlock" where user input is ignored during sleep.
        
        Args:
            agent_names: List of agent names to filter
            registry: AgentRegistry instance to check sleep status
            
        Returns:
            List of agent names that are awake (or just woke up)
        """
        if not registry:
            return agent_names
        
        now = time.time()
        available_agents = []
        
        for name in agent_names:
            agent = registry.get(name)
            if not agent:
                continue
            
            # Check if agent has sleep management attributes
            if hasattr(agent, '_is_sleeping') and hasattr(agent, '_wakeup_time'):
                if agent._is_sleeping:
                    # ✅ FIX: Check for pending input or messages (avoid "sensory deadlock")
                    # In automotive scenarios, users may input commands via voice during sleep
                    # (e.g., "cancel navigation"). If we skip this agent, user input
                    # cannot be processed, leading to a terrible "no response" experience.
                    has_pending_input = (
                        hasattr(agent, '_input_queue') and 
                        len(agent._input_queue) > 0
                    )
                    has_pending_messages = (
                        hasattr(agent, '_mailbox') and 
                        len(agent._mailbox) > 0
                    )
                    
                    # If there's high-priority input (user input or messages), wake up immediately
                    if has_pending_input or has_pending_messages:
                        agent._is_sleeping = False
                        available_agents.append(name)
                        continue
                    
                    # Check if it's time to wake up
                    if now >= agent._wakeup_time:
                        # Wake up the agent
                        agent._is_sleeping = False
                        available_agents.append(name)
                    # Else: still sleeping, skip this agent
                else:
                    # Agent is awake
                    available_agents.append(name)
            else:
                # Agent doesn't have sleep management, treat as always awake
                available_agents.append(name)
        
        return available_agents


class AgentOrchestrator:
    """
    Main orchestrator for coordinating multiple agents.
    
    Responsibilities:
    - Register/unregister agents
    - Route user input to appropriate agents
    - Manage global shared memory
    - Provide inter-agent communication via message bus
    - Schedule agent execution
    """
    
    def __init__(
        self,
        shared_memory: Optional[SharedMemory] = None,
        scheduler: Optional[Scheduler] = None,
        scheduling_strategy: str = "round_robin"
    ):
        """
        Initialize orchestrator.
        
        Args:
            shared_memory: Optional shared memory (creates new if not provided)
            scheduler: Optional scheduler (creates new if not provided)
            scheduling_strategy: Strategy for the scheduler
        """
        self.registry = AgentRegistry()
        self.message_bus = MessageBus()
        self.shared_memory = shared_memory or SharedMemory()
        self.scheduler = scheduler or Scheduler(scheduling_strategy)
        
        # Active agents for event-driven scheduling
        self._active_agents: set = set()
        self._lock = threading.Lock()
    
    def register_agent(
        self,
        name: str,
        agent: Agent,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Register an agent.
        
        Args:
            name: Name of the agent
            agent: Agent instance
            config: Optional configuration (priority, capabilities, etc.)
        """
        # Register with orchestrator components
        self.registry.register(name, agent, config)
        self.message_bus.register_agent(name)
        
        # Attach orchestrator to agent
        agent.orchestrator = self
        agent.shared_memory = self.shared_memory
        agent.mailbox_enabled = True
    
    def unregister_agent(self, name: str) -> None:
        """
        Unregister an agent.
        
        Args:
            name: Name of the agent
        """
        self.registry.unregister(name)
        self.message_bus.unregister_agent(name)
    
    def route_input(
        self,
        user_input: str,
        target_agent: Optional[str] = None
    ) -> List[str]:
        """
        Route user input to appropriate agent(s).
        
        Args:
            user_input: User input text
            target_agent: Specific agent to route to (or None for broadcast)
            
        Returns:
            List of agent names that received the input
        """
        if target_agent:
            # Route to specific agent
            agent = self.registry.get(target_agent)
            if agent:
                agent.receive_input(user_input)
                return [target_agent]
            return []
        else:
            # Broadcast to all agents
            all_agents = self.registry.list_agents()
            for agent_name in all_agents:
                agent = self.registry.get(agent_name)
                if agent:
                    agent.receive_input(user_input)
            return all_agents
    
    def send_message(
        self,
        sender: str,
        recipient: str,
        content: Dict[str, Any],
        message_type: str = "default"
    ) -> bool:
        """
        Send a message between agents.
        
        Args:
            sender: Name of the sending agent
            recipient: Name of the receiving agent
            content: Message content
            message_type: Type of message
            
        Returns:
            True if message was sent successfully
        """
        message = Message(sender, recipient, content, message_type)
        return self.message_bus.send(message)
    
    def broadcast_message(
        self,
        sender: str,
        content: Dict[str, Any]
    ) -> int:
        """
        Broadcast a message to all agents.
        
        Args:
            sender: Name of the sending agent
            content: Message content
            
        Returns:
            Number of agents that received the message
        """
        return self.message_bus.send_broadcast(sender, content)
    
    def get_messages(self, agent_name: str) -> List[Message]:
        """
        Get messages for an agent.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            List of messages
        """
        return self.message_bus.receive(agent_name)
    
    def schedule_step(self, active_agents: Optional[set] = None) -> Optional[str]:
        """
        Schedule next agent to execute.
        
        Args:
            active_agents: Set of active agent names (for event-driven scheduling)
            
        Returns:
            Name of the next agent to execute, or None
        """
        agent_names = self.registry.list_agents()
        agent_configs = {
            name: self.registry.get_config(name)
            for name in agent_names
        }
        
        return self.scheduler.get_next_agent(
            agent_names,
            agent_configs,
            active_agents or self._active_agents,
            self.registry  # Pass registry to enable sleep filtering
        )
    
    def mark_active(self, agent_name: str) -> None:
        """
        Mark an agent as active (for event-driven scheduling).
        
        Args:
            agent_name: Name of the agent
        """
        with self._lock:
            self._active_agents.add(agent_name)
    
    def mark_inactive(self, agent_name: str) -> None:
        """
        Mark an agent as inactive.
        
        Args:
            agent_name: Name of the agent
        """
        with self._lock:
            self._active_agents.discard(agent_name)
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get orchestrator status.
        
        Returns:
            Status dictionary
        """
        return {
            "registered_agents": self.registry.list_agents(),
            "shared_memory_size": len(self.shared_memory),
            "active_agents": list(self._active_agents),
            "scheduling_strategy": self.scheduler.strategy
        }
    
    # ============ Async Support (for Future Migration) ============
    
    async def schedule_step_async(
        self,
        active_agents: Optional[set] = None
    ) -> Optional[str]:
        """
        Schedule next agent to execute (async version).
        
        For now, this is just a wrapper around the synchronous
        schedule_step method. In the future, this could be
        enhanced with truly async scheduling logic.
        
        Args:
            active_agents: Set of active agent names (for event-driven scheduling)
            
        Returns:
            Name of the next agent to execute, or None
        """
        # For now, just delegate to synchronous version
        # In the future, this could use async primitives
        return self.schedule_step(active_agents or self._active_agents)
    
    async def run_step_async(self, agent_name: str) -> Optional[Any]:
        """
        Execute a single step for an agent asynchronously.
        
        Args:
            agent_name: Name of the agent to execute
            
        Returns:
            Updated context or None
        """
        agent = self.registry.get(agent_name)
        if not agent:
            return None
        
        # Execute async step
        return await agent.run_step_async()
    
    async def run_loop_async(
        self,
        max_iterations: int = 1000,
        delay: float = 0.01
    ) -> Dict[str, Any]:
        """
        Run orchestrator loop asynchronously.
        
        This is an async version of the main execution loop
        for future migration to fully async execution.
        
        Args:
            max_iterations: Maximum number of iterations
            delay: Delay between iterations in seconds
            
        Returns:
            Summary of execution
        """
        iteration = 0
        executed_steps = 0
        
        while iteration < max_iterations:
            # Schedule next agent
            agent_name = await self.schedule_step_async()
            
            if not agent_name:
                # No agents available, wait a bit
                await asyncio.sleep(delay)
                iteration += 1
                continue
            
            # Execute step
            context = await self.run_step_async(agent_name)
            
            if context:
                executed_steps += 1
            
            # Small delay between steps
            await asyncio.sleep(delay)
            iteration += 1
        
        return {
            "total_iterations": iteration,
            "executed_steps": executed_steps,
            "status": self.get_status()
        }
