"""
Reactor 模式 Orchestrator（P1-4: 统一触发器引擎）

从轮询模式升级到事件驱动（Reactor）模式。

核心特性:
1. 统一触发器类型 - ConditionTrigger, GeofenceTrigger, IntentTrigger, DependencyTrigger, CloudTrigger
2. Reactor 模式 - 事件驱动，而非轮询
3. 就绪队列 - PriorityQueue 优先级调度
4. 响应式流 - SharedMemory 更新时触发相关 Trigger
5. 向后兼容 - 可选启用，不破坏现有功能

设计原则:
- 不破坏现有 Orchestrator 功能
- 提供可选的 Reactor 模式
- 线程安全的异步执行
- 优先级调度

Example:
    >>> orchestrator = ReactorOrchestrator(
    ...     mode="reactor",  # 或 "polling" 保持向后兼容
    ...     shared_memory=shared_memory
    ... )
    >>> 
    >>> # 注册 Agent 和 Trigger
    >>> orchestrator.register_agent("agent1", agent1)
    >>> orchestrator.register_trigger(trigger1)
    >>> 
    >>> # 启动 Reactor 循环
    >>> await orchestrator.run_reactor_loop()
"""

import asyncio
import threading
import time
import logging
import fnmatch
from typing import Any, Dict, List, Optional, Callable, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
from abc import ABC, abstractmethod
import heapq

from agent_sdk.core.trigger import (
    BaseTrigger,
    TriggerContext,
    TriggerPolicy
)
from agent_sdk.core.driving_context_guard import DrivingContextGuard, TriggerPriority

logger = logging.getLogger("agent_sdk.reactor")


# ============ 触发器类型定义 ============


# ============ P1-5: 性能监控 ============

@dataclass
class TriggerEvaluationStats:
    """
    Trigger 评估统计（P1-5: 响应式流优化）。

    用于监控响应式流的优化效果。
    """
    total_evaluations: int = 0
    triggered_evaluations: int = 0
    skipped_evaluations: int = 0  # 被响应式流跳过的评估
    evaluation_time_ms: float = 0.0
    last_evaluation_time: float = 0.0

    def get_evaluation_efficiency(self) -> float:
        """获取评估效率（0-1）"""
        if self.total_evaluations == 0:
            return 0.0
        return 1.0 - (self.skipped_evaluations / self.total_evaluations)

    def get_average_evaluation_time(self) -> float:
        """获取平均评估时间（毫秒）"""
        if self.total_evaluations == 0:
            return 0.0
        return self.evaluation_time_ms / self.total_evaluations


class TriggerType(Enum):
    """
    统一触发器类型（P1-4）。
    
    5 种触发器类型:
    - CONDITION: 条件触发器（基于 SharedMemory 状态）
    - GEOFENCE: 地理围栏触发器
    - INTENT: 意图触发器（基于 NLP 识别）
    - DEPENDENCY: 依赖触发器（基于其他 Agent 的输出）
    - CLOUD: 云端触发器（云端推送）
    """
    CONDITION = "condition"
    GEOFENCE = "geofence"
    INTENT = "intent"
    DEPENDENCY = "dependency"
    CLOUD = "cloud"


@dataclass
class TriggeredAgent:
    """
    被触发的 Agent 信息（放入就绪队列）。
    
    Attributes:
        agent_name: Agent 名称
        trigger: 触发该 Agent 的触发器
        priority: 优先级（数字越小优先级越高）
        timestamp: 触发时间
        payload: 触发携带的数据
    """
    agent_name: str
    trigger: BaseTrigger
    priority: int
    timestamp: float
    payload: Dict[str, Any] = field(default_factory=dict)
    
    def __lt__(self, other: 'TriggeredAgent'):
        """用于 PriorityQueue 排序（优先级队列）"""
        # 优先级数字越小，优先级越高
        if self.priority != other.priority:
            return self.priority < other.priority
        # 优先级相同时，时间戳越小（越早触发）优先级越高
        return self.timestamp < other.timestamp


# ============ 统一触发器类型实现 ============

class UnifiedTrigger(BaseTrigger):
    """
    统一触发器基类（P1-4）。
    
    扩展 BaseTrigger，添加触发器类型和依赖键支持。
    """
    
    def __init__(
        self,
        trigger_type: TriggerType,
        feature_id: str,
        policy: TriggerPolicy,
        priority: TriggerPriority = TriggerPriority.NORMAL,
        watch_keys: Optional[List[str]] = None,
        **kwargs
    ):
        """
        初始化统一触发器。
        
        Args:
            trigger_type: 触发器类型
            feature_id: 功能 ID
            policy: 触发策略
            priority: 优先级
            watch_keys: 监听的 SharedMemory 键（响应式流）
            **kwargs: 传递给 BaseTrigger 的其他参数
        """
        self.trigger_type = trigger_type
        self.priority = priority
        self.watch_keys = watch_keys or []
        
        super().__init__(
            policy=policy,
            feature_id=feature_id,
            **kwargs
        )

    def evaluate_condition(self, memory: Dict[str, Any]) -> bool:
        """
        评估条件是否满足。

        子类应该覆盖此方法。

        Args:
            memory: SharedMemory

        Returns:
            True if condition is satisfied
        """
        # 默认实现：总是触发
        return True


class ConditionTrigger(UnifiedTrigger):
    """
    条件触发器（基于 SharedMemory 状态）。
    
    当 SharedMemory 中的特定条件满足时触发。
    
    Example:
        >>> trigger = ConditionTrigger(
        ...     feature_id="low_battery_alert",
        ...     policy=TriggerPolicy.COOLDOWN,
        ...     cooldown_seconds=3600,  # 1小时冷却
        ...     condition=lambda memory: memory.get("battery.level", 100) < 20,
        ...     priority=TriggerPriority.HIGH
        ... )
        >>> trigger.evaluate(context)
    """
    
    def __init__(
        self,
        feature_id: str,
        condition: Callable[[Dict[str, Any]], bool],
        policy: TriggerPolicy = TriggerPolicy.COOLDOWN,
        priority: TriggerPriority = TriggerPriority.NORMAL,
        cooldown_seconds: float = 0.0,
        watch_keys: Optional[List[str]] = None
    ):
        """
        初始化条件触发器。
        
        Args:
            feature_id: 功能 ID
            condition: 条件函数（接受 memory，返回 bool）
            policy: 触发策略
            priority: 优先级
            cooldown_seconds: 冷却时间
            watch_keys: 监听的键
        """
        self.condition = condition
        
        # 自动推断 watch_keys（如果没有提供）
        if not watch_keys:
            # 简单启发式：提取 condition 中访问的键
            # 注意：这只是一个简单的实现，实际可能需要更复杂的分析
            import re
            import inspect
            source = inspect.getsource(condition)
            keys = re.findall(r'memory\.get\(["\']([^"\']+)["\']', source)
            watch_keys = keys if keys else ["*"]  # 如果无法推断，监听所有
        
        super().__init__(
            trigger_type=TriggerType.CONDITION,
            feature_id=feature_id,
            policy=policy,
            priority=priority,
            cooldown_seconds=cooldown_seconds,
            watch_keys=watch_keys
        )
    
    def evaluate_condition(self, memory: Dict[str, Any]) -> bool:
        """
        评估条件是否满足。
        
        Args:
            memory: SharedMemory
            
        Returns:
            True if condition is satisfied
        """
        try:
            return self.condition(memory)
        except Exception as e:
            logger.error(f"Error evaluating condition for {self.feature_id}: {e}", exc_info=True)
            return False


class GeofenceTrigger(UnifiedTrigger):
    """
    地理围栏触发器。
    
    当车辆进入/离开地理围栏时触发。
    
    Example:
        >>> trigger = GeofenceTrigger(
        ...     feature_id="mall_recommendation",
        ...     policy=TriggerPolicy.ONCE_PER_ENTITY,
        ...     geofences=[
        ...         {"id": "wanda_plaza", "lat": 31.2304, "lon": 121.4737, "radius": 100}
        ...     ],
        ...     priority=TriggerPriority.LOW
        ... )
    """
    
    def __init__(
        self,
        feature_id: str,
        geofences: List[Dict[str, Any]],
        policy: TriggerPolicy = TriggerPolicy.ONCE_PER_ENTITY,
        priority: TriggerPriority = TriggerPriority.NORMAL,
        entity_extractor: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None
    ):
        """
        初始化地理围栏触发器。
        
        Args:
            feature_id: 功能 ID
            geofences: 地理围栏列表 [{"id": str, "lat": float, "lon": float, "radius": float}]
            policy: 触发策略
            priority: 优先级
            entity_extractor: 实体提取器（提取 geofence_id）
        """
        self.geofences = {gf["id"]: gf for gf in geofences}
        
        # 默认实体提取器
        if not entity_extractor:
            entity_extractor = lambda memory: memory.get("current_geofence_id")
        
        # 监听位置更新
        watch_keys = ["sys.location.latitude", "sys.location.longitude"]
        
        super().__init__(
            trigger_type=TriggerType.GEOFENCE,
            feature_id=feature_id,
            policy=policy,
            priority=priority,
            entity_extractor=entity_extractor,
            watch_keys=watch_keys
        )
    
    def evaluate_condition(self, memory: Dict[str, Any]) -> bool:
        """
        评估是否在地理围栏内。
        
        Args:
            memory: SharedMemory
            
        Returns:
            True if inside any geofence
        """
        try:
            lat = memory.get("sys.location.latitude")
            lon = memory.get("sys.location.longitude")
            
            if lat is None or lon is None:
                return False
            
            # 计算到每个围栏的距离
            for gf_id, gf in self.geofences.items():
                gf_lat = gf["lat"]
                gf_lon = gf["lon"]
                radius = gf["radius"]
                
                # Haversine 公式计算距离
                distance = self._haversine(lat, lon, gf_lat, gf_lon)
                
                if distance <= radius:
                    # 在围栏内，设置实体 ID
                    memory["current_geofence_id"] = gf_id
                    return True
            
            # 不在任何围栏内
            memory["current_geofence_id"] = None
            return False
            
        except Exception as e:
            logger.error(f"Error evaluating geofence for {self.feature_id}: {e}", exc_info=True)
            return False
    
    @staticmethod
    def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Haversine 公式计算两点之间的距离（单位：米）。
        
        Args:
            lat1, lon1: 第一个点的坐标
            lat2, lon2: 第二个点的坐标
            
        Returns:
            距离（米）
        """
        import math
        
        R = 6371000  # 地球半径（米）
        
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        
        a = (math.sin(delta_phi / 2) ** 2 +
               math.cos(phi1) * math.cos(phi2) *
               math.sin(delta_lambda / 2) ** 2)
        
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return R * c


class IntentTrigger(UnifiedTrigger):
    """
    意图触发器（基于 NLP 识别）。
    
    当用户输入匹配特定意图时触发。
    
    Example:
        >>> trigger = IntentTrigger(
        ...     feature_id="navigation_request",
        ...     policy=TriggerPolicy.ALWAYS,
        ...     intents=["navigate_to", "go_to", "take_me_to"],
        ...     priority=TriggerPriority.HIGH
        ... )
    """
    
    def __init__(
        self,
        feature_id: str,
        intents: List[str],
        policy: TriggerPolicy = TriggerPolicy.ALWAYS,
        priority: TriggerPriority = TriggerPriority.NORMAL
    ):
        """
        初始化意图触发器。
        
        Args:
            feature_id: 功能 ID
            intents: 意图列表
            policy: 触发策略
            priority: 优先级
        """
        self.intents = set(intents)
        
        # 监听用户输入
        watch_keys = ["user.input", "user.intent"]
        
        super().__init__(
            trigger_type=TriggerType.INTENT,
            feature_id=feature_id,
            policy=policy,
            priority=priority,
            watch_keys=watch_keys
        )
    
    def evaluate_condition(self, memory: Dict[str, Any]) -> bool:
        """
        评估意图是否匹配。
        
        Args:
            memory: SharedMemory
            
        Returns:
            True if intent matches
        """
        try:
            intent = memory.get("user.intent")
            
            if not intent:
                return False
            
            return intent in self.intents
            
        except Exception as e:
            logger.error(f"Error evaluating intent for {self.feature_id}: {e}", exc_info=True)
            return False


class DependencyTrigger(UnifiedTrigger):
    """
    依赖触发器（基于其他 Agent 的输出）。
    
    当依赖的 Agent 完成特定任务时触发。
    
    Example:
        >>> trigger = DependencyTrigger(
        ...     feature_id="route_analysis",
        ...     policy=TriggerPolicy.ALWAYS,
        ...     depends_on="navigation_agent",
        ...     expected_output="route_planned",
        ...     priority=TriggerPriority.NORMAL
        ... )
    """
    
    def __init__(
        self,
        feature_id: str,
        depends_on: str,
        expected_output: Any,
        policy: TriggerPolicy = TriggerPolicy.ALWAYS,
        priority: TriggerPriority = TriggerPriority.NORMAL
    ):
        """
        初始化依赖触发器。
        
        Args:
            feature_id: 功能 ID
            depends_on: 依赖的 Agent 名称
            expected_output: 期望的输出
            policy: 触发策略
            priority: 优先级
        """
        self.depends_on = depends_on
        self.expected_output = expected_output
        
        # 监听依赖 Agent 的输出
        watch_keys = [f"agent.{depends_on}.output"]
        
        super().__init__(
            trigger_type=TriggerType.DEPENDENCY,
            feature_id=feature_id,
            policy=policy,
            priority=priority,
            watch_keys=watch_keys
        )
    
    def evaluate_condition(self, memory: Dict[str, Any]) -> bool:
        """
        评估依赖是否满足。
        
        Args:
            memory: SharedMemory
            
        Returns:
            True if dependency is satisfied
        """
        try:
            output = memory.get(f"agent.{self.depends_on}.output")
            
            if output is None:
                return False
            
            return output == self.expected_output
            
        except Exception as e:
            logger.error(f"Error evaluating dependency for {self.feature_id}: {e}", exc_info=True)
            return False


class CloudTrigger(UnifiedTrigger):
    """
    云端触发器（云端推送）。
    
    当云端推送事件时触发。
    
    Example:
        >>> trigger = CloudTrigger(
        ...     feature_id="emergency_alert",
        ...     policy=TriggerPolicy.ALWAYS,
        ...     event_types=["emergency", "recall"],
        ...     priority=TriggerPriority.CRITICAL
        ... )
    """
    
    def __init__(
        self,
        feature_id: str,
        event_types: List[str],
        policy: TriggerPolicy = TriggerPolicy.ALWAYS,
        priority: TriggerPriority = TriggerPriority.NORMAL
    ):
        """
        初始化云端触发器。
        
        Args:
            feature_id: 功能 ID
            event_types: 云端事件类型列表
            policy: 触发策略
            priority: 优先级
        """
        self.event_types = set(event_types)
        
        # 监听云端事件
        watch_keys = ["cloud.event"]
        
        super().__init__(
            trigger_type=TriggerType.CLOUD,
            feature_id=feature_id,
            policy=policy,
            priority=priority,
            watch_keys=watch_keys
        )
    
    def evaluate_condition(self, memory: Dict[str, Any]) -> bool:
        """
        评估云端事件是否匹配。
        
        Args:
            memory: SharedMemory
            
        Returns:
            True if cloud event matches
        """
        try:
            event = memory.get("cloud.event")
            
            if not event:
                return False
            
            event_type = event.get("type")
            
            return event_type in self.event_types
            
        except Exception as e:
            logger.error(f"Error evaluating cloud event for {self.feature_id}: {e}", exc_info=True)
            return False


# ============ Reactor Orchestrator ============

class ReactorOrchestrator:
    """
    Reactor 模式 Orchestrator（P1-4: 统一触发器引擎）。
    
    从轮询模式升级到事件驱动（Reactor）模式。
    
    核心特性:
    1. 统一触发器类型 - ConditionTrigger, GeofenceTrigger, IntentTrigger, DependencyTrigger, CloudTrigger
    2. Reactor 模式 - 事件驱动，而非轮询
    3. 就绪队列 - PriorityQueue 优先级调度
    4. 响应式流 - SharedMemory 更新时触发相关 Trigger
    5. 向后兼容 - 可选启用，不破坏现有功能
    
    Example:
        >>> orchestrator = ReactorOrchestrator(
        ...     mode="reactor",  # 或 "polling" 保持向后兼容
        ...     shared_memory=shared_memory
        ... )
        >>> 
        >>> # 注册 Agent 和 Trigger
        >>> orchestrator.register_agent("agent1", agent1)
        >>> orchestrator.register_trigger(trigger1)
        >>> 
        >>> # 启动 Reactor 循环
        >>> await orchestrator.run_reactor_loop()
    """
    
    def __init__(
        self,
        mode: str = "reactor",  # "reactor" 或 "polling"
        shared_memory=None,
        polling_interval: float = 0.01
    ):
        """
        初始化 Reactor Orchestrator。
        
        Args:
            mode: 运行模式（"reactor" 或 "polling"）
            shared_memory: SharedMemory 实例
            polling_interval: 轮询间隔（秒，仅用于 polling 模式）
        """
        self.mode = mode
        self.shared_memory = shared_memory or {}
        self.polling_interval = polling_interval

        # Agent 注册表
        self._agents: Dict[str, Any] = {}
        self._agent_configs: Dict[str, Dict[str, Any]] = {}
        
        # Trigger 注册表
        self._triggers: Dict[str, BaseTrigger] = {}
        self._agent_triggers: Dict[str, List[str]] = defaultdict(list)
        
        # 响应式流：键到 Trigger 的映射
        self._key_to_triggers: Dict[str, Set[str]] = defaultdict(set)
        self._wildcard_to_triggers: Dict[str, Set[str]] = defaultdict(set)
        
        # 就绪队列（PriorityQueue）
        self._ready_queue: asyncio.PriorityQueue = None
        
        # 驾驶情境守卫
        self._driving_guard = DrivingContextGuard()
        
        # 线程安全
        self._lock = threading.RLock()
        
        # 事件循环
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running = False
        
        # P0-1-FINAL: 添加关闭标志
        self._is_shutdown = False

        # P1-5: 性能监控
        self._evaluation_stats = TriggerEvaluationStats()

        # P1-5: 通配符模式列表
        self._wildcard_patterns: List[str] = []
        
        logger.info(f"ReactorOrchestrator initialized in {mode} mode")
    
    def register_agent(
        self,
        name: str,
        agent: Any,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        注册 Agent。
        
        Args:
            name: Agent 名称
            agent: Agent 实例
            config: 可选配置
        """
        with self._lock:
            self._agents[name] = agent
            self._agent_configs[name] = config or {}
            if hasattr(agent, "set_display_name"):
                agent.set_display_name(name)
            else:
                agent.name = name
            
            logger.debug(f"Registered agent: {name}")
    
    def unregister_agent(self, name: str) -> None:
        """
        注销 Agent。
        
        Args:
            name: Agent 名称
        """
        with self._lock:
            self._agents.pop(name, None)
            self._agent_configs.pop(name, None)
            self._agent_triggers.pop(name, None)
            
            logger.debug(f"Unregistered agent: {name}")
    
    def register_trigger(
        self,
        trigger: BaseTrigger,
        agent_name: str
    ) -> None:
        """
        注册触发器。
        
        Args:
            trigger: 触发器实例
            agent_name: 关联的 Agent 名称
        """
        with self._lock:
            trigger_id = trigger.feature_id
            self._triggers[trigger_id] = trigger
            self._agent_triggers[agent_name].append(trigger_id)
            
            # 响应式流：注册监听的键
            if isinstance(trigger, UnifiedTrigger):
                for key in trigger.watch_keys:
                    if self._is_wildcard_key(key):
                        self._wildcard_to_triggers[key].add(trigger_id)
                        if key not in self._wildcard_patterns:
                            self._wildcard_patterns.append(key)
                    else:
                        self._key_to_triggers[key].add(trigger_id)
            
            logger.debug(
                f"Registered trigger: {trigger_id} -> {agent_name} "
                f"(type={trigger.trigger_type.value if hasattr(trigger, 'trigger_type') else 'unknown'})"
            )
    
    def unregister_trigger(self, trigger_id: str) -> None:
        """
        注销触发器。
        
        Args:
            trigger_id: 触发器 ID
        """
        with self._lock:
            trigger = self._triggers.pop(trigger_id, None)
            
            if trigger:
                # 从 agent_triggers 中移除
                for agent_name, trigger_ids in self._agent_triggers.items():
                    if trigger_id in trigger_ids:
                        trigger_ids.remove(trigger_id)
                
                # 从 key_to_triggers 中移除
                if isinstance(trigger, UnifiedTrigger):
                    for key in trigger.watch_keys:
                        if self._is_wildcard_key(key):
                            if key in self._wildcard_to_triggers:
                                self._wildcard_to_triggers[key].discard(trigger_id)
                                if not self._wildcard_to_triggers[key]:
                                    self._wildcard_to_triggers.pop(key, None)
                                    if key in self._wildcard_patterns:
                                        self._wildcard_patterns.remove(key)
                        else:
                            if key in self._key_to_triggers:
                                self._key_to_triggers[key].discard(trigger_id)
            
            logger.debug(f"Unregistered trigger: {trigger_id}")

    def update_shared_memory_batch(
            self,
            updates: Dict[str, Any],
            notify: bool = True
    ) -> None:
        """
        批量更新 SharedMemory（P1-5 优化）。

        一次性更新多个键，只触发相关的 Trigger，避免重复评估。

        Example:
            >>> orchestrator.update_shared_memory_batch({
            ...     "sys.location.latitude": 31.2304,
            ...     "sys.location.longitude": 121.4737,
            ...     "battery.level": 85
            ... })

        Args:
            updates: 键值对字典
            notify: 是否通知相关 Trigger
        """
        with self._lock:
            # 批量更新 SharedMemory
            self.shared_memory.update(updates)

            # 响应式流：通知相关 Trigger
            if notify and self.mode == "reactor":
                self._notify_triggers_for_keys(list(updates.keys()))
    
    def update_shared_memory(
        self,
        key: str,
        value: Any,
        notify: bool = True
    ) -> None:
        """
        更新 SharedMemory（响应式流）。
        
        当 SharedMemory 数据更新时，触发相关的 Trigger（P1-5: 响应式流优化）。
        
        Args:
            key: 更新的键
            value: 新值
            notify: 是否通知相关 Trigger
        """
        with self._lock:
            # 更新 SharedMemory
            self.shared_memory[key] = value
            
            # 响应式流：通知相关 Trigger
            if notify and self.mode == "reactor":
                self._notify_triggers_for_key(key)

    def _notify_triggers_for_keys(self, keys: List[str]) -> None:
        """
        通知监听多个键的 Trigger（P1-5 优化：批量通知）。

        Args:
            keys: 更新的键列表
        """
        if not keys:
            return

        with self._lock:
            triggers_to_eval = self._collect_triggers_for_keys(keys)
            total_triggers = len(self._triggers)

        evaluated_triggers = len(triggers_to_eval)
        self._evaluation_stats.skipped_evaluations += max(0, total_triggers - evaluated_triggers)
        self._evaluation_stats.total_evaluations += total_triggers

        self._evaluate_and_enqueue_triggers(triggers_to_eval)

    def _evaluate_trigger(self, trigger_id: str) -> None:
        """评估单个 trigger"""
        self._evaluate_and_enqueue_triggers({trigger_id})

    def get_evaluation_stats(self) -> TriggerEvaluationStats:
        """
        获取评估统计（P1-5: 性能监控）。

        Returns:
            评估统计对象
        """
        return self._evaluation_stats

    def get_optimization_report(self) -> Dict[str, Any]:
        """
        获取优化报告（P1-5）。

        Returns:
            优化报告字典
        """
        stats = self._evaluation_stats

        return {
            "total_triggers": len(self._triggers),
            "total_evaluations": stats.total_evaluations,
            "triggered_evaluations": stats.triggered_evaluations,
            "skipped_evaluations": stats.skipped_evaluations,
            "evaluation_efficiency": stats.get_evaluation_efficiency(),
            "average_evaluation_time_ms": stats.get_average_evaluation_time()
        }
    
    def _notify_triggers_for_key(self, key: str) -> None:
        """
        通知监听特定键的 Trigger（响应式流）。
        
        Args:
            key: 更新的键
        """
        self._notify_triggers_for_keys([key])

    @staticmethod
    def _is_wildcard_key(key: str) -> bool:
        """Return True when watch key contains wildcard tokens."""
        return "*" in key or "?" in key or "[" in key

    def _collect_triggers_for_keys(self, keys: List[str]) -> Set[str]:
        """Collect trigger ids affected by updated keys (exact + wildcard)."""
        triggers_to_eval: Set[str] = set()
        for key in keys:
            triggers_to_eval.update(self._key_to_triggers.get(key, set()))
            for pattern, trigger_ids in self._wildcard_to_triggers.items():
                if fnmatch.fnmatch(key, pattern):
                    triggers_to_eval.update(trigger_ids)
        return triggers_to_eval

    def _evaluate_and_enqueue_triggers(self, trigger_ids: Set[str]) -> None:
        """Evaluate trigger ids and enqueue matched agents."""
        if not trigger_ids:
            return

        eval_start = time.perf_counter()
        for trigger_id in trigger_ids:
            trigger = self._triggers.get(trigger_id)
            if not trigger:
                continue

            if isinstance(trigger, UnifiedTrigger):
                condition_met = trigger.evaluate_condition(self.shared_memory)
            else:
                condition_met = True

            if not condition_met:
                continue

            context = TriggerContext(
                current_time=time.time(),
                feature_id=trigger.feature_id,
                shared_memory=self.shared_memory
            )
            if not trigger.evaluate(context):
                continue

            if not self._driving_guard.is_safe_to_interrupt(
                self.shared_memory,
                trigger.priority.value if hasattr(trigger, 'priority') else 50
            ):
                continue

            agent_name = self._find_agent_for_trigger(trigger_id)
            if not agent_name:
                continue

            self._evaluation_stats.triggered_evaluations += 1
            self._enqueue_triggered_agent(agent_name, trigger, trigger_id)

        self._evaluation_stats.evaluation_time_ms += (time.perf_counter() - eval_start) * 1000.0
        self._evaluation_stats.last_evaluation_time = time.time()

    def _enqueue_triggered_agent(
        self,
        agent_name: str,
        trigger: BaseTrigger,
        trigger_id: str
    ) -> None:
        """Enqueue one triggered agent into ready queue if loop is available."""
        if not (self._loop and self._ready_queue):
            return

        triggered_agent = TriggeredAgent(
            agent_name=agent_name,
            trigger=trigger,
            priority=trigger.priority.value if hasattr(trigger, 'priority') else 50,
            timestamp=time.time(),
            payload={"trigger_id": trigger_id}
        )

        asyncio.run_coroutine_threadsafe(
            self._ready_queue.put(triggered_agent),
            self._loop
        )
    
    def _find_agent_for_trigger(self, trigger_id: str) -> Optional[str]:
        """
        查找 Trigger 关联的 Agent。
        
        Args:
            trigger_id: 触发器 ID
            
        Returns:
            Agent 名称或 None
        """
        for agent_name, trigger_ids in self._agent_triggers.items():
            if trigger_id in trigger_ids:
                return agent_name
        return None
    
    async def run_reactor_loop(self, max_iterations: int = 1000) -> Dict[str, Any]:
        """
        运行 Reactor 循环（事件驱动模式）。
        
        从就绪队列中获取 TriggeredAgent 并执行。
        
        Args:
            max_iterations: 最大迭代次数
            
        Returns:
            执行摘要
        """
        if self.mode != "reactor":
            raise RuntimeError(f"Reactor loop only works in 'reactor' mode, current mode: {self.mode}")
        
        self._loop = asyncio.get_event_loop()
        self._ready_queue = asyncio.PriorityQueue()
        self._running = True
        
        iteration = 0
        executed_steps = 0
        
        logger.info("Starting reactor loop")
        
        while iteration < max_iterations and self._running:
            try:
                # 阻塞等待，直到有 Agent 被触发
                triggered_agent = await self._ready_queue.get()
                
                # 执行 Agent
                await self._execute_triggered_agent(triggered_agent)
                
                executed_steps += 1
                iteration += 1
                
            except asyncio.CancelledError:
                logger.info("Reactor loop cancelled")
                break
            except Exception as e:
                logger.error(f"Error in reactor loop: {e}", exc_info=True)
                iteration += 1
        
        self._running = False
        logger.info(f"Reactor loop stopped: {executed_steps} steps executed")
        
        return {
            "total_iterations": iteration,
            "executed_steps": executed_steps,
            "mode": "reactor"
        }
    
    async def _execute_triggered_agent(self, triggered_agent: TriggeredAgent) -> None:
        """
        执行被触发的 Agent（架构级完善：优雅降级）。
        
        [P0-2-FINAL-MERGED2 修复] 使用 asyncio.to_thread 包装同步代码，
        确保不阻塞事件循环，同时保持向后兼容。
        """
        agent_name = triggered_agent.agent_name
        agent = self._agents.get(agent_name)
        
        if not agent:
            logger.warning(f"Agent not found: {agent_name}")
            return
        
        try:
            if hasattr(agent, 'run_step_async'):
                # 原生异步，完美
                context = await agent.run_step_async()
                
            elif hasattr(agent, 'run_step'):
                # 【一次性到位修复】：优雅降级，使用 to_thread 防止阻塞 Reactor
                logger.warning(
                    f"Agent '{agent_name}' lacks 'run_step_async'. "
                    f"Falling back to thread pool. Please upgrade this agent."
                )
                context = await asyncio.to_thread(agent.run_step)
                
            else:
                logger.error(f"Agent {agent_name} has no valid run methods.")
                return
            
            logger.debug(
                f"Executed agent {agent_name} "
                f"(triggered by {triggered_agent.trigger.feature_id})"
            )
            
        except Exception as e:
            logger.error(f"Error executing agent {agent_name}: {e}", exc_info=True)
    
    def run_polling_loop(self, max_iterations: int = 1000) -> Dict[str, Any]:
        """
        运行轮询循环（向后兼容模式）。
        
        定期评估所有 Trigger，如果满足条件则执行 Agent。
        
        Args:
            max_iterations: 最大迭代次数
            
        Returns:
            执行摘要
        """
        self._running = True
        iteration = 0
        executed_steps = 0
        
        logger.info(f"Starting polling loop (interval={self.polling_interval}s)")
        
        import asyncio
        
        while iteration < max_iterations and self._running:
            try:
                # 评估所有 Trigger
                for trigger_id, trigger in self._triggers.items():
                    # 评估条件
                    if isinstance(trigger, UnifiedTrigger):
                        condition_met = trigger.evaluate_condition(self.shared_memory)
                    else:
                        condition_met = True
                    
                    if not condition_met:
                        continue
                    
                    # 创建 TriggerContext
                    context = TriggerContext(
                        current_time=time.time(),
                        feature_id=trigger.feature_id,
                        shared_memory=self.shared_memory
                    )
                    
                    # 评估 Trigger
                    should_trigger = trigger.evaluate(context)
                    
                    if not should_trigger:
                        continue
                    
                    # 检查驾驶情境守卫（P0-4）
                    if not self._driving_guard.is_safe_to_interrupt(
                        self.shared_memory,
                        trigger.priority.value if hasattr(trigger, 'priority') else 50
                    ):
                        continue
                    
                    # 找到关联的 Agent
                    agent_name = self._find_agent_for_trigger(trigger_id)
                    if not agent_name:
                        continue
                    
                    # 执行 Agent
                    agent = self._agents.get(agent_name)
                    if agent:
                        if hasattr(agent, 'run_step'):
                            agent.run_step()
                            executed_steps += 1
                
                iteration += 1
                
                # 等待下一次轮询
                time.sleep(self.polling_interval)
                
            except KeyboardInterrupt:
                logger.info("Polling loop interrupted")
                break
            except Exception as e:
                logger.error(f"Error in polling loop: {e}", exc_info=True)
                iteration += 1
        
        self._running = False
        logger.info(f"Polling loop stopped: {executed_steps} steps executed")
        
        return {
            "total_iterations": iteration,
            "executed_steps": executed_steps,
            "mode": "polling"
        }
    
    def stop(self) -> None:
        """停止 Orchestrator 循环。"""
        self._running = False
        logger.info("Orchestrator stop requested")
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取 Orchestrator 状态。
        
        Returns:
            状态字典
        """
        with self._lock:
            return {
                "mode": self.mode,
                "registered_agents": list(self._agents.keys()),
                "registered_triggers": list(self._triggers.keys()),
                "ready_queue_size": self._ready_queue.qsize() if self._ready_queue else 0,
                "shared_memory_size": len(self.shared_memory),
                "running": self._running
            }
    
    # ============ P0-1-FINAL: shutdown 方法 ============
    
    def shutdown(self, timeout: float = 5.0) -> None:
        """
        关闭 Orchestrator 释放资源（P0-1-FINAL: 带超时的级联关闭）。
        
        Args:
            timeout: 每个 Agent 关闭的超时时间（秒）
        """
        if self._is_shutdown:
            logger.warning("Orchestrator already shutdown")
            return
        
        logger.info("Shutting down ReactorOrchestrator")
        
        # 停止运行
        self._running = False
        self._is_shutdown = True
        
        # 关闭所有 Agent（带超时）
        for agent_name, agent in list(self._agents.items()):
            try:
                start_time = time.time()

                # 先通过公开 API 关闭 Executor（避免访问私有 _threads）。
                executor = getattr(agent, "executor", None)
                if executor and hasattr(executor, "shutdown") and not getattr(executor, "is_shutdown", False):
                    elapsed = time.time() - start_time
                    remaining = max(0.0, timeout - elapsed)
                    if remaining > 0:
                        executor.shutdown(wait=True, cancel_futures=True, timeout=remaining)
                    else:
                        executor.shutdown(wait=False, cancel_futures=True)

                # 再执行 Agent 级别清理（注销资源、清空上下文等）。
                if hasattr(agent, 'shutdown'):
                    agent.shutdown()
            
            except Exception as e:
                logger.error(f"Error shutting down agent {agent_name}: {e}", exc_info=True)
        
        # 清空注册表
        self._agents.clear()
        self._agent_configs.clear()
        self._triggers.clear()
        self._agent_triggers.clear()
        self._key_to_triggers.clear()
        self._wildcard_to_triggers.clear()
        self._wildcard_patterns.clear()
        
        logger.info("ReactorOrchestrator shutdown complete")
    
    @property
    def is_shutdown(self) -> bool:
        """
        检查 Orchestrator 是否已关闭（P0-1-FINAL）。
        
        Returns:
            True if shutdown
        """
        return self._is_shutdown
