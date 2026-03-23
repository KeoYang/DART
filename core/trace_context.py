"""
RPC 会话追踪（Correlation ID）机制

实现 Agent 之间的请求-响应匹配和调用链追踪。

核心组件:
1. CorrelationIDGenerator - 生成唯一的关联 ID
2. TraceContext - 跟踪调用链和上下文
3. TraceSpan - 记录单个调用的时间跨度
4. TraceManager - 管理所有追踪上下文
"""

import uuid
import time
import threading
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

import logging

logger = logging.getLogger("agent_sdk.trace")


@dataclass
class TraceSpan:
    """
    追踪单个调用的时间跨度。
    
    记录调用的开始时间、结束时间、持续时间等信息。
    """
    span_id: str
    parent_span_id: Optional[str]
    operation: str  # 操作名称（如 "execute_action", "send_message"）
    start_time: float
    end_time: Optional[float] = None
    duration: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def finish(self) -> None:
        """结束追踪并计算持续时间"""
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "operation": self.operation,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "metadata": self.metadata
        }


@dataclass
class TraceContext:
    """
    追踪上下文，记录完整的调用链。
    
    包含 Correlation ID 和所有 TraceSpan。
    """
    correlation_id: str
    root_span_id: str
    spans: List[TraceSpan] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def start_span(self, operation: str, parent_span_id: Optional[str] = None,
                   metadata: Optional[Dict[str, Any]] = None) -> TraceSpan:
        """
        开始一个新的追踪跨度。
        
        Args:
            operation: 操作名称
            parent_span_id: 父跨度 ID（可选）
            metadata: 元数据（可选）
            
        Returns:
            新创建的 TraceSpan
        """
        span_id = str(uuid.uuid4())
        span = TraceSpan(
            span_id=span_id,
            parent_span_id=parent_span_id or self.root_span_id,
            operation=operation,
            start_time=time.time(),
            metadata=metadata or {}
        )
        self.spans.append(span)
        return span

    def finish_span(self, span: TraceSpan) -> None:
        """
        结束一个追踪跨度。
        
        Args:
            span: 要结束的 TraceSpan
        """
        span.finish()
        logger.debug(
            f"Span finished: {span.operation} "
            f"(duration={span.duration:.3f}s, correlation_id={self.correlation_id})"
        )

    def get_call_chain(self) -> List[Dict[str, Any]]:
        """
        获取调用链（按时间顺序）。
        
        Returns:
            调用链列表
        """
        return [span.to_dict() for span in self.spans]

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "correlation_id": self.correlation_id,
            "root_span_id": self.root_span_id,
            "created_at": self.created_at,
            "duration": time.time() - self.created_at,
            "span_count": len(self.spans),
            "spans": self.get_call_chain(),
            "metadata": self.metadata
        }


class CorrelationIDGenerator:
    """
    关联 ID 生成器。
    
    确保生成的 ID 在分布式环境中唯一。
    """

    def __init__(self):
        """初始化生成器"""
        self._counter = 0
        self._lock = threading.Lock()
        self._instance_id = str(uuid.uuid4())[:8]

    def generate(self) -> str:
        """
        生成一个新的 Correlation ID。
        
        格式: {instance_id}-{timestamp}-{counter}
        
        Returns:
            唯一的关联 ID
        """
        with self._lock:
            self._counter += 1
            timestamp = int(time.time() * 1000)
            return f"{self._instance_id}-{timestamp}-{self._counter}"

    @staticmethod
    def generate_uuid() -> str:
        """
        生成基于 UUID 的 Correlation ID。
        
        Returns:
            UUID 字符串
        """
        return str(uuid.uuid4())


class TraceManager:
    """
    追踪管理器，管理所有追踪上下文。
    
    提供线程本地存储，支持并发追踪。
    """

    def __init__(self, max_contexts: int = 1000):
        """
        初始化追踪管理器。
        
        Args:
            max_contexts: 最大保存的上下文数量
        """
        self._contexts: Dict[str, TraceContext] = {}
        self._lock = threading.Lock()
        self._max_contexts = max_contexts
        self._local_contexts = threading.local()  # 线程本地存储
        self._id_generator = CorrelationIDGenerator()

        # 统计信息
        self._stats = {
            "total_contexts": 0,
            "active_contexts": 0,
            "total_spans": 0
        }

    def start_trace(
            self,
            correlation_id: Optional[str] = None,
            operation: str = "unknown",
            metadata: Optional[Dict[str, Any]] = None
    ) -> TraceContext:
        """
        开始一个新的追踪。
        
        Args:
            correlation_id: 可选的 Correlation ID（不提供则自动生成）
            operation: 操作名称
            metadata: 元数据
            
        Returns:
            新创建的 TraceContext
        """
        # 生成或使用提供的 Correlation ID
        if not correlation_id:
            correlation_id = self._id_generator.generate()

        # 创建追踪上下文
        context = TraceContext(
            correlation_id=correlation_id,
            root_span_id=str(uuid.uuid4()),
            metadata=metadata or {}
        )

        # 开始根跨度
        context.start_span(operation)

        # 保存上下文
        with self._lock:
            # 清理旧上下文（LRU）
            if len(self._contexts) >= self._max_contexts:
                oldest_id = next(iter(self._contexts))
                del self._contexts[oldest_id]

            self._contexts[correlation_id] = context
            self._stats["total_contexts"] += 1
            self._stats["active_contexts"] = len(self._contexts)

        # 保存到线程本地存储
        self._local_contexts.current = context

        logger.info(f"Trace started: {correlation_id} (operation={operation})")
        return context

    def end_trace(self, correlation_id: str) -> Optional[TraceContext]:
        """
        结束一个追踪。
        
        Args:
            correlation_id: Correlation ID
            
        Returns:
            结束的 TraceContext，如果不存在则返回 None
        """
        with self._lock:
            context = self._contexts.pop(correlation_id, None)
            if context:
                self._stats["active_contexts"] = len(self._contexts)
                self._stats["total_spans"] += len(context.spans)

        # 清除线程本地存储
        if hasattr(self._local_contexts, 'current'):
            delattr(self._local_contexts, 'current')

        if context:
            logger.info(
                f"Trace ended: {correlation_id} "
                f"(duration={time.time() - context.created_at:.3f}s, "
                f"spans={len(context.spans)})"
            )

        return context

    def get_context(self, correlation_id: str) -> Optional[TraceContext]:
        """
        获取追踪上下文。
        
        Args:
            correlation_id: Correlation ID
            
        Returns:
            TraceContext 或 None
        """
        with self._lock:
            return self._contexts.get(correlation_id)

    def get_current_context(self) -> Optional[TraceContext]:
        """
        获取当前线程的追踪上下文。
        
        Returns:
            当前 TraceContext 或 None
        """
        return getattr(self._local_contexts, 'current', None)

    def add_span(
            self,
            correlation_id: str,
            operation: str,
            parent_span_id: Optional[str] = None,
            metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[TraceSpan]:
        """
        添加一个追踪跨度。
        
        Args:
            correlation_id: Correlation ID
            operation: 操作名称
            parent_span_id: 父跨度 ID
            metadata: 元数据
            
        Returns:
            新创建的 TraceSpan，如果上下文不存在则返回 None
        """
        context = self.get_context(correlation_id)
        if not context:
            logger.warning(f"Context not found for correlation_id: {correlation_id}")
            return None

        return context.start_span(operation, parent_span_id, metadata)

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息。
        
        Returns:
            统计字典
        """
        with self._lock:
            return dict(self._stats)

    def list_active_contexts(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        列出活动的追踪上下文。
        
        Args:
            limit: 最多返回的上下文数量
            
        Returns:
            上下文列表
        """
        with self._lock:
            contexts = list(self._contexts.values())
            return [ctx.to_dict() for ctx in contexts[:limit]]


# ============ 全局单例 ============

_global_trace_manager: Optional[TraceManager] = None
_global_lock = threading.Lock()


def get_trace_manager() -> TraceManager:
    """
    获取全局追踪管理器（单例）。
    
    Returns:
        TraceManager 实例
    """
    global _global_trace_manager

    with _global_lock:
        if _global_trace_manager is None:
            _global_trace_manager = TraceManager()

    return _global_trace_manager


def trace_span(operation: str, metadata: Optional[Dict[str, Any]] = None):
    """
    装饰器：自动追踪函数调用。
    
    使用方式:
        @trace_span("execute_action")
        def execute_action(self, ...):
            ...
    
    Args:
        operation: 操作名称
        metadata: 元数据（可选）
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            manager = get_trace_manager()
            context = manager.get_current_context()

            if context:
                span = context.start_span(operation, metadata=metadata)
                try:
                    result = func(*args, **kwargs)
                    return result
                finally:
                    context.finish_span(span)
            else:
                # 没有追踪上下文，直接执行
                return func(*args, **kwargs)

        return wrapper

    return decorator
