"""
Agent runtime - The main execution engine.

This module defines Agent class which coordinates
all components to execute tasks using FSM + planning paradigm.

The Agent is responsible for:
- Managing the main execution loop
- Coordinating planner and executor
- Handling state transitions
- Managing recovery and fallback
- Tracking execution history
"""

from typing import Any, Dict, List, Optional
import time
import logging
import threading
from collections import deque

logger = logging.getLogger("agent_sdk.agent")

from agent_sdk.core.state import AgentState
from agent_sdk.core.memory import Memory
from agent_sdk.core.action import ActionExecutionResult, ExecutionStatus
from agent_sdk.core.planner import PlannerEngine, PlanningResult
from agent_sdk.core.executor import Executor
from agent_sdk.core.async_executor import AsyncExecutor
from agent_sdk.core.governance import (
    ResourceGovernor,
    ResourceManagerGovernor,
)
from agent_sdk.core.decision_contract import (
    DecisionContract,
    PlannerDecisionContract,
)
from agent_sdk.core.transition import TransitionGuard
from agent_sdk.core.exceptions import ExecutionError
from agent_sdk.llm.base import BaseLLM
from agent_sdk.tools.registry import ToolRegistry
from agent_sdk.policy.stop_condition import StopCondition
from agent_sdk.runtime.context import RunContext
from agent_sdk.runtime.recovery import RecoveryStrategy
from agent_sdk.core.metrics import MetricsRegistry  # 轻量化指标
from agent_sdk.runtime.resource_manager import ResourceManager, ResourceConfig, AgentQuota

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_sdk.core.planner import DeterministicRouter


class Agent:
    """
    Main Agent class for task execution.
    
    The Agent coordinates all components to execute tasks
    following FSM + planning paradigm.
    """

    def __init__(
            self,
            initial_state: AgentState,
            llm: BaseLLM,
            transition_guard: TransitionGuard,
            tool_registry: ToolRegistry,
            executor: Optional[Executor] = None,
            async_executor: Optional[AsyncExecutor] = None,  # P0-1-FINAL
            stop_condition: Optional[StopCondition] = None,
            recovery_strategy: Optional[RecoveryStrategy] = None,
            deterministic_router: Optional['DeterministicRouter'] = None,
            max_steps: int = 100,
            ui_available: bool = True,
            enable_circuit_breaker: bool = True,
            circuit_breaker_config: Optional[Dict[str, Any]] = None,
            governor: Optional[ResourceGovernor] = None,  # 统一治理契约入口
            resource_manager: Optional[ResourceManager] = None,  # 向后兼容入参（会转换为 governor）
            quota: Optional[AgentQuota] = None,  # 统一配额类型
            agent_name: Optional[str] = None,  # Agent 名称
            decision_contract: Optional[DecisionContract] = None,  #  统一决策契约
            safety_guard: Optional[Any] = None
    ):
        """
        Initialize Agent (支持异步执行器和共享熔断器).
        
        支持资源管理和隔离
        支持全局重试计数器和防护机制
        
        Args:
            initial_state: The initial FSM state
            llm: The LLM interface to use
            transition_guard: Guard for validating state transitions
            tool_registry: Registry of available tools/actions
            executor: Optional executor (default: creates new one)
            async_executor: Optional async executor
            stop_condition: Optional condition for stopping execution
            recovery_strategy: Optional strategy for handling failures
            deterministic_router: Optional router for deterministic shortcuts (SOPs)
            max_steps: Maximum number of execution steps
            ui_available: UI是否可用，为False时会应用HITL回退策略
            enable_circuit_breaker: Enable circuit breaker protection
            circuit_breaker_config: Optional circuit breaker configuration
            governor: Optional resource governor
            resource_manager: Optional resource manager for isolation (will be wrapped as governor)
            quota: Optional resource quota for this agent
            agent_name: Optional agent name for resource management
            decision_contract: Optional decision contract
            safety_guard: Optional safe guard
        """
        self.initial_state = initial_state
        self.llm = llm
        self.transition_guard = transition_guard
        self.tool_registry = tool_registry
        self.stop_condition = stop_condition
        self.recovery_strategy = recovery_strategy
        self.deterministic_router = deterministic_router
        self.max_steps = max_steps
        self.ui_available = ui_available
        self.safety_guard = safety_guard

        # 统一治理入口到 ResourceGovernor
        resolved_agent_name = agent_name or f"agent_{id(self)}"
        if quota is None:
            quota = AgentQuota.default()

        if governor is not None and resource_manager is not None:
            raise ValueError(
                "Pass either 'governor' or 'resource_manager', not both."
            )
        if governor is None:
            if resource_manager is None:
                resource_manager = ResourceManager(
                    config=ResourceConfig.for_edge_device(cpu_cores=4, ram_gb=2)
                )
            governor = ResourceManagerGovernor(
                resource_manager=resource_manager,
                enable_circuit_breaker=enable_circuit_breaker,
                circuit_breaker_config=circuit_breaker_config,
            )

        self.governor = governor
        self.resource_manager = getattr(governor, "resource_manager", None)
        self.quota = quota

        # 初始化同步 Executor（注入共享熔断器和治理器）
        # 架构师建议1: 防范用户自定义 Executor 导致熔断器丢失
        self.executor = executor or Executor(
            governor=self.governor,
            agent_name=resolved_agent_name
        )
        if hasattr(self.executor, "configure_governance"):
            self.executor.configure_governance(
                governor=self.governor,
                agent_name=resolved_agent_name
            )

        # Phase 2: AsyncExecutor 接入统一治理器
        if async_executor is None:
            async_executor = AsyncExecutor(
                agent_name=resolved_agent_name,
                governor=self.governor
            )
        elif hasattr(async_executor, "configure_governance"):
            async_executor.configure_governance(
                governor=self.governor,
                agent_name=resolved_agent_name
            )
        self.async_executor = async_executor

        # Phase 2: 初始化 MetricsRegistry
        self._metrics = MetricsRegistry.get_instance()
        self._execution_count = self._metrics.counter(
            name="agent_executions_total",
            description="Total number of agent executions",
            labels=["agent_name"]
        )
        self._execution_duration = self._metrics.gauge(
            name="agent_execution_duration_seconds",
            description="Agent execution duration in seconds",
            labels=["agent_name"]
        )

        # Multi-agent identity:
        # - agent_id: immutable governance key (resource registration/unregistration)
        # - name: mutable display/routing name used by orchestrator and mailbox
        self.agent_id: str = resolved_agent_name
        self.name: Optional[str] = resolved_agent_name
        self.orchestrator: Optional[Any] = None  # AgentOrchestrator instance
        self.shared_memory: Optional[Any] = None  # SharedMemory instance
        self.mailbox_enabled: bool = False  # Whether mailbox is enabled
        self._mailbox: List[Any] = []  # Private mailbox for messages
        self._input_queue: deque = deque(maxlen=10)  # Queue for pending user inputs (to prevent overwriting)
        self._current_context: Optional[RunContext] = None  # Maintain current context across steps

        # Recovery sleep management (cooperative scheduling)
        self._wakeup_time: float = 0.0  # Next allowed scheduling timestamp
        self._is_sleeping: bool = False  # Whether agent is currently sleeping

        # Create planner engine
        self.planner = PlannerEngine(
            llm=llm,
            transition_guard=transition_guard,
            deterministic_router=deterministic_router
        )

        # 统一决策入口到 DecisionContract
        self.decision_contract = decision_contract or PlannerDecisionContract(
            planner=self.planner,
            llm=llm
        )

        # Register actions/states via contract
        action_specs = tool_registry.get_all_action_specs()
        self.decision_contract.bind_actions(action_specs)

        state_enum = type(initial_state)
        self.decision_contract.bind_states(state_enum)
        self.decision_contract.validate_startup()

        # 注册工具到 sync 和 async executor
        tool_executors = tool_registry.create_executor()
        for action_name, tool_executor in tool_executors.items():
            self.executor.register_executor(action_name, tool_executor)
            self.async_executor.register_executor(action_name, tool_executor)

        # 全局重试计数器和防护机制
        self._global_retry_count: Dict[str, int] = {}
        self._global_retry_limit: int = 10  # 全局重试上限
        self._max_recovery_steps: int = 20  # 恢复链最大步数（防递归/防无限恢复）
        self._failure_window: deque = deque(maxlen=20)  # 滑动窗口：记录最近 N 次失败的时间戳
        self._retry_lock = threading.RLock()  # 线程安全锁

        # Fallback 深度限制
        self._fallback_depth: int = 0
        self._fallback_depth_limit: int = 3  # 最大 fallback 深度
        self._fallback_stack: List[str] = []  # Fallback 调用栈
        self._fallback_history: Dict[str, int] = {}  # 检测循环的辅助结构
        self._max_same_fallback: int = 2  # 同一种 fallback 最多连续调用 2 次

        # 离线模式配置
        self._offline_mode: bool = False
        self._offline_fallback_action: Optional[Any] = None
        self._offline_fallback_message: str = "服务暂时不可用，请稍后再试"
        self._offline_timestamp: float = 0.0  # 记录进入离线模式的时间
        self._offline_nlp_model: Optional[Any] = None  # 可选：本地 NLP 模型（用于离线模式）

        # Fail-fast 资源注册，禁止“注册失败仍继续运行”
        success = self.governor.register_agent(self.agent_id, self.quota)
        if not success:
            raise RuntimeError(
                f"Failed to register agent '{self.agent_id}' with resource governor. "
                "Step-0 contract requires successful resource admission at startup."
            )

        logger.info(
            f"Agent '{self.agent_id}' registered with resource governor. "
            f"Quota: threads={self.quota.max_threads}, "
            f"memory={self.quota.max_memory_bytes / (1024 ** 2):.1f}MB, "
            f"rate={self.quota.max_rate_rpm} RPM"
        )

    # ============ 全局重试计数器方法 ============

    def _increment_global_retry(self, action_name: str) -> bool:
        """
        增加全局重试计数，并检查是否超过限制。
        
        使用滑动窗口检测短期内的频繁失败。
        
        Args:
            action_name: 失败的操作名称
            
        Returns:
            True if retry is allowed, False if limit exceeded
        """
        with self._retry_lock:
            now = time.time()

            # 记录失败时间
            self._failure_window.append(now)

            # 检查滑动窗口内的失败频率（最近 20 次失败）
            if len(self._failure_window) == 20:
                # 计算最近 20 次失败的时间跨度
                time_span = now - self._failure_window[0]
                if time_span < 10.0:  # 10 秒内失败 20 次 → 异常
                    logger.error(
                        f"Failure rate too high: 20 failures in {time_span:.1f}s. "
                        f"Forcing offline mode."
                    )
                    return False

            # 增加全局重试计数
            self._global_retry_count[action_name] = \
                self._global_retry_count.get(action_name, 0) + 1

            # 检查是否超过全局限制
            if self._global_retry_count[action_name] > self._global_retry_limit:
                logger.error(
                    f"Global retry limit exceeded for '{action_name}': "
                    f"{self._global_retry_count[action_name]}/{self._global_retry_limit}. "
                    f"Forcing offline mode."
                )
                return False

            logger.debug(
                f"Global retry count for '{action_name}': "
                f"{self._global_retry_count[action_name]}/{self._global_retry_limit}"
            )
            return True

    def _reset_global_retry(self, action_name: str = None) -> None:
        """
        重置全局重试计数器。
        
        关键：成功后必须清除对应的重试计数，防止"慢性毒药"陷阱。
        
        Args:
            action_name: 要重置的操作名称，None 表示重置全部
        """
        with self._retry_lock:
            if action_name:
                self._global_retry_count.pop(action_name, None)
            else:
                self._global_retry_count.clear()
                self._failure_window.clear()

    # ============ Fallback 深度限制方法 ============

    def _enter_fallback(self, recovery_type: str) -> bool:
        """
        进入 Fallback 模式，检查深度限制。
        
        Args:
            recovery_type: RecoveryStrategy 类型名称
            
        Returns:
            True if allowed, False if depth limit exceeded
        """
        with self._retry_lock:
            # 检查 fallback 深度
            if self._fallback_depth >= self._fallback_depth_limit:
                logger.error(
                    f"Fallback depth limit exceeded: {self._fallback_depth}/{self._fallback_depth_limit}. "
                    f"Forcing offline mode."
                )
                return False

            # 检测循环：同一种 fallback 不能连续调用太多次
            same_fallback_count = self._fallback_history.get(recovery_type, 0)
            if same_fallback_count >= self._max_same_fallback:
                logger.error(
                    f"Fallback cycle detected: '{recovery_type}' called {same_fallback_count} times. "
                    f"Forcing offline mode."
                )
                return False

            # 更新计数器
            self._fallback_depth += 1
            self._fallback_stack.append(recovery_type)
            self._fallback_history[recovery_type] = same_fallback_count + 1

            logger.debug(
                f"Entering fallback (depth={self._fallback_depth}): {recovery_type}"
            )
            return True

    def _exit_fallback(self, recovery_type: str) -> None:
        """
        退出 Fallback 模式。
        
        关键：必须使用 try...finally 包裹，防止状态泄漏。
        
        Args:
            recovery_type: RecoveryStrategy 类型名称
        """
        with self._retry_lock:
            if self._fallback_stack and self._fallback_stack[-1] == recovery_type:
                self._fallback_stack.pop()
                self._fallback_depth -= 1

                # 重置该 fallback 的历史计数（避免误判）
                self._fallback_history[recovery_type] = 0

                logger.debug(
                    f"Exiting fallback (depth={self._fallback_depth}): {recovery_type}"
                )
            else:
                logger.warning(
                    f"Fallback stack mismatch: expected '{recovery_type}', "
                    f"got '{self._fallback_stack[-1] if self._fallback_stack else 'empty'}'"
                )

    # ============ 纯异步执行方法 ============

    async def _execute_action_async(
            self,
            context: RunContext,
            planning_result: PlanningResult
    ) -> None:
        """
        Execute planned action using async executor
        
        支持资源检查
        支持成功后清除重试计数
        
        Args:
            context: Current run context
            planning_result: Result from planner
        """
        if self._record_noop_step_if_needed(context, planning_result):
            return

        action = planning_result.action
        pre_execution_snapshot = context.memory.to_dict(deep_copy=True)

        # 1. 获取标准化结果（异步执行，带 Token）
        try:
            result: ActionExecutionResult = await self.async_executor.aexecute(
                action,
                context.memory.to_dict()
            )
        except Exception as e:
            logger.error(f"Async action execution failed: {e}", exc_info=True)
            raise ExecutionError(f"Async action execution failed: {str(e)}") from e

        self._handle_action_execution_result(
            context=context,
            planning_result=planning_result,
            result=result,
            pre_execution_snapshot=pre_execution_snapshot,
            error_log_prefix="Async tool execution failed",
            error_exception_prefix="Async tool",
        )

    def _record_noop_step_if_needed(
        self,
        context: RunContext,
        planning_result: PlanningResult
    ) -> bool:
        """Record a no-op planning step when action is None."""
        if planning_result.action is not None:
            return False

        next_state = planning_result.next_state
        if next_state:
            context.add_step(
                action=None,
                action_inputs={},
                action_outputs={},
                next_state=next_state,
                reasoning=planning_result.reasoning
            )
        return True

    def _handle_interaction_required_result(
        self,
        context: RunContext,
        planning_result: PlanningResult,
        result: ActionExecutionResult,
        pre_execution_snapshot: Dict[str, Any]
    ) -> None:
        """Handle INTERACTION_REQUIRED result for both sync and async chains."""
        action = planning_result.action
        next_state = planning_result.next_state

        is_driving_safe = True
        if hasattr(self, 'safety_guard') and self.safety_guard:
            is_driving_safe = self.safety_guard.is_safe_to_interrupt(
                context.memory.to_dict(),
                trigger_priority=50
            )

        if not self.ui_available or not is_driving_safe:
            if not is_driving_safe and result.interaction_fallback:
                if result.interaction_fallback.mode == 'voice':
                    logger.warning(
                        "High risk driving context detected. "
                        "Forcing interaction fallback from 'voice' to 'skip' for safety."
                    )
                    result.interaction_fallback.mode = 'skip'

            if not result.interaction_fallback:
                context.metadata["stop_reason"] = (
                    "driving_safety_restricted" if not is_driving_safe else "no_ui_and_no_fallback"
                )
                return

        if not self.ui_available and result.interaction_fallback:
            try:
                fallback_data = result.interaction_fallback.apply(
                    interaction_data=result.data,
                    memory=context.memory.to_dict()
                )

                context.memory.update(fallback_data)

                context.add_step(
                    action=action,
                    action_inputs=action.inputs,
                    action_outputs=fallback_data,
                    next_state=next_state or context.state,
                    reasoning=f"Applied fallback strategy: {result.interaction_fallback.mode}",
                    metadata={
                        "status": "FALLBACK_APPLIED",
                        "fallback_mode": result.interaction_fallback.mode
                    },
                    memory_snapshot=pre_execution_snapshot,
                )

                if result.interaction_fallback.mode in ('skip', 'default', 'custom'):
                    context.state = next_state or context.state
                    return

                if result.interaction_fallback.mode == 'voice':
                    context.metadata["stop_reason"] = "voice_interaction_required"
                    context.metadata["voice_data"] = fallback_data
                    return

                context.metadata["stop_reason"] = "interaction_required"
                return

            except Exception as e:
                logger.error(f"Fallback strategy failed: {e}", exc_info=True)
                raise ExecutionError(f"Fallback strategy failed: {str(e)}") from e

        context.metadata["stop_reason"] = "interaction_required"
        context.metadata["interaction_data"] = result.data
        context.metadata["interaction_schema"] = result.interaction_schema

        if result.data:
            context.memory.update(result.data)

        context.add_step(
            action=action,
            action_inputs=action.inputs,
            action_outputs=result.data,
            next_state=next_state or context.state,
            reasoning="Pausing for user interaction.",
            metadata={"status": "INTERACTION_REQUIRED"},
            memory_snapshot=pre_execution_snapshot,
        )

    def _handle_action_execution_result(
        self,
        context: RunContext,
        planning_result: PlanningResult,
        result: ActionExecutionResult,
        pre_execution_snapshot: Dict[str, Any],
        error_log_prefix: str,
        error_exception_prefix: str
    ) -> None:
        """Unified result handler for sync/async action execution chains."""
        action = planning_result.action
        next_state = planning_result.next_state

        if result.status == ExecutionStatus.INTERACTION_REQUIRED:
            self._handle_interaction_required_result(
                context=context,
                planning_result=planning_result,
                result=result,
                pre_execution_snapshot=pre_execution_snapshot
            )
            return

        if result.is_success:
            self._reset_global_retry(action.spec.name)
            context.memory.update(result.data)

            context.add_step(
                action=action,
                action_inputs=action.inputs,
                action_outputs=result.data,
                next_state=next_state or context.state,
                reasoning=planning_result.reasoning,
                metadata={"status": "OK"},
                memory_snapshot=pre_execution_snapshot,
            )
            return

        context.add_step(
            action=action,
            action_inputs=action.inputs,
            action_outputs={"error": result.error},
            next_state=context.state,
            reasoning=planning_result.reasoning,
            metadata={"status": "ERROR", "error_msg": result.error},
            memory_snapshot=pre_execution_snapshot,
        )

        logger.error(
            f"{error_log_prefix}: tool={result.tool_name}, "
            f"error={result.error}, "
            f"state={context.state.name}, "
            f"step={context.get_step_count()}"
        )
        raise ExecutionError(f"{error_exception_prefix} {result.tool_name} failed: {result.error}")

    async def _plan_next_action_async(self, context: RunContext) -> PlanningResult:
        """
        Plan next action using async LLM.
        
        Args:
            context: Current run context
            
        Returns:
            Planning result with action and next state
        """
        # Get available actions
        available_actions = self.tool_registry.get_available_actions(
            context.memory.to_dict()
        )

        # Plan via decision contract
        result = await self.decision_contract.aplan(
            current_state=context.state,
            memory=context.memory,
            available_actions=available_actions
        )

        return result

    async def run_step_async(
            self,
            memory: Optional[Memory] = None,
            context: Optional[RunContext] = None
    ) -> Optional[RunContext]:
        """
        Execute a single step asynchronously (使用纯异步执行).
        
        This is async version of run_step, using async_executor
        to avoid blocking the event loop.
        
        Args:
            memory: Optional memory (uses pending input if provided)
            context: Optional existing context (creates new if None)
            
        Returns:
            Updated RunContext, or None if execution stopped
        """
        # Initialize or use existing context
        if context is None:
            if self._current_context is None:
                # Create new context only if we don't have one
                context = RunContext(
                    initial_state=self.initial_state,
                    state=self.initial_state,
                    memory=memory or Memory()
                )
                self._current_context = context
            else:
                # Use existing context to preserve history
                context = self._current_context

        # Process pending input from queue (to prevent overwriting)
        if self._input_queue:
            context.memory["user_input"] = self._input_queue.popleft()

        # Process messages from mailbox
        self.process_messages(context)

        # Execute one planning-execution cycle
        try:
            # Check step limit
            if context.get_step_count() >= self.max_steps:
                context.metadata["stop_reason"] = "max_steps_reached"
                return context

            # Plan next action using async LLM
            planning_result = await self._plan_next_action_async(context)

            # Check if done
            if planning_result.is_done():
                context.state = planning_result.next_state or context.state
                context.metadata["stop_reason"] = "planner_done"
                # Clear context when task is complete
                if planning_result.is_done():
                    self._current_context = None
                # Mark as inactive for event-driven scheduling
                if self.orchestrator and hasattr(self, 'name'):
                    self.orchestrator.mark_inactive(self.name)
                return context

            # 使用纯异步执行（不会阻塞事件循环）
            await self._execute_action_async(context, planning_result)

            # Check if should stop
            if self._should_stop(context):
                # Mark as inactive for event-driven scheduling
                if self.orchestrator and hasattr(self, 'name'):
                    self.orchestrator.mark_inactive(self.name)

            # Check if yielding for retry (don't mark as inactive)
            if context.metadata.get("stop_reason") == "yielding_for_retry":
                # Agent is sleeping, don't mark as inactive
                # It will be woken up by scheduler when delay expires
                return context

            return context

        except Exception as e:
            # Try to recover
            if self.recovery_strategy and self._try_recover(e, context):
                return context
            else:
                # Recovery failed
                context.metadata["stop_reason"] = f"unrecoverable_error: {str(e)}"
                context.metadata["error"] = str(e)
                # Mark as inactive for event-driven scheduling
                if self.orchestrator and hasattr(self, 'name'):
                    self.orchestrator.mark_inactive(self.name)
                return context

    # ============ shutdown 方法 ============

    def shutdown(self) -> None:
        """
        Shutdown Agent and release resources
        
        释放资源管理器中的 Agent 注册
        清理全局重试计数器
        """
        display_name = self.name if hasattr(self, 'name') else 'unknown'
        logger.info(
            f"Shutting down agent display_name='{display_name}', agent_id='{self.agent_id}'"
        )

        # 关闭同步 Executor
        if self.executor and hasattr(self.executor, 'is_shutdown') and not self.executor.is_shutdown:
            self.executor.shutdown(wait=False, cancel_futures=True)

        # 关闭异步 Executor (AsyncExecutor 没有资源需要清理)
        # self.async_executor 不需要 shutdown

        # 清空上下文
        self._current_context = None

        # 注销治理器中的 Agent
        if self.governor and self.agent_id:
            try:
                self.governor.unregister_agent(self.agent_id)
                logger.info(
                    f"Agent '{self.agent_id}' unregistered from resource governor. "
                    f"Released resources: threads and memory quota."
                )
            except Exception as e:
                logger.error(
                    f"Failed to unregister agent '{self.agent_id}' from resource governor: {e}",
                    exc_info=True
                )

        # 清理全局重试计数器
        with self._retry_lock:
            self._global_retry_count.clear()
            self._failure_window.clear()
            self._fallback_depth = 0
            self._fallback_stack.clear()
            self._fallback_history.clear()
            self._offline_mode = False
            self._offline_timestamp = 0.0

        logger.info("Agent shutdown complete")

    # ============ 核心异步入口（100% 异步化）============

    async def run_async(
            self,
            user_input: str,
            initial_memory: Optional[Dict[str, Any]] = None
    ) -> RunContext:
        """
        Execute agent with user input using pure async execution
        
        这是核心的原生异步入口（推荐使用）。
        
        100% 异步化，内部只有异步引擎，没有任何复杂的条件分支。
        向上提供兼容的同步外壳，但带有防死锁拦截。
        
        记录执行指标。
        
        Args:
            user_input: The user's input/request
            initial_memory: Optional initial memory state
            
        Returns:
            RunContext with execution history and results
        """
        import asyncio
        import warnings
        
        # 记录执行指标
        agent_name = self.agent_id or self.name or "unknown"
        self._execution_count.inc(labels={"agent_name": agent_name})
        
        start_time = time.time()
        
        try:
            # 闭环设计 - 每次收到新的用户明确指令，重置健康状态，退出离线模式
            # 给系统一个重新恢复在线的机会
            if self._is_in_offline_mode():
                logger.info("New user input received, attempting to recover from offline mode.")
                self.reset_health_metrics()

            # Initialize run context
            memory = Memory(initial_memory or {})
            memory["user_input"] = user_input

            context = RunContext(
                initial_state=self.initial_state,
                state=self.initial_state,
                memory=memory
            )

            # Main async execution loop
            while not self._should_stop(context):
                # Check step limit
                if context.get_step_count() >= self.max_steps:
                    context.metadata["stop_reason"] = "max_steps_reached"
                    logger.warning(f"Max steps reached: {self.max_steps}")
                    break

                try:
                    # Plan next action using async planner
                    planning_result = await self._plan_next_action_async(context)

                    # Check if done
                    if planning_result.is_done():
                        context.state = planning_result.next_state or context.state
                        context.metadata["stop_reason"] = "planner_done"
                        logger.info("Planner signaled task is done")
                        break

                    # Execute action using async executor
                    await self._execute_action_async(context, planning_result)

                    # Check if action requested stop (e.g., interaction required)
                    if "stop_reason" in context.metadata:
                        logger.info(f"Stopping due to: {context.metadata.get('stop_reason')}")
                        break

                except KeyboardInterrupt:
                    context.metadata["stop_reason"] = "user_interrupted"
                    logger.info("User interrupted execution")
                    break

                except Exception as e:
                    # Try to recover
                    if self.recovery_strategy and self._try_recover(e, context):
                        logger.info(f"Recovery succeeded for error: {str(e)}")
                        continue
                    else:
                        # Recovery failed, stop execution gracefully
                        context.metadata["stop_reason"] = f"unrecoverable_error: {str(e)}"
                        context.metadata["error"] = str(e)
                        context.metadata["error_type"] = type(e).__name__

                        logger.error(
                            f"Recovery failed for error: {str(e)} (type: {type(e).__name__}). "
                            f"Stopping execution gracefully. "
                            f"State: {context.state.name}, Step: {context.get_step_count()}",
                            exc_info=True
                        )

                        break

            # Finalize context
            context.metadata["end_time"] = context.get_elapsed_time()

            # Phase 2: 更新执行时长指标
            duration = time.time() - start_time
            self._execution_duration.set(
                value=duration,
                labels={"agent_name": agent_name}
            )

            # Log final status
            stop_reason = context.metadata.get("stop_reason", "unknown")
            logger.info(
                f"Async execution stopped: reason={stop_reason}, "
                f"steps={context.get_step_count()}, "
                f"time={duration:.2f}s"
            )

            return context

        except Exception as e:
            logger.error(f"Unexpected error in run_async: {e}", exc_info=True)
            raise

    def run(
            self,
            user_input: str,
            initial_memory: Optional[Dict[str, Any]] = None
    ) -> RunContext:
        """
        Execute agent with user input
        
        主循环异常处理，确保 Recovery 失败时
        不会导致主循环崩溃，而是优雅地停止执行。
        
        每次新的用户请求时，重置健康状态，给予恢复机会。
        
        Args:
            user_input: The user's input/request
            initial_memory: Optional initial memory state
            
        Returns:
            RunContext with execution history and results
        """
        # 闭环设计 - 每次收到新的用户明确指令，重置健康状态，退出离线模式
        # 给系统一个重新恢复在线的机会
        if self._is_in_offline_mode():
            logger.info("New user input received, attempting to recover from offline mode.")
            self.reset_health_metrics()

        # Initialize run context
        memory = Memory(initial_memory or {})
        memory["user_input"] = user_input

        context = RunContext(
            initial_state=self.initial_state,
            state=self.initial_state,
            memory=memory
        )

        # Main execution loop
        while not self._should_stop(context):
            # Check step limit
            if context.get_step_count() >= self.max_steps:
                context.metadata["stop_reason"] = "max_steps_reached"
                logger.warning(f"Max steps reached: {self.max_steps}")
                break

            try:
                # Plan next action
                planning_result = self._plan_next_action(context)

                # Check if done
                if planning_result.is_done():
                    # 统一在执行完成后更新状态，即使 next_state 为 None 也保持当前状态
                    context.state = planning_result.next_state or context.state
                    context.metadata["stop_reason"] = "planner_done"
                    logger.info("Planner signaled task is done")
                    break

                # Execute action
                self._execute_action(context, planning_result)

                # Check if action requested stop (e.g., interaction required)
                if "stop_reason" in context.metadata:
                    logger.info(f"Stopping due to: {context.metadata.get('stop_reason')}")
                    break

            except KeyboardInterrupt:
                # User interrupted, stop gracefully
                context.metadata["stop_reason"] = "user_interrupted"
                logger.info("User interrupted execution")
                break

            except Exception as e:
                # Try to recover
                if self.recovery_strategy and self._try_recover(e, context):
                    logger.info(f"Recovery succeeded for error: {str(e)}")
                    continue
                else:
                    # Recovery failed, stop execution gracefully
                    # 原来的代码会 raise 异常，导致主循环崩溃
                    # 现在改为 break，优雅地停止执行
                    context.metadata["stop_reason"] = f"unrecoverable_error: {str(e)}"
                    context.metadata["error"] = str(e)
                    context.metadata["error_type"] = type(e).__name__

                    # 添加详细的错误日志
                    logger.error(
                        f"Recovery failed for error: {str(e)} (type: {type(e).__name__}). "
                        f"Stopping execution gracefully. "
                        f"State: {context.state.name}, Step: {context.get_step_count()}",
                        exc_info=True
                    )

                    break  # 【关键修改】使用 break 而不是 raise

        # Finalize context
        context.metadata["end_time"] = context.get_elapsed_time()

        # Log final status
        stop_reason = context.metadata.get("stop_reason", "unknown")
        logger.info(
            f"Execution stopped: reason={stop_reason}, "
            f"steps={context.get_step_count()}, "
            f"time={context.get_elapsed_time():.2f}s"
        )

        return context

    def _should_stop(self, context: RunContext) -> bool:
        """
        Check if execution should stop.
        
        添加异常处理，避免 Stop condition 评估失败导致崩溃。
        
        Args:
            context: Current run context
            
        Returns:
            True if execution should stop
        """
        if self.stop_condition:
            try:
                return self.stop_condition.should_stop(
                    context.state,
                    context.memory,
                    context.execution_history
                )
            except Exception as e:
                # Stop condition evaluation failed, log but don't crash
                logger.warning(f"Stop condition evaluation failed: {e}", exc_info=True)
                return False
        return False

    def _plan_next_action(self, context: RunContext) -> PlanningResult:
        """
        Plan next action.
        
        添加异常处理和详细日志。
        
        Args:
            context: Current run context
            
        Returns:
            Planning result with action and next state
        """
        try:
            # Get available actions
            available_actions = self.tool_registry.get_available_actions(
                context.memory.to_dict()
            )

            # Plan via decision contract
            result = self.decision_contract.plan(
                current_state=context.state,
                memory=context.memory,
                available_actions=available_actions
            )

            return result

        except Exception as e:
            # 【P2-2 修复】Planning failed, log error
            logger.error(f"Planning failed: {e}", exc_info=True)
            raise ExecutionError(f"Planning failed: {str(e)}") from e

    def _execute_action(
            self,
            context: RunContext,
            planning_result: PlanningResult
    ) -> None:
        """
        Execute planned action with status handling.
        
        P0-6 Phase 2: 添加资源检查
        P1-8 Phase 1: 成功后清除重试计数
        
        Args:
            context: Current run context
            planning_result: Result from planner
        """
        if self._record_noop_step_if_needed(context, planning_result):
            return

        action = planning_result.action
        pre_execution_snapshot = context.memory.to_dict(deep_copy=True)

        # 1. 获取标准化结果
        try:
            result: ActionExecutionResult = self.executor.execute(
                action,
                context.memory.to_dict()
            )
        except Exception as e:
            # 【P2-2 修复】Execution failed, log error
            logger.error(f"Action execution failed: {e}", exc_info=True)
            raise ExecutionError(f"Action execution failed: {str(e)}") from e

        self._handle_action_execution_result(
            context=context,
            planning_result=planning_result,
            result=result,
            pre_execution_snapshot=pre_execution_snapshot,
            error_log_prefix="Tool execution failed",
            error_exception_prefix="Tool",
        )

    def _try_recover(
            self,
            error: Exception,
            context: RunContext
    ) -> bool:
        """
        Try to recover from an error (P2-2 修复版).
        
        【P2-2 修复】添加详细的错误日志和异常处理。
        
        ✅ P1-8 Phase 1: 集成全局重试计数、fallback 深度限制、强制降级机制。
        ✅ P1-8 Phase 1: 使用 try...finally 确保状态栈绝对安全，防止泄漏。
        
        Args:
            error: The error that occurred
            context: Current run context
            
        Returns:
            True if recovery succeeded, False otherwise
        """
        if not self.recovery_strategy:
            return False

        current_error: Exception = error
        max_recovery_steps = max(
            1,
            int(getattr(self, "_max_recovery_steps", self._global_retry_limit * 2))
        )
        recovery_step = 0

        while recovery_step < max_recovery_steps:
            recovery_step += 1
            try:
                if not self.recovery_strategy.can_recover(current_error, context):
                    return False

                recovery_plan = self.recovery_strategy.recover(current_error, context)
                if not recovery_plan:
                    return False

                recovery_action = recovery_plan.get("action")

                if recovery_action == "retry":
                    last_step = context.get_last_step()
                    if not last_step or not last_step.action:
                        return False

                    action_name = last_step.action.spec.name
                    if not self._increment_global_retry(action_name):
                        return self._force_offline_fallback(context)

                    if not self._enter_fallback("retry"):
                        return self._force_offline_fallback(context)

                    try:
                        retry_count = recovery_plan.get("retry_count", 1)
                        delay = recovery_plan.get("delay", 0)

                        if delay > 0:
                            self._wakeup_time = time.time() + delay
                            self._is_sleeping = True
                            context.metadata["stop_reason"] = "yielding_for_retry"
                            context.metadata["retry_info"] = {
                                "delay": delay,
                                "retry_count": retry_count,
                                "wakeup_time": self._wakeup_time
                            }
                            return True

                        rolled_back_step = context.rollback_last_step()
                        if rolled_back_step is None:
                            return False
                        if rolled_back_step.memory_snapshot is not None:
                            context.memory.restore(rolled_back_step.memory_snapshot)

                        retry_planning_result = PlanningResult(
                            action=last_step.action,
                            next_state=last_step.next_state or context.state,
                            reasoning=f"System Retry (Attempt {retry_count}): {recovery_plan.get('reasoning', '')}",
                            metadata={
                                "is_retry": True,
                                "retry_count": retry_count,
                                "global_retry_count": self._global_retry_count.get(action_name, 0),
                                "fallback_depth": self._fallback_depth
                            }
                        )

                        self._execute_action(context, retry_planning_result)
                        return True

                    except Exception as retry_error:
                        current_error = retry_error
                        continue
                    finally:
                        self._exit_fallback("retry")

                if recovery_action == "rollback":
                    if not self._enter_fallback("rollback"):
                        return self._force_offline_fallback(context)
                    try:
                        return True
                    finally:
                        self._exit_fallback("rollback")

                if recovery_action == "alternative":
                    if not self._enter_fallback("alternative"):
                        return self._force_offline_fallback(context)
                    try:
                        alternative = recovery_plan.get("alternative_action")
                        if not alternative:
                            return False
                        planning_result = PlanningResult(
                            action=alternative,
                            next_state=recovery_plan.get("next_state"),
                            reasoning=recovery_plan.get("reasoning", ""),
                            metadata={"recovery": True}
                        )
                        self._execute_action(context, planning_result)
                        return True
                    finally:
                        self._exit_fallback("alternative")

                if recovery_action == "degrade":
                    if not self._enter_fallback("degrade"):
                        return self._force_offline_fallback(context)
                    try:
                        degraded = recovery_plan.get("degraded_action")
                        if not degraded:
                            return False
                        planning_result = PlanningResult(
                            action=degraded,
                            next_state=recovery_plan.get("next_state"),
                            reasoning=recovery_plan.get("reasoning", ""),
                            metadata={"recovery": True, "degraded": True}
                        )
                        self._execute_action(context, planning_result)
                        return True
                    finally:
                        self._exit_fallback("degrade")

                return False

            except Exception as e:
                logger.error(
                    f"Recovery process failed: {str(e)} (type: {type(e).__name__})",
                    exc_info=True
                )
                return False

        logger.error(
            "Recovery step limit exceeded: %s steps. Forcing offline fallback.",
            max_recovery_steps
        )
        return self._force_offline_fallback(context)

    # ============ P1-8 Phase 1: 强制降级方法 ============

    def _force_offline_fallback(self, context: RunContext) -> bool:
        """
        强制降级为离线模式。
        
        当检测到异常（如重试次数过多、fallback 深度过深）时，
        强制进入离线模式，使用本地规则或固定话术。
        
        ✅ 架构师建议：使用 _retry_lock 确保内存可见性。
        
        Args:
            context: 当前运行上下文
            
        Returns:
            True if fallback succeeded, False otherwise
        """
        logger.warning("Forcing offline fallback mode")

        # 1. 标记离线模式
        # ✅ 架构师建议：显式加锁确保跨线程内存可见性
        with self._retry_lock:
            self._offline_mode = True
            self._offline_timestamp = time.time()

        context.metadata["offline_mode"] = True
        context.metadata["offline_reason"] = "system_forced_degradation"

        # 2. 尝试使用离线 fallback action
        if self._offline_fallback_action:
            try:
                planning_result = PlanningResult(
                    action=self._offline_fallback_action,
                    next_state=None,
                    reasoning="System forced offline mode: using offline fallback",
                    metadata={"offline_mode": True, "forced": True}
                )

                self._execute_action(context, planning_result)

                context.metadata["stop_reason"] = "offline_fallback_applied"
                logger.info("Offline fallback action executed successfully")
                return True

            except Exception as e:
                logger.error(f"Offline fallback action failed: {e}", exc_info=True)

        # 3. 如果没有离线 action 或执行失败，返回固定消息
        context.memory.set("_offline_message", self._offline_fallback_message)
        context.add_step(
            action=None,
            action_inputs={},
            action_outputs={"message": self._offline_fallback_message},
            next_state=context.state,
            reasoning="System forced offline mode: using fixed message",
            metadata={"offline_mode": True, "forced": True}
        )

        context.metadata["stop_reason"] = "offline_message_applied"
        logger.info("Offline fallback message applied")
        return True

    def _is_in_offline_mode(self) -> bool:
        """
        检查是否处于离线模式。
        
        ✅ 关键修正：添加冷却时间，防止"永久变砖"陷阱。
        
        Returns:
            True if in offline mode, False otherwise
        """
        if not self._offline_mode:
            return False

        # 检查冷却时间（60秒后自动尝试恢复）
        if time.time() - self._offline_timestamp > 60.0:
            logger.info("Offline cooldown expired (60s). Attempting to recover.")
            self.reset_health_metrics()
            return False

        return True

    def _exit_offline_mode(self) -> None:
        """退出离线模式（用于测试或手动恢复）。"""
        self._offline_mode = False
        logger.info("Exited offline mode")

    def get_status(self, context: RunContext) -> Dict[str, Any]:
        """
        Get current status of agent.
        
        Args:
            context: Current run context
            
        Returns:
            Status dictionary
        """
        return {
            "run_id": context.run_id,
            "current_state": context.state.name,
            "step_count": context.get_step_count(),
            "elapsed_time": context.get_elapsed_time(),
            "memory_keys": context.memory.keys(),
            "stop_reason": context.metadata.get("stop_reason"),
            "is_stopped": self._should_stop(context)
        }

    # ============ P1-8 Phase 1: 健康检查和监控方法 ============

    def get_health_status(self) -> Dict[str, Any]:
        """
        获取 Agent 的健康状态（用于监控和告警）。
        
        Returns:
            健康状态字典
        """
        with self._retry_lock:
            total_global_retries = sum(self._global_retry_count.values())

            return {
                "offline_mode": self._offline_mode,
                "offline_timestamp": self._offline_timestamp,
                "cooldown_remaining": max(0,
                                          60.0 - (time.time() - self._offline_timestamp)) if self._offline_mode else 0,
                "fallback_depth": self._fallback_depth,
                "fallback_depth_limit": self._fallback_depth_limit,
                "total_global_retries": total_global_retries,
                "global_retry_limit": self._global_retry_limit,
                "global_retry_breakdown": dict(self._global_retry_count),
                "failure_window_size": len(self._failure_window),
                "recent_failure_rate": self._calculate_failure_rate(),
                "fallback_stack": list(self._fallback_stack),
                "is_healthy": self._is_healthy()
            }

    def _calculate_failure_rate(self) -> float:
        """
        计算最近的失败率（失败次数/秒）。
        
        Returns:
            失败率
        """
        if len(self._failure_window) < 2:
            return 0.0

        time_span = self._failure_window[-1] - self._failure_window[0]
        if time_span == 0:
            return 0.0

        return len(self._failure_window) / time_span

    def _is_healthy(self) -> bool:
        """
        判断 Agent 是否健康。
        
        ✅ 关键修正：考虑离线模式的冷却时间。
        
        Returns:
            True if healthy, False otherwise
        """
        # 检查离线模式（考虑冷却时间）
        if self._is_in_offline_mode():
            return False

        # 检查 fallback 深度
        if self._fallback_depth > self._fallback_depth_limit * 0.5:
            return False

        # 检查全局重试
        total_retries = sum(self._global_retry_count.values())
        if total_retries > self._global_retry_limit * 0.5:
            return False

        # 检查失败率
        if self._calculate_failure_rate() > 2.0:  # 每秒超过 2 次失败
            return False

        return True

    def reset_health_metrics(self) -> None:
        """
        重置健康指标（用于测试或手动恢复）。
        
        ✅ 关键修正：重置离线模式，允许系统恢复。
        """
        with self._retry_lock:
            self._global_retry_count.clear()
            self._failure_window.clear()
            self._fallback_depth = 0
            self._fallback_stack.clear()
            self._fallback_history.clear()
            self._offline_mode = False
            self._offline_timestamp = 0.0

            logger.info("Health metrics reset")

    # ============ Multi-Agent Support Methods (Minimal Changes) ============

    def set_display_name(self, display_name: str) -> None:
        """
        Set mutable display/routing name without changing governance identity.

        Args:
            display_name: Name used by orchestrator routing/mailbox paths
        """
        self.name = display_name

    def receive_input(self, user_input: str) -> None:
        """
        Receive user input (for multi-agent scenarios).
        
        Args:
            user_input: User input text
        """
        self._input_queue.append(user_input)

        # Mark as active for event-driven scheduling
        if self.orchestrator and hasattr(self, 'name'):
            self.orchestrator.mark_active(self.name)

    def send_message(
            self,
            recipient: str,
            content: Dict[str, Any],
            message_type: str = "default"
    ) -> bool:
        """
        Send a message to another agent.
        
        Args:
            recipient: Name of receiving agent
            content: Message content
            message_type: Type of message
            
        Returns:
            True if message was sent successfully
        """
        if not self.orchestrator:
            return False

        return self.orchestrator.send_message(
            sender=self.name if hasattr(self, 'name') else "unknown",
            recipient=recipient,
            content=content,
            message_type=message_type
        )

    def broadcast_message(self, content: Dict[str, Any]) -> int:
        """
        Broadcast a message to all agents.
        
        Args:
            content: Message content
            
        Returns:
            Number of agents that received the message
        """
        if not self.orchestrator:
            return 0

        return self.orchestrator.broadcast_message(
            sender=self.name if hasattr(self, 'name') else "unknown",
            content=content
        )

    def receive_messages(self) -> List[Any]:
        """
        Receive all pending messages from mailbox.
        
        Returns:
            List of messages
        """
        if not self.orchestrator or not self.mailbox_enabled:
            return []

        messages = self.orchestrator.get_messages(
            self.name if hasattr(self, 'name') else "unknown"
        )
        self._mailbox.extend(messages)
        return messages

    def run_step(
            self,
            memory: Optional[Memory] = None,
            context: Optional[RunContext] = None
    ) -> Optional[RunContext]:
        """
        Execute a single step (for multi-agent scheduling).
        
        This allows orchestrator to control execution
        by calling this method one step at a time.
        
        Args:
            memory: Optional memory (uses pending input if provided)
            context: Optional existing context (creates new if None)
            
        Returns:
            Updated RunContext, or None if execution stopped
        """
        # Initialize or use existing context
        if context is None:
            if self._current_context is None:
                # Create new context only if we don't have one
                context = RunContext(
                    initial_state=self.initial_state,
                    state=self.initial_state,
                    memory=memory or Memory()
                )
                self._current_context = context
            else:
                # Use existing context to preserve history
                context = self._current_context

        # Process pending input from queue (to prevent overwriting)
        if self._input_queue:
            context.memory["user_input"] = self._input_queue.popleft()

        # Process messages from mailbox
        self.process_messages(context)

        # Execute one planning-execution cycle
        try:
            # Check step limit
            if context.get_step_count() >= self.max_steps:
                context.metadata["stop_reason"] = "max_steps_reached"
                return context

            # Plan next action
            planning_result = self._plan_next_action(context)

            # Check if done
            if planning_result.is_done():
                context.state = planning_result.next_state or context.state
                context.metadata["stop_reason"] = "planner_done"
                # Clear context when task is complete
                if planning_result.is_done():
                    self._current_context = None
                # Mark as inactive for event-driven scheduling
                if self.orchestrator and hasattr(self, 'name'):
                    self.orchestrator.mark_inactive(self.name)
                return context

            # Execute action
            self._execute_action(context, planning_result)

            # Check if should stop
            if self._should_stop(context):
                # Mark as inactive for event-driven scheduling
                if self.orchestrator and hasattr(self, 'name'):
                    self.orchestrator.mark_inactive(self.name)

            # Check if yielding for retry (don't mark as inactive)
            if context.metadata.get("stop_reason") == "yielding_for_retry":
                # Agent is sleeping, don't mark as inactive
                # It will be woken up by scheduler when delay expires
                return context

            return context

        except Exception as e:
            # Try to recover
            if self.recovery_strategy and self._try_recover(e, context):
                return context
            else:
                # Recovery failed
                context.metadata["stop_reason"] = f"unrecoverable_error: {str(e)}"
                context.metadata["error"] = str(e)
                # Mark as inactive for event-driven scheduling
                if self.orchestrator and hasattr(self, 'name'):
                    self.orchestrator.mark_inactive(self.name)
                return context

    def process_messages(self, context: RunContext) -> None:
        """
        Process messages from mailbox and update memory.
        
        Args:
            context: Current run context
        """
        if not self.mailbox_enabled or not self._mailbox:
            return

        # Process all pending messages
        for message in self._mailbox:
            # Update memory with message content
            if isinstance(message, dict) and "content" in message:
                context.memory.update(message["content"])
            else:
                context.memory.update(message)

        # Clear mailbox after processing
        self._mailbox.clear()
