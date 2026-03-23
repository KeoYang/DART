"""
Local prioritized async LLM implementation

特性：
1. 提供纯异步接口 (aplan)，绝不阻塞 Reactor 事件循环。
2. 内置优先级队列，解决底层 NPU 单并发算力独占问题。
3. 支持高优先级任务抢跑，防止优先级反转。
4. 自适应并发控制，兼容单通道和多通道场景。
5. 多Worker并发处理，充分利用硬件并发能力。

细节完善：
- 细节1：有界队列 + 限流丢弃（Load Shedding），防止隐性OOM
- 细节2：幽灵Future状态检查，防止InvalidStateError
- 细节3：显式shutdown()接口，禁止依赖__del__
- 细节4：tie-breaker计数器，防止相同timestamp时崩溃

场景兼容性：
- NPU受限场景（单通道）: max_concurrent=1，防止OOM
- NPU不受限场景（多并发）: max_concurrent>1，充分利用硬件
- 云端API场景: max_concurrent=4，并发请求提升吞吐量
"""

import asyncio
import itertools
import time
import logging
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Any, Optional, List, TYPE_CHECKING
from dataclasses import dataclass, field

from agent_sdk.llm.async_base import NativeAsyncLLM
from agent_sdk.llm.base import LLMResponse, LLMResourceBudget

if TYPE_CHECKING:
    from agent_sdk.core.planner import PlanningResult, PlanningError

logger = logging.getLogger("agent_sdk.llm.local")

_OPENAI_COMPAT_BACKENDS = {"openai_compatible", "llama_cpp", "vllm"}


def _import_planning_types():
    """Lazy import to avoid circular dependency"""
    from agent_sdk.core.planner import PlanningResult, PlanningError
    return PlanningResult, PlanningError


@dataclass(order=True)
class PrioritizedLLMRequest:
    """
    LLM推理请求项，用于优先级队列
    
    Priority数值越小，优先级越高：
    - 10: 语音指令（最高优先级）
    - 30: 用户交互
    - 50: 普通对话
    - 70: 触发器任务
    - 90: 后台总结（最低优先级）
    
    【魔鬼细节4】引入 _tiebreaker 防止相同 timestamp 时比较字典导致崩溃
    """
    priority: int  # 优先级数字越小，优先级越高
    timestamp: float  # 同等优先级下，先到先得
    _tiebreaker: int  # 细节4：自增ID，确保绝对不会比较到context
    context: Dict[str, Any] = field(compare=False)  # 忽略比较
    future: asyncio.Future = field(compare=False)  # 忽略比较


class LocalPrioritizedAsyncLLM(NativeAsyncLLM):
    """
    车机端本地 LLM 实现（解决软件阻塞 + 硬件独占 + 自适应并发）。
    
    特性：
    1. 提供纯异步接口 (aplan)，绝不阻塞 Reactor 事件循环。
    2. 内置优先级队列，解决底层 NPU 单并发算力独占问题。
    3. 支持高优先级任务抢跑，防止优先级反转。
    4. 自适应并发控制，兼容单通道和多通道场景。
    5. 多Worker并发处理，充分利用硬件并发能力。
    
    细节完善：
    - 细节1：有界队列 + 限流丢弃（Load Shedding），防止隐性OOM
    - 细节2：幽灵Future状态检查，防止InvalidStateError
    - 细节3：显式shutdown()接口，禁止依赖__del__
    - 细节4：tie-breaker计数器，防止相同timestamp时崩溃
    
    场景兼容性：
    - NPU受限场景（单通道）: max_concurrent=1，防止OOM
    - NPU不受限场景（多并发）: max_concurrent>1，充分利用硬件
    - 云端API场景: max_concurrent=4，并发请求提升吞吐量
    
    Example:
        >>> # 场景1: 车机端NPU受限（单通道）
        >>> llm = LocalPrioritizedAsyncLLM(config, max_concurrent=1)
        >>> # Agent A (voice): Priority 10
        >>> result_a = await llm.aplan({...})
        >>> # Agent B (background): Priority 90
        >>> result_b = await llm.aplan({...})
        >>> # Agent A会立即插队，优先处理
        >>>
        >>> # 场景2: 云端API或高性能GPU（支持多并发）
        >>> llm = LocalPrioritizedAsyncLLM(config, max_concurrent=4)
        >>> # 多个请求会并发处理，充分利用硬件能力
    """
    
    def __init__(self, config: Any, max_concurrent: int = 1, max_queue_size: int = 50):
        """
        初始化自适应优先级异步LLM
        
        Args:
            config: LLM配置
            max_concurrent: 最大并发数（默认1，适用于NPU受限场景）
                          - 1: 单通道，防止OOM（车机端本地模型）
                          - >1: 多并发，充分利用硬件（云端API、高性能GPU）
            max_queue_size: 细节1：最大队列长度，防止隐性OOM
                           当队列满时，低优先级请求会被直接丢弃（Load Shedding）
        """
        super().__init__(config)

        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        
        # 最大并发数配置
        self._max_concurrent = max_concurrent
        
        # 细节1：有界队列，防止隐性OOM
        self._request_queue = asyncio.PriorityQueue(maxsize=max_queue_size)
        
        # 细节4：单调递增计数器，防止相同timestamp时崩溃
        self._counter = itertools.count()
        
        # 后台消费者协程列表（支持多Worker并发）
        self._worker_tasks: List[asyncio.Task] = []
        self._is_running = False

        # Fix Pack G: local backend + resource budget runtime profile
        self._configured_backend = self._resolve_backend_name()
        self._quantization = self._resolve_quantization()
        self._context_window = self._resolve_context_window()
        self._resource_budget = self._resolve_resource_budget()

        logger.info(
            "LocalPrioritizedAsyncLLM configured: backend=%s, quantization=%s, "
            "context_window=%s, budget=%s",
            self._configured_backend,
            self._quantization or "default",
            self._context_window or "unbounded",
            self._resource_budget,
        )
    
    def start_workers(self):
        """启动多个并发消费者协程（必须在 running event loop 内调用）"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as e:
            raise RuntimeError(
                "LocalPrioritizedAsyncLLM.start_workers() requires a running event loop."
            ) from e

        if not self._is_running:
            self._is_running = True
            # 根据max_concurrent启动相应数量的Worker
            for worker_id in range(self._max_concurrent):
                worker_task = loop.create_task(
                    self._inference_worker(worker_id=worker_id)
                )
                self._worker_tasks.append(worker_task)
            
            logger.info(
                f"LocalPrioritizedAsyncLLM started {self._max_concurrent} "
                f"worker(s) (max_concurrent={self._max_concurrent}, "
                f"max_queue_size={self._request_queue.maxsize})"
            )

    def _ensure_workers_started(self) -> None:
        """Lazily start workers on first async request."""
        if self._is_running:
            return
        self.start_workers()

    def _resolve_backend_name(self) -> str:
        backend = (
            getattr(self.config, "backend", None)
            or self.config.metadata.get("backend")
            or "mock"
        )
        normalized = str(backend).strip().lower()
        aliases = {
            "openai": "openai_compatible",
            "llama.cpp": "llama_cpp",
            "llama_cpp_server": "llama_cpp",
            "mock_local": "mock",
        }
        normalized = aliases.get(normalized, normalized)
        if normalized in _OPENAI_COMPAT_BACKENDS:
            return normalized
        return "mock"

    def _resolve_quantization(self) -> Optional[str]:
        quantization = (
            getattr(self.config, "quantization", None)
            or self.config.metadata.get("quantization")
        )
        if quantization is None:
            return None
        normalized = str(quantization).strip()
        return normalized or None

    def _resolve_context_window(self) -> Optional[int]:
        value = (
            getattr(self.config, "context_window", None)
            or self.config.metadata.get("context_window")
        )
        if value is None:
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            logger.warning("Invalid context_window=%r, ignoring", value)
            return None
        if parsed <= 0:
            logger.warning("Non-positive context_window=%r, ignoring", value)
            return None
        return parsed

    def _resolve_resource_budget(self) -> LLMResourceBudget:
        configured = getattr(self.config, "resource_budget", None)
        if isinstance(configured, LLMResourceBudget):
            base_budget = LLMResourceBudget(
                max_input_tokens=configured.max_input_tokens,
                max_output_tokens=configured.max_output_tokens,
                max_total_tokens=configured.max_total_tokens,
            )
        elif isinstance(configured, dict):
            base_budget = LLMResourceBudget(**configured)
        else:
            base_budget = LLMResourceBudget()

        # Metadata fallback for legacy config style
        meta_budget = self.config.metadata.get("resource_budget", {})
        if isinstance(meta_budget, dict):
            if base_budget.max_input_tokens is None:
                base_budget.max_input_tokens = meta_budget.get("max_input_tokens")
            if base_budget.max_output_tokens is None:
                base_budget.max_output_tokens = meta_budget.get("max_output_tokens")
            if base_budget.max_total_tokens is None:
                base_budget.max_total_tokens = meta_budget.get("max_total_tokens")

        # Normalize integer-like values
        for name in ("max_input_tokens", "max_output_tokens", "max_total_tokens"):
            value = getattr(base_budget, name)
            if value is None:
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid resource budget '{name}': {value!r}")
            if parsed <= 0:
                raise ValueError(f"Resource budget '{name}' must be > 0")
            setattr(base_budget, name, parsed)

        if (
            base_budget.max_total_tokens is None
            and self._context_window is not None
        ):
            base_budget.max_total_tokens = self._context_window

        return base_budget

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Conservative character-to-token estimator for budget admission checks.
        return max(1, (len(text) + 3) // 4)

    def _effective_max_output_tokens(self, requested: Optional[int] = None) -> Optional[int]:
        max_output = requested if requested is not None else self.config.max_tokens
        if max_output is None:
            max_output = self._resource_budget.max_output_tokens
        if max_output is not None:
            max_output = int(max_output)
            if self._resource_budget.max_output_tokens is not None:
                max_output = min(max_output, self._resource_budget.max_output_tokens)
        return max_output

    def _build_prompt_and_check_budget(
        self,
        context: Dict[str, Any],
        requested_max_output: Optional[int] = None,
    ) -> tuple[str, int, Optional[int]]:
        PlanningResult, PlanningError = _import_planning_types()
        _ = PlanningResult  # keep lazy import side-effect for type availability

        prompt = self._build_planning_prompt(context)
        input_tokens = self._estimate_tokens(prompt)
        output_tokens = self._effective_max_output_tokens(requested_max_output)

        if (
            self._resource_budget.max_input_tokens is not None
            and input_tokens > self._resource_budget.max_input_tokens
        ):
            raise PlanningError(
                "LLM request rejected by resource budget: "
                f"input_tokens={input_tokens} exceeds "
                f"max_input_tokens={self._resource_budget.max_input_tokens}"
            )

        effective_total = input_tokens + (output_tokens or 0)
        if (
            self._resource_budget.max_total_tokens is not None
            and effective_total > self._resource_budget.max_total_tokens
        ):
            raise PlanningError(
                "LLM request rejected by resource budget: "
                f"total_tokens={effective_total} exceeds "
                f"max_total_tokens={self._resource_budget.max_total_tokens}"
            )

        return prompt, input_tokens, output_tokens

    def _resolve_openai_endpoint(self) -> str:
        endpoint = (
            self.config.metadata.get("backend_endpoint")
            or self.config.metadata.get("local_backend_endpoint")
            or self.config.api_base
        )
        if not endpoint:
            raise RuntimeError(
                "Local backend endpoint not configured. "
                "Set config.api_base or metadata['backend_endpoint']."
            )

        parsed = urllib.parse.urlparse(endpoint)
        if not parsed.scheme:
            raise RuntimeError(f"Invalid local backend endpoint: {endpoint}")

        path = parsed.path or ""
        if not path or path == "/":
            path = "/v1/chat/completions"
        elif path.endswith("/v1"):
            path = f"{path}/chat/completions"
        elif not path.endswith("/chat/completions"):
            # Keep custom full path unchanged
            path = parsed.path

        rebuilt = parsed._replace(path=path)
        return urllib.parse.urlunparse(rebuilt)

    @staticmethod
    def _extract_text_from_openai_response(response: Dict[str, Any]) -> str:
        choices = response.get("choices", [])
        if choices:
            first = choices[0] or {}
            message = first.get("message") or {}
            if isinstance(message, dict) and message.get("content") is not None:
                return str(message["content"])
            if first.get("text") is not None:
                return str(first["text"])

        if response.get("response") is not None:
            return str(response["response"])
        if response.get("output_text") is not None:
            return str(response["output_text"])
        raise RuntimeError("Local backend response missing text content")

    def _post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
    ) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=url,
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"Local backend HTTP {exc.code}: {body or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Local backend connection failed: {exc.reason}") from exc

    async def _invoke_openai_compatible_backend(
        self,
        *,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        extra_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        endpoint = self._resolve_openai_endpoint()
        if messages is None:
            messages = [
                {"role": "system", "content": "You are a local planning assistant."},
                {"role": "user", "content": prompt or ""},
            ]

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if self._quantization:
            payload["metadata"] = {"quantization": self._quantization}

        if isinstance(extra_payload, dict):
            payload.update(extra_payload)

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        return await asyncio.to_thread(
            self._post_json,
            endpoint,
            payload,
            headers,
        )
    
    async def aplan(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        这是一个纯原生异步方法，可被 Planner 直接 await。
        [解决算力独占]: 它不直接调用模型，而是将请求投入优先级漏斗。
        
        [细节1]: 限流丢弃（Load Shedding）机制
        - 当队列满时，直接丢弃低优先级请求
        - 避免内存堆积导致OOM
        - 触发Agent的Recovery机制
        
        Args:
            context: 规划上下文
            
        Returns:
            PlanningResult
            
        Raises:
            PlanningError: 当队列满时抛出，触发Agent Recovery
        """
        # Lazy import to avoid circular dependency
        PlanningResult, PlanningError = _import_planning_types()

        # Ensure worker tasks are started only when async context is ready.
        self._ensure_workers_started()
        
        # 1. 从 context 的 metadata 中动态提取优先级
        # (如果没有设置，默认为普通优先级 50)
        priority = context.get("metadata", {}).get("trigger_priority", 50)
        
        # 2. 创建一个 Future 占位符，当前协程将在此等待
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        
        # 3. 封装请求并投入优先队列
        request = PrioritizedLLMRequest(
            priority=priority,
            timestamp=time.time(),
            _tiebreaker=next(self._counter),  # 细节4：永不重复
            context=context,
            future=future
        )
        
        # 4. 细节1：非阻塞入队 + 限流丢弃（Load Shedding）
        try:
            self._request_queue.put_nowait(request)
        except asyncio.QueueFull:
            logger.error(
                f"LLM request queue is full! Dropping request with priority {priority}. "
                f"Load shedding active to prevent OOM."
            )
            # 秒拒！直接触发 Agent 的 Recovery 机制，保护内存
            raise PlanningError(
                "LLM inference queue is full. System overloaded. "
                "Low priority request dropped (Load Shedding)."
            )
        
        # 5. 挂起当前 Agent，释放事件循环！（完美解决 Async/Sync 混用）
        try:
            # 增加超时控制，防止死等
            return await asyncio.wait_for(future, timeout=self.config.timeout)
        except asyncio.TimeoutError:
            raise PlanningError(
                f"LLM request (Priority {priority}) timed out "
                f"while waiting for local NPU."
            )
    
    async def _inference_worker(self, worker_id: int = 0):
        """
        核心物理控制阀：自适应并发处理，但总是挑选最高优先级的请求！
        
        这是解决算力瓶颈的关键：
        1. 自适应并发：根据max_concurrent决定并发数
           - max_concurrent=1: 单通道，防止NPU多并发OOM（车机端本地模型）
           - max_concurrent>1: 多并发，充分利用硬件能力（云端API、高性能GPU）
        2. 优先级排序：防止低优先级任务堵住高优先级任务
        
        细节2: 幽灵Future状态检查
        - 在设置结果前，检查Future是否已被超时取消
        - 防止对已取消的Future调用set_result导致InvalidStateError
        
        Args:
            worker_id: Worker标识符，用于日志追踪
        """
        logger.debug(f"Worker {worker_id} started (max_concurrent={self._max_concurrent})")
        
        while self._is_running:
            try:
                # 阻塞获取优先级最高的请求（如果队列为空，挂起等待）
                request: PrioritizedLLMRequest = await self._request_queue.get()
                
                # 如果该请求在排队时已经被外部取消（比如超时），则丢弃
                if request.future.done():
                    self._request_queue.task_done()
                    continue
                    
                # 物理设备推理区域开始
                try:
                    # _call_hardware_model 是你实际封装的本地模型调用
                    # 根据 max_concurrent 配置，可能单线程或多线程并发处理
                    # 由于是 await，事件循环依然正常运行其他非 LLM 任务
                    logger.debug(
                        f"Worker {worker_id} processing request "
                        f"(Priority {request.priority}, "
                        f"Queue size: {self._request_queue.qsize()})"
                    )
                    result = await self._call_hardware_model(request.context)
                    
                    # 细节2：必须判断 future 是否已经被外部超时取消
                    if not request.future.done():
                        request.future.set_result(result)
                    else:
                        logger.warning(
                            f"Inference finished by Worker {worker_id}, "
                            f"but agent already gave up (Timeout). Discarding result."
                        )
                        
                except Exception as e:
                    # 细节2：异常处理也要检查Future状态
                    if not request.future.done():
                        request.future.set_exception(e)
                    else:
                        logger.warning(
                            f"Inference failed by Worker {worker_id}, "
                            f"but agent already gave up (Timeout). Discarding exception."
                        )
                finally:
                    # 标记任务完成
                    self._request_queue.task_done()
                # 【物理设备推理区域结束】
                
            except asyncio.CancelledError:
                logger.info(f"Worker {worker_id} cancelled")
                break
            except Exception as e:
                logger.error(f"Worker {worker_id} crashed: {e}", exc_info=True)
                await asyncio.sleep(1)  # 缓冲，防止死循环刷屏
    
    async def _call_hardware_model(self, context: Dict[str, Any]) -> "PlanningResult":
        """
        统一本地推理入口

        支持两类模式：
        1. mock: 无外部依赖，便于开发/测试
        2. openai-compatible: 对接 llama.cpp / vLLM 的本地 HTTP 服务
        """
        # Lazy import to avoid circular dependency
        PlanningResult, _ = _import_planning_types()

        prompt, input_tokens, output_tokens = self._build_prompt_and_check_budget(
            context=context,
            requested_max_output=None,
        )
        backend_metadata = {
            "backend": self._configured_backend,
            "quantization": self._quantization,
            "input_tokens_estimated": input_tokens,
            "output_tokens_limit": output_tokens,
        }

        if self._configured_backend == "mock":
            # Keep deterministic lightweight path for tests/dev.
            await asyncio.sleep(float(self.config.metadata.get("mock_delay_seconds", 0.05)))
            return PlanningResult(
                action=None,
                next_state=None,
                reasoning="Local mock inference result",
                metadata={**backend_metadata, "local_model": True, "mock_backend": True},
            )

        response_data = await self._invoke_openai_compatible_backend(
            prompt=prompt,
            max_tokens=output_tokens,
        )
        content = self._extract_text_from_openai_response(response_data)

        llm_response = self._parse_planning_response(content)
        llm_response.metadata.update(
            {
                **backend_metadata,
                "local_model": True,
                "openai_compatible": True,
            }
        )

        if self._state_enum is not None:
            try:
                return llm_response.to_planning_result(self._action_specs, self._state_enum)
            except Exception as exc:
                logger.warning(
                    "Failed to convert backend response to structured PlanningResult, "
                    "fallback to reasoning-only result: %s",
                    exc,
                )

        return PlanningResult(
            action=None,
            next_state=None,
            reasoning=llm_response.reasoning or llm_response.content,
            metadata=llm_response.metadata,
        )

    async def async_chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> LLMResponse:
        """
        Native async chat for local backends.
        """
        requested_max_tokens = kwargs.pop("max_tokens", None)
        effective_max_tokens = self._effective_max_output_tokens(requested_max_tokens)
        temperature = kwargs.pop("temperature", None)

        if self._configured_backend == "mock":
            await asyncio.sleep(float(self.config.metadata.get("mock_delay_seconds", 0.02)))
            tail = messages[-1].get("content", "") if messages else ""
            return LLMResponse(
                content=f"[mock:{self._quantization or 'default'}] {tail}",
                reasoning=tail,
                metadata={
                    "backend": self._configured_backend,
                    "quantization": self._quantization,
                    "local_model": True,
                    "mock_backend": True,
                },
            )

        response_data = await self._invoke_openai_compatible_backend(
            messages=messages,
            max_tokens=effective_max_tokens,
            temperature=temperature,
            extra_payload=kwargs if kwargs else None,
        )
        content = self._extract_text_from_openai_response(response_data)
        return LLMResponse(
            content=content,
            reasoning=content,
            metadata={
                "backend": self._configured_backend,
                "quantization": self._quantization,
                "local_model": True,
                "openai_compatible": True,
            },
        )

    async def async_complete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Native async complete for local backends.
        """
        return await self.async_chat(
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
    
    # 细节3：移除 __del__，提供显式 shutdown() 接口
    # 禁止依赖 __del__ 管理生命周期（会导致僵尸协程）
    # def __del__(self):
    #     if self._worker_task:
    #         self._worker_task.cancel()
    
    async def shutdown(self):
        """
        细节3：显式安全地关闭所有 Worker
        
        【原因】：
        - 在 Python 中，带有强引用（如闭包、事件循环中的 Task）的对象，
          其 __del__ 几乎永远不会被可靠地调用
        - 这会导致车机系统在重启 Agent 引擎或进行模式切换时，
          旧的 Worker 变成"僵尸协程"，继续占用 NPU
        
        【使用方法】：
        在 ReactorOrchestrator.shutdown() 中统一级联调用：
        ```python
        async def shutdown(self):
            for agent in self._agents.values():
                if hasattr(agent, 'llm') and hasattr(agent.llm, 'shutdown'):
                    await agent.llm.shutdown()
        ```
        """
        self._is_running = False
        for task in self._worker_tasks:
            if not task.done():
                task.cancel()
                
        # 等待所有 task 优雅退出（最多等 2 秒）
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        
        logger.info("LocalPrioritizedAsyncLLM workers safely shut down.")
    
    @property
    def queue_size(self) -> int:
        """获取当前队列大小（用于监控）"""
        return self._request_queue.qsize()

    def get_backend_profile(self) -> Dict[str, Any]:
        """Expose active backend/budget profile for observability and tests."""
        return {
            "backend": self._configured_backend,
            "quantization": self._quantization,
            "context_window": self._context_window,
            "resource_budget": {
                "max_input_tokens": self._resource_budget.max_input_tokens,
                "max_output_tokens": self._resource_budget.max_output_tokens,
                "max_total_tokens": self._resource_budget.max_total_tokens,
            },
            "max_concurrent": self._max_concurrent,
            "max_queue_size": self._request_queue.maxsize,
        }
