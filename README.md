# DART — Deterministic Agent Runtime with Transition-guards

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-FSM%20%2B%20LLM-2D6A4F)
![Runtime](https://img.shields.io/badge/Runtime-Deterministic--First-0A7EA4)
![Scenario](https://img.shields.io/badge/Focus-Cloud%20%2B%20Edge-6C757D)
![](pictures/archtecture.jpg)

`DART` 是Python实现。  
它面向云-边协同与车载等实时场景，核心目标是把“能跑”提升为“可控、可审计、可治理、可工业落地”。

---

## 目录

- [为什么是 DART](#为什么是-dart)
- [云边定位](#云边定位)
- [核心能力](#核心能力)
- [架构概览](#架构概览)
- [安装与依赖](#安装与依赖)
- [快速开始](#快速开始)
- [异步用法](#异步用法)
- [模块地图](#模块地图)
- [生产落地建议](#生产落地建议)
- [已知边界](#已知边界)
- [License](#license)

---

## 为什么是 DART

很多 Agent 框架能快速出结果，但在工业系统里常见问题是：

- 决策过程不可控（LLM 直接驱动执行）
- 状态迁移不可验证（容易出现非法跳转）
- 资源与故障治理薄弱（超时、熔断、配额缺口）
- 多 Agent 协作缺乏统一契约（消息/共享状态易污染）

DART 的设计选择是：

- **LLM 负责建议**，但不直接拥有执行权
- **FSM/Guard/Contract 负责授权与校验**
- **执行链统一准入**（governance admission）
- **资源分层适配**（云端追求吞吐，边缘强调确定性与降级可控）

---

## 云边定位

DART **不局限于边缘设备**。  
它的统一框架面向三种部署形态：

- **Cloud**：高并发/高吞吐/复杂推理编排
- **Edge**：低时延/高可靠/有界资源与安全守卫
- **Cloud-Edge Hybrid**：云端生成策略，边缘执行确定性闭环

也因此，边缘能力不是“场景限制”，而是 DART 的差异化优势：  
在资源富集环境可扩展，在资源受限环境仍可稳定运行。

---

## 核心能力

### 1) Deterministic-First 决策闭环

- `PlannerEngine` 先走 `DeterministicRouter`，再调用 LLM。
- `TransitionGuard` 强约束状态跳转，阻断非法转移。
- `PlannerDecisionContract` 在启动期完成动作/状态绑定与规则预校验。

### 2) 统一治理准入（Execution Admission）

- `ResourceGovernor` 统一抽象，`ResourceManagerGovernor` 提供落地实现。
- 执行前统一 `admit()`；异步执行链通过 `acquire()` 获取并发令牌。
- `ResourceManager` 支持 Agent 级线程/内存/速率配额（Token Bucket）。

### 3) 同步/异步双执行链

- `Executor`（同步）与 `AsyncExecutor`（异步）统一输出 `ActionExecutionResult`。
- 支持 `CancellationToken` 协作式取消与超时控制。
- 工具结果协议标准化：`OK / ERROR / INTERACTION_REQUIRED`。

### 4) 人机协同与安全守卫

- HITL 支持：`INTERACTION_REQUIRED` + fallback（skip/default/voice/custom）。
- `DrivingContextGuard` 基于驾驶风险等级和防抖机制进行打断控制。
- 运行时内置 offline fallback 降级能力。

### 5) 可观测性与回放

- `EventBus`：有界队列 + 后台异步分发。
- `HistoryManager`：后台线程批量持久化，减少主链路 IO 干扰。
- `MetricsRegistry` + `PrometheusExporter`：轻量指标与 Prometheus 暴露。

### 6) 多 Agent 协同

- `AgentOrchestrator`：注册、调度、消息分发、共享内存。
- `SharedMemory`：写时深冻结 + 只读零拷贝，降低并发污染风险。
- `HandoffCoordinator` / `IntentRegistry` / `RouterAgent`：跨 Agent 意图路由。
- `ReactorOrchestrator`：触发器驱动调度（条件/地理围栏/意图/依赖/云端触发）。

---

## 架构概览

```mermaid
flowchart LR
    U["User Input / Events"] --> A["DART Agent Runtime"]
    A --> P["Planner Engine"]
    P --> R["Deterministic Router"]
    P --> L["LLM (Sync/Async)"]
    R --> G["Transition Guard (FSM)"]
    L --> G
    G --> X["Executor / AsyncExecutor"]
    X --> T["Tools"]
    X --> Q["Governance + Resource Manager"]
    X --> C["RunContext + Memory"]
    C --> A
    C --> O["Agent Output & Side Effects"]

    C -. async events .-> E["EventBus"]
    E --> M["Metrics / Prometheus"]
    E --> H["History (SQLite)"]

    D["Cloud-Edge Deployment"] --- L
    D --- Q
```

---

## 安装与依赖

> 当前仓库未提供 `pyproject.toml/setup.py`，推荐源码方式接入。

### 1) Python 版本

- 推荐：`Python 3.10+`
- 兼容基线：`Python 3.9+`

### 2) 源码方式使用

```bash
# 假设当前目录是 agent_sdk 的父目录（该目录下包含 agent_sdk/）
export PYTHONPATH=$(pwd)
python -c "import agent_sdk; print(agent_sdk.__version__)"
```

### 3) 可选依赖

| 依赖 | 用途 | 缺失时行为 |
|---|---|---|
| `aiohttp` | `PrometheusExporter` HTTP 暴露 | 框架可导入，但 exporter 不可用 |
| `psutil` | 资源监控精细指标 | 自动降级为基础指标模式 |
| `openai` | `OpenAIAsyncLLM` 与部分 builtin tool 能力 | 对应模块不可用 |
| `requests` / `duckduckgo_async_search` | 高德工具链网络能力 | 仅影响相关 builtin tools |

---

## 快速开始

下面是一个最小同步示例（包含：状态机、工具、Mock LLM、执行闭环）。

```python
from agent_sdk import Agent, AgentState, TransitionGuard, ToolRegistry, SimpleTool, ToolConfig
from agent_sdk.llm import MockLLM, LLMConfig


class DemoState(AgentState):
    IDLE = "IDLE"
    DONE = "DONE"


def echo_reply(memory):
    return {"reply": f"收到：{memory.get('user_input', '')}"}


registry = ToolRegistry()
registry.register_tool(
    SimpleTool(
        ToolConfig(
            name="echo_reply",
            description="回显用户输入",
            required_inputs={},
            outputs={"reply": str},
        ),
        handler=echo_reply,
    )
)

llm = MockLLM(
    config=LLMConfig(model="mock"),
    predefined_responses={
        "IDLE": {
            "action_name": "echo_reply",
            "action_inputs": {},
            "next_state": "DONE",
            "reasoning": "demo flow",
        }
    },
)

guard = TransitionGuard(
    {
        DemoState.IDLE: [DemoState.DONE],
        DemoState.DONE: [DemoState.DONE],
    }
)

agent = Agent(
    initial_state=DemoState.IDLE,
    llm=llm,
    transition_guard=guard,
    tool_registry=registry,
    max_steps=5,
)

context = agent.run("导航去北京大学")
print(context.state.name)            # DONE
print(context.memory.get("reply"))   # 收到：导航去北京大学

agent.shutdown()
```

---

## 异步用法

框架提供原生异步入口 `run_async()`，可直接接入异步事件循环。

```python
import asyncio
from agent_sdk import Agent, AgentState, TransitionGuard, ToolRegistry, SimpleTool, ToolConfig
from agent_sdk.llm import MockLLM, LLMConfig


class DemoState(AgentState):
    IDLE = "IDLE"
    DONE = "DONE"


def echo_reply(memory):
    return {"reply": f"收到：{memory.get('user_input', '')}"}


registry = ToolRegistry()
registry.register_tool(
    SimpleTool(
        ToolConfig(name="echo_reply", description="回显", required_inputs={}, outputs={"reply": str}),
        handler=echo_reply,
    )
)

llm = MockLLM(
    LLMConfig(model="mock"),
    predefined_responses={"IDLE": {"action_name": "echo_reply", "next_state": "DONE"}},
)

guard = TransitionGuard({DemoState.IDLE: [DemoState.DONE], DemoState.DONE: [DemoState.DONE]})
agent = Agent(initial_state=DemoState.IDLE, llm=llm, transition_guard=guard, tool_registry=registry)


async def main():
    ctx = await agent.run_async("你好")
    print(ctx.state.name, ctx.memory.get("reply"))
    agent.shutdown()


asyncio.run(main())
```

---

## 模块地图

| 层 | 关键文件 | 说明 |
|---|---|---|
| 决策层 | `core/planner.py`, `core/decision_contract.py`, `core/transition.py` | 决策编排、规则路由、状态合法性 |
| 执行层 | `core/executor.py`, `core/async_executor.py`, `tools/registry.py` | 工具执行、超时取消、结果标准化 |
| 治理层 | `core/governance.py`, `runtime/resource_manager.py`, `core/circuit_breaker.py` | 执行准入、配额隔离、熔断保护 |
| 运行时 | `runtime/agent.py`, `runtime/context.py`, `runtime/recovery.py` | 主循环、上下文、恢复与降级 |
| 协同层 | `runtime/orchestrator.py`, `runtime/reactor_orchestrator.py`, `core/handoff.py` | 多 Agent 编排、消息、handoff |
| 观测层 | `core/event_bus.py`, `core/history_manager.py`, `core/metrics.py`, `core/prometheus_exporter.py` | 事件、历史、指标导出 |
| 存储层 | `core/storage/base_sqlite_store.py` | WAL、读写分离、缓存、防抖写入 |
| LLM 层 | `llm/base.py`, `llm/async_base.py`, `llm/local_prioritized.py`, `llm/openai_async.py` | LLM 抽象与异步实现 |

---

## 生产落地建议

- 用 `TransitionGuard + DeterministicRouter` 先收紧可执行空间，再逐步放开 LLM 自由度。
- 用 `ResourceManager` 为每个 Agent 分配独立配额，避免抢占与资源雪崩。
- 把 `INTERACTION_REQUIRED` 当作标准断点信号，显式建模 HITL 状态。
- 默认开启事件和历史记录，保证问题可复盘、可审计。

---

## 已知边界

- 暂未提供标准打包元数据（`pyproject.toml/setup.py`）。
- 可选能力依赖第三方库，建议按场景拆分依赖清单（核心/观测/LLM/地图工具）。
