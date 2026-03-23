#!/usr/bin/env python3
"""
超级导航智能体（navigate_agent.py）

基于 agent_sdk 构建，支持以下导航场景：
  场景一：直接目的地导航（导航去成都体育馆）
  场景二：模糊地名解析导航（导航去成都最直的地方）
  场景三：活动场景导航（带小孩去徒步你准备下）
  场景四：多目的地导航（我先去附近吃个饭再去成都图书馆最后回一品CG小区）

核心设计：
  - 每步由规划器基于当前状态 + 内存，从合法的候选动作里动态选择
  - SOP 快路径（DeterministicRouter）：无需 LLM 即可完成固定流程
  - LLM 负责：意图解析、多目的地提取、模糊地名标准化、导航摘要生成
  - 全流程 JSONL 日志落盘，便于调试与回放

用法示例：
  python navigate_agent.py \\
      --gaode-api-key YOUR_GAODE_KEY \\
      --llm-api-key YOUR_LLM_KEY \\
      --llm-base-url https://api.openai.com/v1 \\
      --llm-model-name gpt-4o \\
      --query "我先去附近吃个饭再去成都图书馆最后回一品CG小区"
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from agent_sdk.core.action import Action, ActionExecutionResult, InteractionFallback
from agent_sdk.core.completeness import (
    CompletenessLevel,
    CompletenessReport,
    StateBasedCompletenessEvaluator,
)
from agent_sdk.core.decision_contract import PlannerDecisionContract
from agent_sdk.core.memory import Memory
from agent_sdk.core.planner import DeterministicRouter, DeterministicRule, PlannerEngine, PlanningResult
from agent_sdk.core.state import AgentState
from agent_sdk.core.transition import TransitionGuard
from agent_sdk.llm.base import BaseLLM, LLMConfig, LLMResponse
from agent_sdk.policy.fallback import RetryWithBackoffFallback
from agent_sdk.policy.stop_condition import (
    CompositeStopCondition,
    MaxStepsStopCondition,
    StateBasedStopCondition,
)
from agent_sdk.runtime.agent import Agent
from agent_sdk.runtime.context import RunContext
from agent_sdk.runtime.recovery import CompositeRecovery, RecoveryStrategy, RetryRecovery
from agent_sdk.tools.base import SimpleTool, ToolConfig
from agent_sdk.tools.builtin.gaode_api import (
    AliasConfirmTool,
    GaodeGeocodeTool,
    GaodePOISearchTool,
    GaodeRoutePlanTool,
    GetCityAdCodeTool,
    GetCityCodeTool,
    GetWeatherTool,
)
from agent_sdk.tools.registry import ToolRegistry
from agent_sdk.utils.logger import get_logger, setup_logger

# ---------------------------------------------------------------------------
# 常量与默认值
# ---------------------------------------------------------------------------

# 使用框架提供的 AgentSDKLogger，通过 get_logger() 获取已配置的 logger 实例。
# 在 main() 中调用 setup_logger() 完成文件 handler / 轮转 / 敏感数据脱敏等配置后，
# 此处的 LOGGER 即自动共享同一配置（单例）。
LOGGER = get_logger("examples.navigate_agent")

DEFAULT_CITY = "成都"
DEFAULT_ORIGIN = "104.066301,30.572961"   # 成都市中心
POI_RETRY_BUDGET = 2

KNOWN_CITIES = [
    "北京", "上海", "广州", "深圳", "天津", "重庆", "成都",
    "武汉", "南京", "杭州", "西安", "长沙", "郑州", "济南",
    "合肥", "福州", "南昌", "太原", "贵阳", "昆明", "乌鲁木齐",
    "兰州", "西宁", "银川", "呼和浩特", "哈尔滨", "长春", "沈阳"
]

# ---------------------------------------------------------------------------
# 辅助工具函数
# ---------------------------------------------------------------------------


def _to_jsonable(value: Any) -> Any:
    """将任意值转换为可 JSON 序列化的类型。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    return repr(value)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _format_distance(distance_m: int) -> str:
    if distance_m >= 1000:
        return f"{distance_m / 1000:.1f}km"
    return f"{distance_m}m"


def _format_duration(duration_s: int) -> str:
    minutes = max(1, round(duration_s / 60))
    if minutes >= 60:
        h, m = divmod(minutes, 60)
        return f"{h}小时{m}分钟" if m else f"{h}小时"
    return f"{minutes}分钟"


def _guess_city(text: str, default_city: str) -> str:
    for city in KNOWN_CITIES:
        if city in text:
            return city
    return default_city


def _clean_stop_query(text: str) -> str:
    """移除干扰词，获取干净的搜索关键词。"""
    cleaned = text.strip()
    noise_tokens = [
        "导航", "请", "帮我", "你准备下", "我想", "我要", "一下", "一下吧",
        "麻烦你", "安排下", "去", "到", "回",
    ]
    for token in noise_tokens:
        cleaned = cleaned.replace(token, " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_noise_stop(query: str) -> bool:
    q = query.strip()
    if not q or len(q) <= 1:
        return True
    noise_words = {"我", "我们", "好的", "好", "行", "可以", "嗯", "啊", "吧"}
    return q in noise_words


def _needs_standard_name(query: str) -> bool:
    """启发式判断是否需要别名标准化。"""
    # 明确的近场搜索不需要标准化
    if any(t in query for t in ("附近", "旁边")) and any(
        t in query for t in ("吃", "饭", "餐", "美食", "咖啡", "超市")
    ):
        return False
    # 模糊表达需要标准化
    ambiguous = ["最", "最好", "最直", "最火", "网红", "露营", "徒步", "打卡", "热门"]
    return any(t in query for t in ambiguous)


def _infer_activity_type(query: str) -> str:
    """Infer stop activity type for optional weather checks."""
    leisure_tokens = ("徒步", "露营", "爬山", "登山", "郊游", "野餐", "公园", "骑行")
    if any(token in query for token in leisure_tokens):
        return "leisure"
    return "normal"


def _is_skip_refinement(raw: str) -> bool:
    value = (raw or "").strip().lower()
    return value in {"", "跳过", "skip", "pass"}


def _normalize_alias_output(value: Any) -> List[str]:
    """将别名工具的各种返回格式统一为 List[str]"""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, dict):
        names = value.get("standard_name")
        if isinstance(names, list):
            return [str(x).strip() for x in names if str(x).strip()]
        if isinstance(names, str) and names.strip():
            return [names.strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _fallback_parse_trip(user_input: str, default_city: str) -> Dict[str, Any]:
    """规则兜底：当 LLM 解析失败时，用正则提取多目的地。"""
    target_city = _guess_city(user_input, default_city)
    normalized = user_input.replace("，", ",").replace("。", ",")
    # 分隔多个目的地的连接词
    normalized = re.sub(
        r"先去|先到|然后去|然后到|再去|再到|最后去|最后到|最后回|再回|回到|回|接着去|接着到",
        "|",
        normalized,
    )
    raw_parts = [p.strip(" ,|") for p in normalized.split("|") if p.strip(" ,|")]
    if not raw_parts:
        raw_parts = [user_input]

    stops: List[Dict[str, Any]] = []
    for part in raw_parts:
        query = _clean_stop_query(part)
        if _is_noise_stop(query):
            continue
        # 识别"附近吃饭"意图
        if "吃" in query and "饭" in query and "附近" not in query:
            query = "附近吃饭"
        stops.append({
            "query": query,
            "need_standard_name": _needs_standard_name(query),
            "activity_type": _infer_activity_type(query),
        })

    if not stops:
        q = _clean_stop_query(user_input) or f"{default_city}热门目的地"
        stops = [{
            "query": q,
            "need_standard_name": _needs_standard_name(q),
            "activity_type": _infer_activity_type(q),
        }]

    return {
        "target_city": target_city,
        "stops": stops,
        "analysis_reason": "fallback_heuristic",
    }


# ---------------------------------------------------------------------------
# 结构化导航事件日志（基于 AgentSDKLogger 框架）
# ---------------------------------------------------------------------------
# 以下两个模块级函数替代原先的 StepTraceLogger 自制类，直接复用框架提供的
# AgentSDKLogger（单例）。框架负责：
#   - 文件写入 + 自动日志轮转（RotatingFileHandler）
#   - 敏感字段脱敏（api_key / token 等）
#   - 控制台 / 文件双输出
# 每条导航事件以 JSON 字符串形式通过 LOGGER.info() 落盘，保持结构化可解析性。
# ---------------------------------------------------------------------------


def _log_nav_event(event: str, payload: Dict[str, Any]) -> None:
    """将一次导航事件序列化为 JSON 并通过框架 logger 记录。

    输出格式（日志文件中每行）：
      <timestamp> - examples.navigate_agent - INFO - {"timestamp":..., "event":..., "payload":...}
    """
    record = {
        "timestamp": datetime.now().isoformat(),
        "event": event,
        "payload": _to_jsonable(payload),
    }
    LOGGER.info(json.dumps(record, ensure_ascii=False))


def _flush_nav_steps(context: RunContext, last_step_ref: Dict[str, int]) -> None:
    """将 context.execution_history 中尚未记录的新步骤通过框架 logger 写出。

    Args:
        context:       当前 RunContext，含 execution_history
        last_step_ref: 单元素 dict {"n": <上次已记录的最大 step_number>}，
                       用于在无实例状态下跨调用维护计数器。
    """
    for step in context.execution_history:
        if step.step_number <= last_step_ref["n"]:
            continue
        _log_nav_event(
            "step",
            {
                "run_id": context.run_id,
                "step_number": step.step_number,
                "previous_state": step.previous_state.name,
                "next_state": step.next_state.name,
                "action": step.action.spec.name if step.action else None,
                "action_inputs": step.action_inputs,
                "action_outputs": step.action_outputs,
                "reasoning": step.reasoning,
                "metadata": step.metadata,
                "memory_snapshot": step.memory_snapshot,
            },
        )
        last_step_ref["n"] = step.step_number


# ---------------------------------------------------------------------------
# LLM JSON 客户端（OpenAI 兼容）
# ---------------------------------------------------------------------------


class LLMJSONClient:
    """轻量级 OpenAI 兼容 LLM 调用封装，输出 JSON / 文本。"""

    def __init__(self, api_key: str, base_url: str, model_name: str, timeout: int = 45):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("缺少依赖 'openai'，请先安装：pip install openai") from exc

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self._model_name = model_name

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        text = (text or "").strip()
        if not text:
            return None
        # 优先尝试 ```json ... ``` 代码块
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            try:
                return json.loads(fenced.group(1))
            except json.JSONDecodeError:
                pass
        # 其次尝试裸 {...}
        braced = re.search(r"(\{.*\})", text, re.DOTALL)
        if braced:
            try:
                return json.loads(braced.group(1))
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _is_network_exception(exc: Exception) -> bool:
        if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            return True
        error_name = exc.__class__.__name__.lower()
        return any(token in error_name for token in ("timeout", "connection", "network"))

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 800,
    ) -> Optional[Dict[str, Any]]:
        try:
            resp = self._client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=max_tokens,
            )
            return self._extract_json(resp.choices[0].message.content or "")
        except Exception as exc:
            if self._is_network_exception(exc):
                raise LLMNetworkError(f"LLM JSON 网络异常: {exc}") from exc
            LOGGER.warning("LLM JSON 调用失败: %s", exc)
            return None

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 600,
    ) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            if self._is_network_exception(exc):
                raise LLMNetworkError(f"LLM Text 网络异常: {exc}") from exc
            LOGGER.warning("LLM 文本调用失败: %s", exc)
            return ""


class LLMNetworkError(RuntimeError):
    """Transient LLM network/timeout error for planner fallback classification."""


# ---------------------------------------------------------------------------
# 导航 FSM 状态定义
# ---------------------------------------------------------------------------


class NavState(AgentState):
    """导航 Agent 的有限状态机状态。"""

    IDLE = "idle"                              # 初始/等待
    UNDERSTOOD = "understood"                  # 意图解析完成
    CITY_CODE_READY = "city_code_ready"        # 城市编码就绪
    STOP_READY = "stop_ready"                  # 当前站点加载完成
    STANDARDIZED = "standardized"             # 模糊地名标准化完成
    POI_SEARCHED = "poi_searched"             # POI 搜索完成
    WEATHER_CHECKED = "weather_checked"        # 休闲场景天气检查完成
    WAITING_QUERY_REFINEMENT = "waiting_query_refinement"  # POI无结果后等待用户改写关键词
    WAITING_POI_SELECTION = "waiting_poi_selection"  # 等待用户选择 POI
    POI_SELECTED = "poi_selected"             # 用户选择 POI 完成
    ROUTES_PLANNED = "routes_planned"         # 路线规划完成
    WAITING_ROUTE_SELECTION = "waiting_route_selection"  # 等待用户选择路线
    ROUTE_SELECTED = "route_selected"         # 用户选择路线完成
    DONE = "done"                              # 任务完成


# ---------------------------------------------------------------------------
# 动态 LLM 规划器
# ---------------------------------------------------------------------------


@dataclass
class _PlannerDecision:
    action_name: Optional[str]
    next_state: str
    reasoning: str
    is_done: bool = False


class SuperNavPlannerLLM(BaseLLM):
    """
    超级导航规划器：每步由 LLM 从候选动作中动态选择，并提供规则兜底。

    设计要点：
      - _derive_candidate_actions: 根据当前状态 + 内存确定候选动作集合（约束LLM决策范围）
      - _decide_with_llm: 将候选动作 + 内存摘要交给LLM，让LLM从中选择
      - _fallback_decision: 当LLM决策失败时，规则引擎兜底
    """

    def __init__(
        self,
        config: LLMConfig,
        llm_client: LLMJSONClient,
        input_resolvers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
    ):
        super().__init__(config)
        self._llm_client = llm_client
        self._input_resolvers = input_resolvers

    # ------------------------------------------------------------------
    # BaseLLM接口实现（plan是核心入口）
    # ------------------------------------------------------------------

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        raise NotImplementedError(
            "SuperNavPlannerLLM 不支持直接调用 chat()，请通过 plan(context) 使用。"
        )

    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        raise NotImplementedError(
            "SuperNavPlannerLLM 不支持直接调用 complete()，请通过 plan(context) 使用。"
        )

    def plan(self, context: Dict[str, Any]) -> PlanningResult:
        decision = self._decide_with_llm(context)
        if decision is None:
            LOGGER.info("[Planner] LLM 决策失败，使用规则兜底")
            decision = self._fallback_decision(context)

        # 统一在 plan() 中校验动作合法性，保持 _to_planning_result 职责单一（仅做结构转换）
        if decision.action_name and not decision.is_done:
            available = [a.get("name") for a in context.get("available_actions", []) if a.get("name")]
            candidates = context.get("candidate_actions")
            if not isinstance(candidates, list):
                state = context.get("current_state", "")
                memory = context.get("memory", {})
                candidates = self._derive_candidate_actions(state, memory, available)
                context["candidate_actions"] = candidates
            action_invalid = (
                decision.action_name not in available
                or (candidates and decision.action_name not in candidates)
            )
            if action_invalid:
                LOGGER.warning("[Planner] action=%s 不合法，触发兜底", decision.action_name)
                decision = self._fallback_decision(context)

        return self._to_planning_result(decision, context)

    # ------------------------------------------------------------------
    # 候选动作推导
    # ------------------------------------------------------------------

    def _derive_candidate_actions(
        self,
        state: str,
        memory: Dict[str, Any],
        available_actions: List[str],
    ) -> List[str]:
        """
        根据当前状态 + 内存，推导出合理的候选动作集合。
        这一步将 LLM 决策空间收窄到 1-3 个候选，减少幻觉风险。
        """
        has_more_stops = bool(memory.get("has_more_stops"))
        has_poi_candidates = bool(memory.get("poi_candidates"))
        need_standard = bool(memory.get("current_stop_need_standard"))
        is_standardized = bool(memory.get("current_stop_standardized"))
        has_route_candidates = bool(memory.get("route_candidates"))
        poi_retry_count = _safe_int(memory.get("poi_retry_count", 0), 0)
        activity_type = memory.get("current_stop_activity_type", "normal")
        weather_checked = bool(memory.get("weather_checked"))

        state_map: Dict[str, List[str]] = {
            "IDLE": ["analyze_navigation_query"],
            "UNDERSTOOD": ["get_city_code"],
            "CITY_CODE_READY": ["prepare_next_stop"],
            "STANDARDIZED": ["search_stop_poi"],
            "WEATHER_CHECKED": ["request_poi_selection"],
            "WAITING_QUERY_REFINEMENT": ["apply_query_refinement"],
            "WAITING_POI_SELECTION": ["apply_poi_selection"],
            "WAITING_ROUTE_SELECTION": ["apply_route_selection"],
            "ROUTE_SELECTED": ["render_navigation_reply"],
            "DONE": [],
        }

        if state in state_map:
            candidates = state_map[state]
        elif state == "STOP_READY":
            if need_standard and not is_standardized:
                candidates = ["standardize_stop_alias", "search_stop_poi"]
            else:
                candidates = ["search_stop_poi"]
        elif state == "POI_SEARCHED":
            if has_poi_candidates:
                if activity_type == "leisure" and not weather_checked:
                    candidates = ["check_weather_for_stop"]
                else:
                    candidates = ["request_poi_selection"]
            elif poi_retry_count >= POI_RETRY_BUDGET:
                candidates = ["request_query_refinement"]
            elif need_standard and not is_standardized:
                candidates = ["standardize_stop_alias"]
            else:
                # 搜索无结果但仍在预算内 → 重搜
                candidates = ["search_stop_poi"]
        elif state == "POI_SELECTED":
            candidates = ["prepare_next_stop"] if has_more_stops else ["plan_route_candidates"]
        elif state == "ROUTES_PLANNED":
            candidates = ["request_route_selection"] if has_route_candidates else ["plan_route_candidates"]
        else:
            candidates = []

        available_set = set(available_actions)
        return [c for c in candidates if c in available_set]

    # ------------------------------------------------------------------
    # LLM 决策
    # ------------------------------------------------------------------

    def _decide_with_llm(self, context: Dict[str, Any]) -> Optional[_PlannerDecision]:
        state = context.get("current_state", "")
        valid_next_states = context.get("valid_next_states", [])
        available_actions = [a.get("name") for a in context.get("available_actions", []) if a.get("name")]
        memory = context.get("memory", {})

        if state == "DONE":
            return _PlannerDecision(None, "DONE", "任务已完成", is_done=True)

        candidate_actions = self._derive_candidate_actions(state, memory, available_actions)
        # 存入 context，供 _to_planning_result 使用
        context["candidate_actions"] = candidate_actions

        # 精简内存摘要（避免 prompt 过长）
        memory_focus = {
            "user_input": memory.get("user_input"),
            "target_city": memory.get("target_city"),
            "city_code": memory.get("city_code"),
            "city_adcode": memory.get("city_adcode"),
            "stop_index": memory.get("stop_index", 0),
            "total_stops": len(memory.get("stop_queries", [])),
            "current_stop_query": memory.get("current_stop_query"),
            "current_stop_activity_type": memory.get("current_stop_activity_type", "normal"),
            "current_stop_need_standard": memory.get("current_stop_need_standard"),
            "current_stop_standardized": memory.get("current_stop_standardized"),
            "current_stop_alias_candidates": memory.get("current_stop_alias_candidates", []),
            "has_poi_candidates": bool(memory.get("poi_candidates")),
            "poi_count": memory.get("poi_count", 0),
            "poi_retry_count": memory.get("poi_retry_count", 0),
            "weather_checked": bool(memory.get("weather_checked")),
            "weather_warning": memory.get("weather_warning", ""),
            "user_refined_query": memory.get("user_refined_query", ""),
            "has_more_stops": memory.get("has_more_stops"),
            "selected_stops_count": len(memory.get("selected_stops", [])),
            "has_route_candidates": bool(memory.get("route_candidates")),
        }

        # 从 PlannerEngine 注入的完整性报告中提取关键信息
        # 格式：{"level": "sufficient|partial|empty", "missing_keys": [...], ...}
        completeness_raw = context.get("completeness")
        completeness_hint: Optional[Dict[str, Any]] = None
        if completeness_raw and isinstance(completeness_raw, dict):
            c_level = completeness_raw.get("level", "")
            c_missing = completeness_raw.get("missing_keys", [])
            if c_level and c_level != "sufficient":
                # 只有当数据不完整时，才在 prompt 中强调缺失字段
                completeness_hint = {
                    "level": c_level,
                    "missing_keys": c_missing,
                    "instruction": (
                        f"⚠️ 当前内存完整性：{c_level.upper()}，"
                        f"缺失字段：{c_missing}。"
                        "请优先选择能填充这些缺失字段的动作。"
                    ),
                }

        planner_prompt = {
            "role": "你是导航 Agent 的动态规划器，根据当前状态+内存，从候选动作中选一个最合理的下一步。",
            "rules": [
                "只能从 candidate_actions 中选 action_name，不能输出候选集以外的动作。",
                "next_state 必须从 valid_next_states 中选。",
                "state=STOP_READY 且 need_standard=true 且 not standardized → 优先 standardize_stop_alias。",
                "state=POI_SEARCHED 且 has_poi_candidates=false → 若未标准化则 standardize_stop_alias，否则 search_stop_poi。",
                f"state=POI_SEARCHED 且 has_poi_candidates=false 且 poi_retry_count>={POI_RETRY_BUDGET} → request_query_refinement。",
                "state=POI_SEARCHED 且 has_poi_candidates=true 且 current_stop_activity_type=leisure 且 weather_checked=false → check_weather_for_stop。",
                "state=WEATHER_CHECKED → request_poi_selection。",
                "state=WAITING_QUERY_REFINEMENT → apply_query_refinement。",
                "state=POI_SELECTED 且 has_more_stops=true → prepare_next_stop。",
                "state=POI_SELECTED 且 has_more_stops=false → plan_route_candidates。",
                "state=DONE → is_done=true, action_name=null。",
                "若 completeness.level=partial/empty，优先选择能填补 missing_keys 的动作。",
                "必须输出合法 JSON。",
            ],
            "context": {
                "state": state,
                "valid_next_states": valid_next_states,
                "candidate_actions": candidate_actions,
                "memory_focus": memory_focus,
                # completeness_hint 仅在 PARTIAL/EMPTY 时出现，避免 prompt 冗余
                **({"completeness": completeness_hint} if completeness_hint else {}),
            },
            "output_schema": {
                "action_name": "string|null",
                "next_state": "string",
                "reasoning": "string",
                "is_done": "boolean",
            },
        }

        parsed = self._llm_client.complete_json(
            system_prompt="你是严格的流程规划器，必须输出合法 JSON，不能输出任何额外内容。",
            user_prompt=json.dumps(planner_prompt, ensure_ascii=False),
            max_tokens=400,
        )
        if not parsed:
            return None

        action_name = parsed.get("action_name")
        if isinstance(action_name, str):
            action_name = action_name.strip() or None

        next_state = str(parsed.get("next_state") or "").strip()
        reasoning = str(parsed.get("reasoning") or "llm_planner")
        is_done = bool(parsed.get("is_done", False))

        # 安全校验：动作必须在候选集内
        if action_name and candidate_actions and action_name not in candidate_actions:
            LOGGER.warning("[Planner] LLM 选择了候选集外的动作: %s，触发兜底", action_name)
            return None

        if not next_state:
            return None

        return _PlannerDecision(
            action_name=action_name,
            next_state=next_state,
            reasoning=reasoning,
            is_done=is_done,
        )

    # ------------------------------------------------------------------
    # 规则兜底
    # ------------------------------------------------------------------

    def _fallback_decision(self, context: Dict[str, Any]) -> _PlannerDecision:
        state = context.get("current_state", "")
        memory = context.get("memory", {})

        need_standard = memory.get("current_stop_need_standard", False)
        is_standardized = memory.get("current_stop_standardized", False)
        has_poi = bool(memory.get("poi_candidates"))
        has_more = memory.get("has_more_stops", False)
        has_routes = bool(memory.get("route_candidates"))
        weather_checked = bool(memory.get("weather_checked"))
        activity_type = memory.get("current_stop_activity_type", "normal")
        poi_retry_count = _safe_int(memory.get("poi_retry_count", 0), 0)

        fb_map = {
            "IDLE": _PlannerDecision("analyze_navigation_query", "UNDERSTOOD", "fallback: 解析用户意图"),
            "UNDERSTOOD": _PlannerDecision("get_city_code", "CITY_CODE_READY", "fallback: 获取城市编码"),
            "CITY_CODE_READY": _PlannerDecision("prepare_next_stop", "STOP_READY", "fallback: 加载下一站点"),
            "STANDARDIZED": _PlannerDecision("search_stop_poi", "POI_SEARCHED", "fallback: 搜索标准化后的 POI"),
            "WEATHER_CHECKED": _PlannerDecision("request_poi_selection", "WAITING_POI_SELECTION", "fallback: 天气检查后请求 POI 选择"),
            "WAITING_POI_SELECTION": _PlannerDecision("apply_poi_selection", "POI_SELECTED", "fallback: 应用 POI 选择"),
            "WAITING_ROUTE_SELECTION": _PlannerDecision("apply_route_selection", "ROUTE_SELECTED", "fallback: 应用路线选择"),
            "ROUTE_SELECTED": _PlannerDecision("render_navigation_reply", "DONE", "fallback: 渲染导航结果"),
        }

        if state in fb_map:
            return fb_map[state]

        if state == "STOP_READY":
            if need_standard and not is_standardized:
                return _PlannerDecision("standardize_stop_alias", "STANDARDIZED", "fallback: 标准化别名")
            return _PlannerDecision("search_stop_poi", "POI_SEARCHED", "fallback: 搜索 POI")

        if state == "POI_SEARCHED":
            if not has_poi:
                if poi_retry_count >= POI_RETRY_BUDGET:
                    return _PlannerDecision(
                        "request_query_refinement",
                        "WAITING_QUERY_REFINEMENT",
                        "fallback: 超过重试预算，进入关键词改写",
                    )
                if need_standard and not is_standardized:
                    return _PlannerDecision("standardize_stop_alias", "STANDARDIZED", "fallback: 搜索无结果→标准化")
                return _PlannerDecision("search_stop_poi", "POI_SEARCHED", "fallback: 重试搜索")
            if activity_type == "leisure" and not weather_checked:
                return _PlannerDecision("check_weather_for_stop", "WEATHER_CHECKED", "fallback: 休闲场景先检查天气")
            return _PlannerDecision("request_poi_selection", "WAITING_POI_SELECTION", "fallback: 请求 POI 选择")

        if state == "POI_SELECTED":
            if has_more:
                return _PlannerDecision("prepare_next_stop", "STOP_READY", "fallback: 继续下一站")
            return _PlannerDecision("plan_route_candidates", "ROUTES_PLANNED", "fallback: 规划路线")

        if state == "WAITING_QUERY_REFINEMENT":
            refined_query = str(memory.get("user_refined_query", "")).strip()
            if not _is_skip_refinement(refined_query):
                return _PlannerDecision("apply_query_refinement", "POI_SEARCHED", "fallback: 应用改写关键词并重搜")

            stop_index = _safe_int(memory.get("stop_index", 0), 0)
            stop_queries = memory.get("stop_queries", []) or []
            next_index = stop_index + 1
            has_remaining = next_index < len(stop_queries)
            if has_remaining:
                return _PlannerDecision("apply_query_refinement", "STOP_READY", "fallback: 跳过当前站点并继续下一站")
            if memory.get("selected_stops"):
                return _PlannerDecision("apply_query_refinement", "ROUTES_PLANNED", "fallback: 跳过当前站点并规划路线")
            return _PlannerDecision("apply_query_refinement", "DONE", "fallback: 无可导航站点，结束")

        if state == "ROUTES_PLANNED":
            return _PlannerDecision("request_route_selection", "WAITING_ROUTE_SELECTION", "fallback: 请求路线选择")

        return _PlannerDecision(None, "DONE", "fallback: 完成", is_done=True)

    # ------------------------------------------------------------------
    # 将决策转换为 PlanningResult
    # ------------------------------------------------------------------

    def _to_planning_result(self, decision: _PlannerDecision, context: Dict[str, Any]) -> PlanningResult:
        valid_next_states = context.get("valid_next_states", [])
        available_action_names = [a.get("name") for a in context.get("available_actions", []) if a.get("name")]
        memory = context.get("memory", {})
        state = context.get("current_state", "")
        candidate_actions = context.get("candidate_actions")
        if not isinstance(candidate_actions, list):
            candidate_actions = self._derive_candidate_actions(state, memory, available_action_names)

        # 确保 next_state 合法
        next_state_name = decision.next_state
        if next_state_name not in valid_next_states:
            next_state_name = valid_next_states[0] if valid_next_states else next_state_name

        if decision.is_done:
            return PlanningResult(
                action=None,
                next_state=(
                    self._state_enum[next_state_name]
                    if self._state_enum and next_state_name in self._state_enum.__members__
                    else None
                ),
                reasoning=decision.reasoning,
                metadata={"planner": "super_nav_llm", "is_done": True},
            )

        action_name = decision.action_name
        # 注意：action 合法性已在 plan() 中校验完毕，此处仅做结构转换
        if not action_name:
            return PlanningResult(
                action=None,
                next_state=(
                    self._state_enum[next_state_name]
                    if self._state_enum and next_state_name in self._state_enum.__members__
                    else None
                ),
                reasoning=decision.reasoning,
                metadata={"planner": "super_nav_llm", "no_action": True},
            )

        spec = self._action_specs.get(action_name)
        if spec is None:
            raise ValueError(f"[Planner] 未知动作: {action_name}")

        resolver = self._input_resolvers.get(action_name)
        action_inputs = resolver(memory) if resolver else {}

        return PlanningResult(
            action=Action(spec=spec, inputs=action_inputs),
            next_state=(
                self._state_enum[next_state_name]
                if self._state_enum and next_state_name in self._state_enum.__members__
                else None
            ),
            reasoning=decision.reasoning,
            metadata={
                "planner": "super_nav_llm",
                "action": action_name,
                "next_state": next_state_name,
                "candidate_actions": candidate_actions,
            },
        )


class ValueSemanticCompletenessEvaluator:
    """
    Wrap a base StateBasedCompletenessEvaluator with value-level semantic checks.
    """

    def __init__(
        self,
        base: StateBasedCompletenessEvaluator,
        validators: Dict[AgentState, Dict[str, Callable[[Any], bool]]],
    ):
        self._base = base
        self._validators = validators

    def evaluate(self, state: AgentState, memory: Dict[str, Any]) -> CompletenessReport:
        report = self._base.evaluate(state, memory)
        state_validators = self._validators.get(state, {})
        semantic_failed: List[str] = []
        for key, validator in state_validators.items():
            if key in memory and not validator(memory[key]):
                semantic_failed.append(key)
        if not semantic_failed:
            return report

        missing = list(dict.fromkeys(report.missing_keys + semantic_failed))
        metadata = dict(report.metadata)
        metadata["semantic_invalid_keys"] = semantic_failed
        return CompletenessReport(
            level=CompletenessLevel.PARTIAL,
            missing_keys=missing,
            present_keys=report.present_keys,
            metadata=metadata,
        )

    def get_required_keys(self, state: AgentState) -> Set[str]:
        return self._base.get_required_keys(state)


class NetworkOnlyRetryRecovery(RecoveryStrategy):
    """
    Restrict retries to transient network-like failures and avoid semantic-error retries.
    """

    def __init__(self, max_retries: int = 2, backoff_factor: float = 1.5, base_delay: float = 0.5):
        self._retry = RetryRecovery(
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            base_delay=base_delay,
        )

    @staticmethod
    def _is_retryable_error(error: Exception) -> bool:
        text = str(error).lower()
        retryable_tokens = ("timeout", "timed out", "connection", "network", "temporarily", "503", "502", "429")
        return any(token in text for token in retryable_tokens)

    def can_recover(self, error: Exception, context: RunContext) -> bool:
        return self._is_retryable_error(error) and self._retry.can_recover(error, context)

    def recover(self, error: Exception, context: RunContext) -> Optional[Dict[str, Any]]:
        if not self._is_retryable_error(error):
            return None
        return self._retry.recover(error, context)


# ---------------------------------------------------------------------------
# 核心工具函数（动作实现）
# ---------------------------------------------------------------------------


def _build_analyze_fn(llm_client: LLMJSONClient, default_city_fallback: str):
    """构建「分析用户导航意图」的工具函数，由LLM提取城市和多目的地列表。"""

    def analyze_navigation_query(user_input: str, default_city: str, memory: Dict[str, Any] = None) -> Dict[str, Any]:
        city_hint = default_city or default_city_fallback

        prompt = {
            "query": user_input,
            "default_city": city_hint,
            "task": (
                "解析用户的导航请求，提取目标城市和分段目的地列表（支持多段）。"
                "判断每段是否是模糊描述（如'最直的地方'/'网红徒步'等），若是则 need_standard_name=true。"
            ),
            "rules": [
                "支持多段表达：'先去A再去B最后回C' → stops=[A, B, C]。",
                "不确定城市时使用 default_city。",
                "活动/场景类描述（徒步、露营、打卡）也是有效目的地。",
                "只输出 JSON，不要解释。",
            ],
            "output_schema": {
                "target_city": "string",
                "stops": [{"query": "string", "need_standard_name": "boolean", "activity_type": "normal|leisure"}],
                "analysis_reason": "string",
            },
        }

        parsed = llm_client.complete_json(
            system_prompt="你是中文导航意图解析专家，精通多目的地提取。",
            user_prompt=json.dumps(prompt, ensure_ascii=False),
            max_tokens=600,
        )

        if not parsed:
            LOGGER.info("[analyze] LLM 解析失败，使用规则兜底")
            parsed = _fallback_parse_trip(user_input, city_hint)

        target_city = str(parsed.get("target_city") or _guess_city(user_input, city_hint)).strip() or city_hint
        raw_stops = parsed.get("stops", [])

        stop_queries: List[str] = []
        stop_require_standard: List[bool] = []
        stop_activity_types: List[str] = []
        for item in raw_stops:
            if not isinstance(item, dict):
                continue
            q = _clean_stop_query(str(item.get("query") or "").strip())
            if _is_noise_stop(q):
                continue
            stop_queries.append(q)
            stop_require_standard.append(bool(item.get("need_standard_name", _needs_standard_name(q))))
            activity_type = str(item.get("activity_type") or "").strip().lower()
            if activity_type not in {"normal", "leisure"}:
                activity_type = _infer_activity_type(q)
            stop_activity_types.append(activity_type)

        if not stop_queries:
            LOGGER.info("[analyze] 未提取到有效站点，使用规则兜底")
            fb = _fallback_parse_trip(user_input, city_hint)
            for item in fb.get("stops", []):
                stop_queries.append(item["query"])
                stop_require_standard.append(bool(item.get("need_standard_name", _needs_standard_name(item["query"]))))
                stop_activity_types.append(str(item.get("activity_type") or _infer_activity_type(item["query"])))

        return {
            "target_city": target_city,
            "stop_queries": stop_queries,
            "stop_require_standard": stop_require_standard,
            "stop_activity_types": stop_activity_types,
            "stop_index": 0,
            "has_more_stops": len(stop_queries) > 0,
            "selected_stops": [],
            "analysis_reason": str(parsed.get("analysis_reason") or "llm_parse"),
        }

    return analyze_navigation_query


def _build_standardize_fn(alias_tool: AliasConfirmTool):
    """构建「别名标准化」的工具函数，将模糊地名映射到标准地名候选列表。"""

    def standardize_stop_alias(query: str, memory: Dict[str, Any] = None) -> Dict[str, Any]:
        alias_candidates: List[str] = []
        try:
            raw = alias_tool.execute({"query": query}, memory or {})
            alias_candidates = _normalize_alias_output(raw)
        except Exception as exc:
            LOGGER.warning("[standardize] 别名工具调用失败: %s", exc)

        chosen = alias_candidates[0] if alias_candidates else query
        LOGGER.info("[standardize] query=%r → candidates=%s, chosen=%r", query, alias_candidates, chosen)
        return {
            "current_stop_alias_candidates": alias_candidates,
            "current_stop_search_query": chosen,
            "current_stop_standardized": True,
        }

    return standardize_stop_alias


def _build_search_poi_fn(poi_tool: GaodePOISearchTool, geocode_tool: GaodeGeocodeTool, default_city: str):
    """构建 POI 搜索工具函数，先调用高德 POI，失败则 fallback 到地理编码。"""

    def search_stop_poi(keywords: str, city: str, city_code: str, memory: Dict[str, Any] = None) -> Dict[str, Any]:
        memory = memory or {}
        previous_retry = _safe_int(memory.get("poi_retry_count", 0), 0)
        poi_err = None
        try:
            result = poi_tool.execute(
                {"keywords": keywords, "city": city_code, "city_limit": False, "offset": 10, "page": 1},
                memory,
            )
            candidates = result.get("pois", []) if isinstance(result, dict) else []
            source = "gaode_poi"
        except Exception as exc:
            poi_err = str(exc)
            candidates = []
            source = "none"
            LOGGER.warning("[search_poi] POI 搜索失败: %s", exc)

        # fallback: 地理编码
        if not candidates:
            geo_err = None
            try:
                geo_result = geocode_tool.execute({"address": keywords, "city": city}, memory)
                geo_items = geo_result.get("poi_candidates", []) if isinstance(geo_result, dict) else []
                for idx, item in enumerate(geo_items):
                    candidates.append({
                        "id": f"geo_{idx}",
                        "name": item.get("formatted_address") or f"{keywords}({idx + 1})",
                        "type": "geocode",
                        "address": item.get("formatted_address", ""),
                        "location": item.get("location", ""),
                    })
                source = "gaode_geocode"
            except Exception as exc:
                geo_err = str(exc)
                LOGGER.warning("[search_poi] 地理编码 fallback 也失败: %s", exc)

        LOGGER.info("[search_poi] keywords=%r city_code=%s 结果数=%d source=%s", keywords, city_code, len(candidates), source)
        return {
            "poi_candidates": candidates,
            "poi_count": len(candidates),
            "poi_search_source": source,
            "poi_retry_count": 0 if candidates else previous_retry + 1,
        }

    return search_stop_poi


def _build_check_weather_fn(city_adcode_tool: GetCityAdCodeTool, weather_tool: GetWeatherTool):
    """Build weather-check action for leisure activities."""

    def check_weather_for_stop(
        target_city: str,
        current_stop_query: str,
        current_stop_activity_type: str,
        memory: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        if current_stop_activity_type != "leisure":
            return {
                "weather_checked": True,
                "weather_info": {},
                "weather_warning": "",
                "weather_suitable_for_leisure": True,
            }

        memory = memory or {}
        city_name = target_city or memory.get("target_city") or memory.get("current_city", DEFAULT_CITY)
        adcode = "UNKNOWN"
        try:
            adcode_result = city_adcode_tool.execute({"city_name": city_name}, memory)
            adcode = str(adcode_result.get("city_adcode", "UNKNOWN"))
        except Exception as exc:
            LOGGER.warning("[weather] 获取 adcode 失败: %s", exc)

        weather_info: Dict[str, Any] = {}
        if adcode and adcode != "UNKNOWN":
            try:
                weather_result = weather_tool.execute({"city_adcode": adcode}, memory)
                weather_info = weather_result.get("weatherInfo", {}) if isinstance(weather_result, dict) else {}
            except Exception as exc:
                LOGGER.warning("[weather] 天气查询失败: %s", exc)

        weather_text = str(weather_info.get("weather", ""))
        unsuitable_tokens = ("雨", "雪", "雷", "暴", "冰", "雾")
        suitable = not any(token in weather_text for token in unsuitable_tokens) if weather_text else True
        warning = ""
        if weather_text and not suitable:
            warning = f"当前天气「{weather_text}」，{current_stop_query} 可能不适合户外活动，请谨慎选择。"

        return {
            "city_adcode": adcode,
            "weather_checked": True,
            "weather_info": weather_info,
            "weather_warning": warning,
            "weather_suitable_for_leisure": suitable,
        }

    return check_weather_for_stop


def prepare_next_stop(
    stop_queries: List[str],
    stop_require_standard: List[bool],
    stop_activity_types: List[str],
    stop_index: int,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """加载当前站点信息，清空 POI 候选，为下一轮搜索做准备。"""
    if stop_index < 0:
        stop_index = 0
    if stop_index >= len(stop_queries):
        return {
            "has_more_stops": False,
            "current_stop_query": "",
            "current_stop_need_standard": False,
            "current_stop_standardized": False,
            "current_stop_search_query": "",
            "current_stop_alias_candidates": [],
            "poi_candidates": [],
            "poi_count": 0,
            "poi_retry_count": 0,
            "current_stop_activity_type": "normal",
            "weather_checked": False,
            "weather_info": {},
            "weather_warning": "",
            "weather_suitable_for_leisure": True,
        }
    current_query = str(stop_queries[stop_index]).strip()
    need_standard = (
        bool(stop_require_standard[stop_index])
        if stop_index < len(stop_require_standard)
        else _needs_standard_name(current_query)
    )
    activity_type = (
        str(stop_activity_types[stop_index]).strip().lower()
        if stop_index < len(stop_activity_types)
        else _infer_activity_type(current_query)
    )
    if activity_type not in {"normal", "leisure"}:
        activity_type = _infer_activity_type(current_query)
    return {
        "current_stop_query": current_query,
        "current_stop_need_standard": need_standard,
        "current_stop_standardized": False,
        "current_stop_search_query": current_query,
        "current_stop_activity_type": activity_type,
        "current_stop_alias_candidates": [],
        "poi_candidates": [],
        "poi_count": 0,
        "poi_retry_count": 0,
        "weather_checked": False,
        "weather_info": {},
        "weather_warning": "",
        "weather_suitable_for_leisure": True,
        "has_more_stops": True,
    }


def request_poi_selection(poi_candidates: List[Dict[str, Any]], memory: Dict[str, Any] = None) -> ActionExecutionResult:
    """呈现 POI 候选列表，请求用户选择（HITL）。"""
    if not poi_candidates:
        return ActionExecutionResult.tool_error(
            tool_name="request_poi_selection",
            message="未找到候选 POI，请换个描述再试。",
        )
    options = [
        f"{idx + 1}. {poi.get('name', '未知地点')} | {poi.get('address', '无地址')} | {poi.get('location', '无坐标')}"
        for idx, poi in enumerate(poi_candidates)
    ]
    weather_warning = str((memory or {}).get("weather_warning", "")).strip()
    prompt = "请选择目的地 POI（输入序号）"
    if weather_warning:
        prompt = f"{weather_warning}\n{prompt}"

    return ActionExecutionResult.interaction_required(
        tool_name="request_poi_selection",
        data={"poi_options": options, "poi_candidates": poi_candidates},
        schema={"type": "select_one", "prompt": prompt, "options": options},
        fallback=InteractionFallback(mode="default", default_choice=0),
    )


def request_query_refinement(
    current_stop_query: str,
    poi_retry_count: int,
    memory: Dict[str, Any] = None,
) -> ActionExecutionResult:
    """Ask user to refine query when POI search exhausted retry budget."""
    prompt = (
        f"已搜索 {poi_retry_count} 次，未找到「{current_stop_query}」相关地点。\n"
        "请输入更明确的关键词（如“成都体育馆”），或输入“跳过”。"
    )
    return ActionExecutionResult.interaction_required(
        tool_name="request_query_refinement",
        data={"current_stop_query": current_stop_query, "poi_retry_count": poi_retry_count},
        schema={"type": "text_input", "prompt": prompt},
        fallback=InteractionFallback(
            mode="custom",
            custom_handler=lambda _interaction_data, _memory: {"user_refined_query": "跳过"},
        ),
    )


def apply_query_refinement(
    stop_index: int,
    stop_queries: List[str],
    selected_stops: List[Dict[str, Any]],
    current_stop_query: str,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Apply refined query, or skip current stop and continue routing flow."""
    memory = memory or {}
    refined = str(memory.get("user_refined_query", "")).strip()

    if not _is_skip_refinement(refined):
        new_query = refined or current_stop_query
        return {
            "user_refined_query": "",
            "current_stop_query": new_query,
            "current_stop_search_query": new_query,
            "current_stop_need_standard": _needs_standard_name(new_query),
            "current_stop_standardized": False,
            "poi_candidates": [],
            "poi_count": 0,
            "poi_retry_count": 0,
            "current_stop_skipped": False,
            "weather_checked": False,
            "weather_warning": "",
        }

    next_index = stop_index + 1
    has_more = next_index < len(stop_queries or [])
    payload = {
        "user_refined_query": "",
        "stop_index": next_index,
        "has_more_stops": has_more,
        "current_stop_skipped": True,
        "poi_candidates": [],
        "poi_count": 0,
        "poi_retry_count": 0,
        "weather_checked": False,
        "weather_warning": "",
    }
    if not has_more and not selected_stops:
        payload["navigation_reply"] = "当前请求未找到可用目的地，已结束本次导航。你可以换一个更明确的地点再试。"
    return payload


def apply_query_refinement_to_search(
    stop_index: int,
    stop_queries: List[str],
    selected_stops: List[Dict[str, Any]],
    current_stop_query: str,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Deterministic route: refinement applied, then go back to search lane."""
    return apply_query_refinement(
        stop_index=stop_index,
        stop_queries=stop_queries,
        selected_stops=selected_stops,
        current_stop_query=current_stop_query,
        memory=memory,
    )


def apply_query_refinement_to_next_stop(
    stop_index: int,
    stop_queries: List[str],
    selected_stops: List[Dict[str, Any]],
    current_stop_query: str,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Deterministic route: refinement skipped, then advance to next stop lane."""
    return apply_query_refinement(
        stop_index=stop_index,
        stop_queries=stop_queries,
        selected_stops=selected_stops,
        current_stop_query=current_stop_query,
        memory=memory,
    )


def apply_query_refinement_to_routes(
    stop_index: int,
    stop_queries: List[str],
    selected_stops: List[Dict[str, Any]],
    current_stop_query: str,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Deterministic route: refinement skipped, then go route planning lane."""
    return apply_query_refinement(
        stop_index=stop_index,
        stop_queries=stop_queries,
        selected_stops=selected_stops,
        current_stop_query=current_stop_query,
        memory=memory,
    )


def apply_query_refinement_to_done(
    stop_index: int,
    stop_queries: List[str],
    selected_stops: List[Dict[str, Any]],
    current_stop_query: str,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Deterministic route: refinement skipped and no feasible stop remains."""
    return apply_query_refinement(
        stop_index=stop_index,
        stop_queries=stop_queries,
        selected_stops=selected_stops,
        current_stop_query=current_stop_query,
        memory=memory,
    )


def apply_poi_selection(
    poi_candidates: List[Dict[str, Any]],
    stop_index: int,
    stop_queries: List[str],
    selected_stops: List[Dict[str, Any]],
    current_stop_query: str,
    memory: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """将用户选择的 POI 记录到已选站点列表，推进 stop_index。"""
    if not poi_candidates:
        raise ValueError("没有可选 POI")
    memory = memory or {}
    raw = memory.get("user_selected_poi_index", memory.get("_default_selection", 0))
    idx = _safe_int(raw, 0)
    idx = max(0, min(idx, len(poi_candidates) - 1))

    selected_poi = poi_candidates[idx]
    location = selected_poi.get("location", "")
    if not location:
        # 数据缺失型错误（非网络抖动）：不 raise，而是尝试自动改选有效坐标的 POI
        valid_idx = next(
            (i for i, p in enumerate(poi_candidates) if p.get("location", "")),
            None,
        )
        if valid_idx is not None:
            LOGGER.warning(
                "[apply_poi_selection] POI[%d]「%s」缺少坐标，自动改选 POI[%d]「%s」",
                idx, selected_poi.get("name", ""), valid_idx, poi_candidates[valid_idx].get("name", ""),
            )
            idx = valid_idx
            selected_poi = poi_candidates[valid_idx]
            location = selected_poi.get("location", "")
        else:
            # 所有候选均无坐标：清空候选触发重搜，不 raise（语义收口，避免会话崩溃）
            LOGGER.warning("[apply_poi_selection] 所有候选 POI 均无有效坐标，清空候选触发重搜")
            return {
                "poi_candidates": [],
                "poi_count": 0,
                "poi_retry_count": 0,
                "_poi_all_no_location": True,
            }

    new_stops = list(selected_stops or [])
    new_stops.append({
        "query": current_stop_query,
        "name": selected_poi.get("name", "未知地点"),
        "address": selected_poi.get("address", ""),
        "location": location,
    })

    next_index = stop_index + 1
    has_more = next_index < len(stop_queries)

    return {
        "selected_poi_index": idx,
        "selected_poi": selected_poi,
        "selected_stops": new_stops,
        "stop_index": next_index,
        "has_more_stops": has_more,
        "destination_name": selected_poi.get("name", "未知地点"),
        "destination_location": location,
    }


def _build_plan_route_fn(route_tool: GaodeRoutePlanTool):
    """构建路线规划工具函数，对三种策略（速度/费用/距离）分别规划，返回候选路线列表。"""
    STRATEGY_LABELS = {0: "速度优先", 1: "费用优先（少收费）", 2: "距离优先（最短里程）"}

    def plan_route_candidates(origin: str, selected_stops: List[Dict[str, Any]], memory: Dict[str, Any] = None) -> Dict[str, Any]:
        if not selected_stops:
            raise ValueError("selected_stops 为空，无法规划路线")

        destination = selected_stops[-1].get("location", "")
        if not destination:
            raise ValueError("终点坐标缺失")

        waypoints_list = [s.get("location", "") for s in selected_stops[:-1] if s.get("location")]
        waypoints = ";".join(waypoints_list)

        route_candidates: List[Dict[str, Any]] = []
        for strategy in (0, 1, 2):
            try:
                r = route_tool.execute(
                    {"origin": origin, "destination": destination, "strategy": strategy, "waypoints": waypoints},
                    memory or {},
                )
                distance_m = _safe_int(r.get("distance"), 0)
                duration_s = _safe_int(r.get("duration"), 0)
                route_candidates.append({
                    "id": f"route_{strategy}",
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS.get(strategy, f"策略{strategy}"),
                    "distance_m": distance_m,
                    "duration_s": duration_s,
                    "distance_text": _format_distance(distance_m),
                    "duration_text": _format_duration(duration_s),
                    "instructions": r.get("route", []),
                    "waypoints": waypoints_list,
                })
            except Exception as exc:
                LOGGER.warning("[plan_route] strategy=%s 规划失败: %s", strategy, exc)

        if not route_candidates:
            raise RuntimeError("高德路线规划全部失败，请检查 API Key 或坐标格式")

        return {
            "route_candidates": route_candidates,
            "route_count": len(route_candidates),
            "trip_destination": selected_stops[-1],
            "trip_waypoints": selected_stops[:-1],
        }

    return plan_route_candidates


def request_route_selection(route_candidates: List[Dict[str, Any]], memory: Dict[str, Any] = None) -> ActionExecutionResult:
    """呈现路线候选列表，请求用户选择（HITL）。"""
    if not route_candidates:
        return ActionExecutionResult.tool_error(
            tool_name="request_route_selection",
            message="没有可用路线，请重试。",
        )
    options = [
        f"{idx + 1}. {r.get('strategy_label')} | {r.get('distance_text')} | {r.get('duration_text')}"
        for idx, r in enumerate(route_candidates)
    ]
    return ActionExecutionResult.interaction_required(
        tool_name="request_route_selection",
        data={"route_options": options, "route_candidates": route_candidates},
        schema={"type": "select_one", "prompt": "请选择一条路线（输入序号）", "options": options},
        fallback=InteractionFallback(mode="default", default_choice=0),
    )


def apply_route_selection(route_candidates: List[Dict[str, Any]], memory: Dict[str, Any] = None) -> Dict[str, Any]:
    """应用用户选择的路线。"""
    if not route_candidates:
        raise ValueError("没有可选路线")
    memory = memory or {}
    raw = memory.get("user_selected_route_index", memory.get("_default_selection", 0))
    idx = _safe_int(raw, 0)
    idx = max(0, min(idx, len(route_candidates) - 1))
    return {"selected_route_index": idx, "selected_route": route_candidates[idx]}


def _build_render_fn(llm_client: LLMJSONClient):
    """构建「渲染导航摘要」工具函数，由 LLM 生成中文导航指引。"""

    def render_navigation_reply(
        user_input: str,
        origin: str,
        selected_stops: List[Dict[str, Any]],
        selected_route: Dict[str, Any],
        memory: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        payload = {
            "user_input": user_input,
            "origin": origin,
            "stops": [{"name": s.get("name"), "address": s.get("address")} for s in selected_stops],
            "route_strategy": selected_route.get("strategy_label"),
            "distance": selected_route.get("distance_text"),
            "duration": selected_route.get("duration_text"),
            "top_instructions": selected_route.get("instructions", [])[:4],
            "task": "输出中文导航摘要：停靠顺序、推荐路线策略、里程/预计时间、前几条关键路段指令、简洁的出发建议。不超过300字。",
        }
        text = llm_client.complete_text(
            system_prompt="你是车载导航语音助手，回答简洁、可执行、口语化。",
            user_prompt=json.dumps(payload, ensure_ascii=False),
            max_tokens=500,
        )
        if not text:
            # 降级：模板拼接
            stops_text = " → ".join(s.get("name", "?") for s in selected_stops)
            instrs = "\n".join(
                f"  · {x.get('instruction', '')}" for x in selected_route.get("instructions", [])[:3]
            ) or "  · 请按导航提示行驶"
            text = (
                f"行程：{stops_text}\n"
                f"推荐：{selected_route.get('strategy_label')}，"
                f"约 {selected_route.get('distance_text')}，{selected_route.get('duration_text')}。\n"
                f"路段提示：\n{instrs}"
            )
        return {"navigation_reply": text}

    return render_navigation_reply


# ---------------------------------------------------------------------------
# 完整性评估器：定义每个状态所需的关键内存字段
# ---------------------------------------------------------------------------


def _build_completeness_evaluator() -> ValueSemanticCompletenessEvaluator:
    """
    构建导航 Agent 的状态完整性评估器。

    每个状态定义「进入该状态后，后续规划必须具备的关键字段」。
    PlannerEngine 在调用 LLM 前会自动计算 CompletenessReport，
    并将 level / missing_keys 注入规划上下文，帮助 LLM 感知缺失数据。

    完整性级别：
      SUFFICIENT  - 所有必需字段均已就绪，可直接执行下一步
      PARTIAL     - 部分字段缺失，规划器应优先填充缺失字段
      EMPTY       - 关键字段全部缺失，通常意味着流程异常

    数据说明（每状态所需的 memory key）：
      IDLE                  : 至少有 user_input，才能开始解析
      UNDERSTOOD            : 解析结果 target_city + stop_queries
      CITY_CODE_READY       : city_code 已写入，可加载站点
      STOP_READY            : 当前站点查询词 current_stop_query
      STANDARDIZED          : 标准化后的搜索词 current_stop_search_query
      POI_SEARCHED          : poi_candidates（哪怕空列表也算存在）
      WAITING_POI_SELECTION : poi_candidates 非空 + stop_queries 供推进
      POI_SELECTED          : selected_stops 已有至少一项
      ROUTES_PLANNED        : route_candidates 非空
      WAITING_ROUTE_SELECTION: route_candidates 非空
      ROUTE_SELECTED        : selected_route 已选定
      DONE                  : navigation_reply 已生成
    """
    base = StateBasedCompletenessEvaluator(
        state_requirements={
            NavState.IDLE:                    {"user_input"},
            NavState.UNDERSTOOD:              {"target_city", "stop_queries", "stop_activity_types"},
            NavState.CITY_CODE_READY:         {"city_code", "stop_queries"},
            NavState.STOP_READY:              {"current_stop_query", "city_code"},
            NavState.STANDARDIZED:            {"current_stop_search_query"},
            NavState.POI_SEARCHED:            {"poi_candidates"},
            NavState.WEATHER_CHECKED:         {"weather_checked"},
            NavState.WAITING_QUERY_REFINEMENT: {"current_stop_query", "poi_retry_count"},
            NavState.WAITING_POI_SELECTION:   {"poi_candidates", "stop_queries"},
            NavState.POI_SELECTED:            {"selected_stops"},
            NavState.ROUTES_PLANNED:          {"route_candidates"},
            NavState.WAITING_ROUTE_SELECTION: {"route_candidates"},
            NavState.ROUTE_SELECTED:          {"selected_route"},
            NavState.DONE:                    {"navigation_reply"},
        },
        optional_keys={
            NavState.STOP_READY:    {"current_stop_need_standard", "current_stop_standardized"},
            NavState.POI_SEARCHED:  {"poi_search_source", "poi_count", "poi_retry_count"},
            NavState.WEATHER_CHECKED: {"weather_info", "weather_warning", "weather_suitable_for_leisure"},
            NavState.POI_SELECTED:  {"has_more_stops", "stop_index"},
            NavState.ROUTES_PLANNED: {"route_count"},
        },
    )

    validators: Dict[AgentState, Dict[str, Callable[[Any], bool]]] = {
        NavState.UNDERSTOOD: {"stop_queries": lambda value: isinstance(value, list) and len(value) > 0},
        NavState.POI_SEARCHED: {"poi_candidates": lambda value: isinstance(value, list)},
        NavState.WEATHER_CHECKED: {"weather_checked": lambda value: bool(value)},
        NavState.WAITING_POI_SELECTION: {"poi_candidates": lambda value: isinstance(value, list) and len(value) > 0},
        NavState.POI_SELECTED: {"selected_stops": lambda value: isinstance(value, list) and len(value) > 0},
        NavState.ROUTES_PLANNED: {"route_candidates": lambda value: isinstance(value, list) and len(value) > 0},
        NavState.WAITING_ROUTE_SELECTION: {"route_candidates": lambda value: isinstance(value, list) and len(value) > 0},
        NavState.ROUTE_SELECTED: {"selected_route": lambda value: isinstance(value, dict) and bool(value)},
        NavState.DONE: {"navigation_reply": lambda value: isinstance(value, str) and bool(value.strip())},
    }
    return ValueSemanticCompletenessEvaluator(base=base, validators=validators)


# ---------------------------------------------------------------------------
# Agent 构建入口
# ---------------------------------------------------------------------------


def build_navigation_agent(
    gaode_api_key: str,
    llm_api_key: str,
    llm_base_url: str,
    llm_model_name: str,
    current_city: str = DEFAULT_CITY,
    origin: str = DEFAULT_ORIGIN,
    ui_available: bool = True,
) -> Agent:
    """
    构建超级导航智能体。

    Args:
        gaode_api_key:   高德地图 API Key
        llm_api_key:     大模型 API Key（OpenAI 兼容）
        llm_base_url:    大模型 API Base URL
        llm_model_name:  大模型名称
        current_city:    默认当前城市
        origin:          默认出发点经纬度（lng,lat）
        ui_available:    UI 是否可用（False = 驾驶模式，HITL 降级为 InteractionFallback）

    Returns:
        配置好的 Agent 实例
    """
    # --- LLM 客户端 ---
    llm_client = LLMJSONClient(api_key=llm_api_key, base_url=llm_base_url, model_name=llm_model_name)

    # --- 高德工具 ---
    city_code_tool = GetCityCodeTool()
    city_adcode_tool = GetCityAdCodeTool()
    poi_tool = GaodePOISearchTool(api_key=gaode_api_key)
    geocode_tool = GaodeGeocodeTool(api_key=gaode_api_key)
    route_tool = GaodeRoutePlanTool(api_key=gaode_api_key)
    alias_tool = AliasConfirmTool(api_key=gaode_api_key)
    weather_tool = GetWeatherTool(api_key=gaode_api_key)

    # --- 工具函数闭包 ---
    analyze_fn = _build_analyze_fn(llm_client, current_city)
    standardize_fn = _build_standardize_fn(alias_tool)
    search_poi_fn = _build_search_poi_fn(poi_tool, geocode_tool, current_city)
    check_weather_fn = _build_check_weather_fn(city_adcode_tool, weather_tool)
    plan_route_fn = _build_plan_route_fn(route_tool)
    render_fn = _build_render_fn(llm_client)

    # --- 工具注册 ---
    registry = ToolRegistry()

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="analyze_navigation_query",
            description="LLM 解析用户导航请求，提取城市、多目的地列表及标准化需求。",
            required_inputs={"user_input": str, "default_city": str},
            outputs={"target_city": str, "stop_queries": list, "stop_require_standard": list, "stop_activity_types": list},
        ),
        analyze_fn,
    ))

    registry.register_tool(city_code_tool)

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="prepare_next_stop",
            description="加载当前站点信息，清空 POI 候选，准备搜索下一站点。",
            required_inputs={"stop_queries": list, "stop_require_standard": list, "stop_activity_types": list, "stop_index": int},
            outputs={"current_stop_query": str, "current_stop_need_standard": bool},
        ),
        prepare_next_stop,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="standardize_stop_alias",
            description="将模糊/别名地名转换为标准地名候选列表（DuckDuckGo + LLM）。",
            required_inputs={"query": str},
            outputs={"current_stop_search_query": str, "current_stop_alias_candidates": list},
        ),
        standardize_fn,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="search_stop_poi",
            description="通过高德地图 POI 搜索当前站点，失败时 fallback 到地理编码。",
            required_inputs={"keywords": str, "city": str, "city_code": str},
            outputs={"poi_candidates": list, "poi_count": int},
        ),
        search_poi_fn,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="check_weather_for_stop",
            description="休闲场景下查询天气，为 POI 选择提供风险提示。",
            required_inputs={"target_city": str, "current_stop_query": str, "current_stop_activity_type": str},
            outputs={"weather_checked": bool, "weather_info": dict, "weather_warning": str},
        ),
        check_weather_fn,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="request_query_refinement",
            description="POI 多次无结果后，请求用户改写关键词。",
            required_inputs={"current_stop_query": str, "poi_retry_count": int},
            outputs={"current_stop_query": str},
        ),
        request_query_refinement,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_query_refinement",
            description="应用用户改写关键词或跳过当前站点。",
            required_inputs={"stop_index": int, "stop_queries": list, "selected_stops": list, "current_stop_query": str},
            outputs={"current_stop_query": str, "stop_index": int, "has_more_stops": bool},
        ),
        apply_query_refinement,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_query_refinement_to_search",
            description="Deterministic: 应用改写关键词并返回重搜分支。",
            required_inputs={"stop_index": int, "stop_queries": list, "selected_stops": list, "current_stop_query": str},
            outputs={"current_stop_query": str, "stop_index": int, "has_more_stops": bool},
        ),
        apply_query_refinement_to_search,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_query_refinement_to_next_stop",
            description="Deterministic: 跳过当前站点并进入下一站分支。",
            required_inputs={"stop_index": int, "stop_queries": list, "selected_stops": list, "current_stop_query": str},
            outputs={"current_stop_query": str, "stop_index": int, "has_more_stops": bool},
        ),
        apply_query_refinement_to_next_stop,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_query_refinement_to_routes",
            description="Deterministic: 跳过末站并进入路线规划分支。",
            required_inputs={"stop_index": int, "stop_queries": list, "selected_stops": list, "current_stop_query": str},
            outputs={"current_stop_query": str, "stop_index": int, "has_more_stops": bool},
        ),
        apply_query_refinement_to_routes,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_query_refinement_to_done",
            description="Deterministic: 无可导航站点时结束分支。",
            required_inputs={"stop_index": int, "stop_queries": list, "selected_stops": list, "current_stop_query": str},
            outputs={"current_stop_query": str, "stop_index": int, "has_more_stops": bool},
        ),
        apply_query_refinement_to_done,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="request_poi_selection",
            description="向用户展示 POI 候选列表，请求选择（HITL）。",
            required_inputs={"poi_candidates": list},
            outputs={"poi_options": list},
        ),
        request_poi_selection,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_poi_selection",
            description="将用户选择的 POI 记录到行程，推进站点索引。",
            required_inputs={
                "poi_candidates": list,
                "stop_index": int,
                "stop_queries": list,
                "selected_stops": list,
                "current_stop_query": str,
            },
            outputs={"selected_stops": list, "stop_index": int, "has_more_stops": bool},
        ),
        apply_poi_selection,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="plan_route_candidates",
            description="对三种驾车策略（速度/费用/距离）分别调用高德路线规划，返回候选路线。",
            required_inputs={"origin": str, "selected_stops": list},
            outputs={"route_candidates": list, "route_count": int},
        ),
        plan_route_fn,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="request_route_selection",
            description="向用户展示路线候选列表，请求选择（HITL）。",
            required_inputs={"route_candidates": list},
            outputs={"route_options": list},
        ),
        request_route_selection,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="apply_route_selection",
            description="将用户选择的路线记录到内存。",
            required_inputs={"route_candidates": list},
            outputs={"selected_route": dict},
        ),
        apply_route_selection,
    ))

    registry.register_tool(SimpleTool(
        ToolConfig(
            name="render_navigation_reply",
            description="由 LLM 生成最终中文导航摘要（行程、里程、路段指令）。",
            required_inputs={"user_input": str, "origin": str, "selected_stops": list, "selected_route": dict},
            outputs={"navigation_reply": str},
        ),
        render_fn,
    ))

    # --- 输入解析器（从 memory 提取每个工具的输入参数）---
    input_resolvers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
        "analyze_navigation_query": lambda m: {
            "user_input": m.get("user_input", ""),
            "default_city": m.get("current_city", current_city),
        },
        "get_city_code": lambda m: {
            "city_name": m.get("target_city") or m.get("current_city", current_city),
        },
        "prepare_next_stop": lambda m: {
            "stop_queries": m.get("stop_queries", []),
            "stop_require_standard": m.get("stop_require_standard", []),
            "stop_activity_types": m.get("stop_activity_types", []),
            "stop_index": m.get("stop_index", 0),
        },
        "standardize_stop_alias": lambda m: {
            "query": m.get("current_stop_query", ""),
        },
        "search_stop_poi": lambda m: {
            "keywords": m.get("current_stop_search_query") or m.get("current_stop_query", ""),
            "city": m.get("target_city") or m.get("current_city", current_city),
            "city_code": m.get("city_code", "028"),
        },
        "check_weather_for_stop": lambda m: {
            "target_city": m.get("target_city") or m.get("current_city", current_city),
            "current_stop_query": m.get("current_stop_query", ""),
            "current_stop_activity_type": m.get("current_stop_activity_type", "normal"),
        },
        "request_query_refinement": lambda m: {
            "current_stop_query": m.get("current_stop_query", ""),
            "poi_retry_count": m.get("poi_retry_count", 0),
        },
        "apply_query_refinement": lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        "apply_query_refinement_to_search": lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        "apply_query_refinement_to_next_stop": lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        "apply_query_refinement_to_routes": lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        "apply_query_refinement_to_done": lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        "request_poi_selection": lambda m: {
            "poi_candidates": m.get("poi_candidates", []),
        },
        "apply_poi_selection": lambda m: {
            "poi_candidates": m.get("poi_candidates", []),
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        "plan_route_candidates": lambda m: {
            "origin": m.get("origin", origin),
            "selected_stops": m.get("selected_stops", []),
        },
        "request_route_selection": lambda m: {
            "route_candidates": m.get("route_candidates", []),
        },
        "apply_route_selection": lambda m: {
            "route_candidates": m.get("route_candidates", []),
        },
        "render_navigation_reply": lambda m: {
            "user_input": m.get("user_input", ""),
            "origin": m.get("origin", origin),
            "selected_stops": m.get("selected_stops", []),
            "selected_route": m.get("selected_route", {}),
        },
    }

    # --- 状态转移守卫 ---
    transition_guard = TransitionGuard({
        NavState.IDLE:                    [NavState.UNDERSTOOD],
        NavState.UNDERSTOOD:              [NavState.CITY_CODE_READY],
        NavState.CITY_CODE_READY:         [NavState.STOP_READY],
        NavState.STOP_READY:              [NavState.STANDARDIZED, NavState.POI_SEARCHED],
        NavState.STANDARDIZED:            [NavState.POI_SEARCHED, NavState.STOP_READY],
        NavState.POI_SEARCHED:            [
            NavState.WEATHER_CHECKED,
            NavState.WAITING_POI_SELECTION,
            NavState.STANDARDIZED,
            NavState.POI_SEARCHED,          # 允许重试
            NavState.WAITING_QUERY_REFINEMENT,
        ],
        NavState.WEATHER_CHECKED:         [NavState.WAITING_POI_SELECTION],
        NavState.WAITING_QUERY_REFINEMENT: [
            NavState.POI_SEARCHED,
            NavState.STOP_READY,
            NavState.ROUTES_PLANNED,
            NavState.DONE,
        ],
        NavState.WAITING_POI_SELECTION:   [NavState.POI_SELECTED, NavState.STOP_READY],
        NavState.POI_SELECTED:            [NavState.STOP_READY, NavState.ROUTES_PLANNED],
        NavState.ROUTES_PLANNED:          [NavState.WAITING_ROUTE_SELECTION, NavState.ROUTES_PLANNED],
        NavState.WAITING_ROUTE_SELECTION: [NavState.ROUTE_SELECTED, NavState.ROUTES_PLANNED],
        NavState.ROUTE_SELECTED:          [NavState.DONE, NavState.ROUTES_PLANNED],
        NavState.DONE:                    [NavState.DONE],
    })

    # -------------------------------------------------------------------
    # DeterministicRouter：SOP 快路径，无需 LLM 的固定转移
    # -------------------------------------------------------------------
    det_router = DeterministicRouter()

    # SOP-1: POI_SELECTED + 无更多站点 → 直接 plan_route_candidates（无需 LLM）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.POI_SELECTED,
        condition=lambda m: not m.get("has_more_stops", True),
        action_name="plan_route_candidates",
        next_state=NavState.ROUTES_PLANNED,
        action_inputs_extractor=lambda m: {
            "origin": m.get("origin", origin),
            "selected_stops": m.get("selected_stops", []),
        },
        reasoning="SOP: 所有站点已选择，直接规划路线",
        priority=12,
    ))

    # SOP-2: POI_SELECTED + 还有更多站点 → 直接 prepare_next_stop（无需 LLM）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.POI_SELECTED,
        condition=lambda m: bool(m.get("has_more_stops", False)),
        action_name="prepare_next_stop",
        next_state=NavState.STOP_READY,
        action_inputs_extractor=lambda m: {
            "stop_queries": m.get("stop_queries", []),
            "stop_require_standard": m.get("stop_require_standard", []),
            "stop_activity_types": m.get("stop_activity_types", []),
            "stop_index": m.get("stop_index", 0),
        },
        reasoning="SOP: 仍有未处理站点，继续加载下一站点",
        priority=11,
    ))

    # SOP-3: ROUTE_SELECTED → 直接 render_navigation_reply（无需 LLM）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.ROUTE_SELECTED,
        condition=lambda m: bool(m.get("selected_route")),
        action_name="render_navigation_reply",
        next_state=NavState.DONE,
        action_inputs_extractor=lambda m: {
            "user_input": m.get("user_input", ""),
            "origin": m.get("origin", origin),
            "selected_stops": m.get("selected_stops", []),
            "selected_route": m.get("selected_route", {}),
        },
        reasoning="SOP: 路线已选择，直接渲染导航摘要",
        priority=10,
    ))

    # SOP-4: POI 搜索有结果 + 休闲场景 + 尚未查天气 -> 先查天气
    det_router.add_rule(DeterministicRule(
        from_state=NavState.POI_SEARCHED,
        condition=lambda m: (
            bool(m.get("poi_candidates"))
            and m.get("current_stop_activity_type") == "leisure"
            and not m.get("weather_checked", False)
        ),
        action_name="check_weather_for_stop",
        next_state=NavState.WEATHER_CHECKED,
        action_inputs_extractor=lambda m: {
            "target_city": m.get("target_city") or m.get("current_city", current_city),
            "current_stop_query": m.get("current_stop_query", ""),
            "current_stop_activity_type": m.get("current_stop_activity_type", "normal"),
        },
        reasoning="SOP: 休闲场景先查天气再选 POI",
        priority=9,
    ))

    # SOP-5: 天气检查结束 -> 请求用户选择 POI
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WEATHER_CHECKED,
        condition=lambda m: bool(m.get("poi_candidates")),
        action_name="request_poi_selection",
        next_state=NavState.WAITING_POI_SELECTION,
        action_inputs_extractor=lambda m: {"poi_candidates": m.get("poi_candidates", [])},
        reasoning="SOP: 天气结果已就绪，进入 POI 选择",
        priority=9,
    ))

    # SOP-6~9: query refinement 统一收口
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WAITING_QUERY_REFINEMENT,
        condition=lambda m: not _is_skip_refinement(str(m.get("user_refined_query", ""))),
        action_name="apply_query_refinement_to_search",
        next_state=NavState.POI_SEARCHED,
        action_inputs_extractor=lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        reasoning="SOP: 使用改写关键词重试搜索",
        priority=14,
    ))
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WAITING_QUERY_REFINEMENT,
        condition=lambda m: (
            _is_skip_refinement(str(m.get("user_refined_query", "")))
            and (_safe_int(m.get("stop_index", 0), 0) + 1) < len(m.get("stop_queries", []) or [])
        ),
        action_name="apply_query_refinement_to_next_stop",
        next_state=NavState.STOP_READY,
        action_inputs_extractor=lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        reasoning="SOP: 用户跳过当前站点，继续下一站",
        priority=13,
    ))
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WAITING_QUERY_REFINEMENT,
        condition=lambda m: (
            _is_skip_refinement(str(m.get("user_refined_query", "")))
            and (_safe_int(m.get("stop_index", 0), 0) + 1) >= len(m.get("stop_queries", []) or [])
            and bool(m.get("selected_stops"))
        ),
        action_name="apply_query_refinement_to_routes",
        next_state=NavState.ROUTES_PLANNED,
        action_inputs_extractor=lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        reasoning="SOP: 用户跳过最后一站，直接规划现有站点路线",
        priority=12,
    ))
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WAITING_QUERY_REFINEMENT,
        condition=lambda m: (
            _is_skip_refinement(str(m.get("user_refined_query", "")))
            and (_safe_int(m.get("stop_index", 0), 0) + 1) >= len(m.get("stop_queries", []) or [])
            and not bool(m.get("selected_stops"))
        ),
        action_name="apply_query_refinement_to_done",
        next_state=NavState.DONE,
        action_inputs_extractor=lambda m: {
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        reasoning="SOP: 无可导航站点，结束会话",
        priority=11,
    ))

    # -------------------------------------------------------------------
    # SOP-0/A/B/C/D/E：确定性单候选状态，直接绕过 LLM
    # -------------------------------------------------------------------
    # 这 6 个状态的候选动作唯一、且前置条件可静态判断，无需 LLM 参与决策。
    # 添加 SOP 规则后，这些状态的规划延迟从 ~200ms（LLM HTTP）降为 <1ms。

    # SOP-0: IDLE → analyze_navigation_query（用户输入已就绪）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.IDLE,
        condition=lambda m: bool(m.get("user_input")),
        action_name="analyze_navigation_query",
        next_state=NavState.UNDERSTOOD,
        action_inputs_extractor=lambda m: {
            "user_input": m.get("user_input", ""),
            "default_city": m.get("current_city", current_city),
        },
        reasoning="SOP: 用户输入就绪，直接解析导航意图",
        priority=10,
    ))

    # SOP-A: UNDERSTOOD → get_city_code（城市和站点均已解析）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.UNDERSTOOD,
        condition=lambda m: bool(m.get("target_city") and m.get("stop_queries")),
        action_name="get_city_code",
        next_state=NavState.CITY_CODE_READY,
        action_inputs_extractor=lambda m: {
            "city_name": m.get("target_city") or m.get("current_city", current_city),
        },
        reasoning="SOP: 意图解析完成，直接获取城市编码",
        priority=10,
    ))

    # SOP-B: CITY_CODE_READY → prepare_next_stop（城市编码和站点列表已就绪）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.CITY_CODE_READY,
        condition=lambda m: bool(m.get("city_code") and m.get("stop_queries")),
        action_name="prepare_next_stop",
        next_state=NavState.STOP_READY,
        action_inputs_extractor=lambda m: {
            "stop_queries": m.get("stop_queries", []),
            "stop_require_standard": m.get("stop_require_standard", []),
            "stop_activity_types": m.get("stop_activity_types", []),
            "stop_index": m.get("stop_index", 0),
        },
        reasoning="SOP: 城市编码就绪，直接加载站点",
        priority=10,
    ))

    # SOP-C: STANDARDIZED → search_stop_poi（标准化搜索词已就绪）
    det_router.add_rule(DeterministicRule(
        from_state=NavState.STANDARDIZED,
        condition=lambda m: bool(m.get("current_stop_search_query")),
        action_name="search_stop_poi",
        next_state=NavState.POI_SEARCHED,
        action_inputs_extractor=lambda m: {
            "keywords": m.get("current_stop_search_query") or m.get("current_stop_query", ""),
            "city": m.get("target_city") or m.get("current_city", current_city),
            "city_code": m.get("city_code", "028"),
        },
        reasoning="SOP: 标准化完成，直接搜索 POI",
        priority=10,
    ))

    # SOP-D: WAITING_POI_SELECTION → apply_poi_selection（用户已完成 POI 选择）
    # 触发条件：交互完成后 _handle_interaction 已写入 user_selected_poi_index
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WAITING_POI_SELECTION,
        condition=lambda m: bool(m.get("poi_candidates")) and "user_selected_poi_index" in m,
        action_name="apply_poi_selection",
        next_state=NavState.POI_SELECTED,
        action_inputs_extractor=lambda m: {
            "poi_candidates": m.get("poi_candidates", []),
            "stop_index": m.get("stop_index", 0),
            "stop_queries": m.get("stop_queries", []),
            "selected_stops": m.get("selected_stops", []),
            "current_stop_query": m.get("current_stop_query", ""),
        },
        reasoning="SOP: 用户 POI 选择已完成，直接应用",
        priority=10,
    ))

    # SOP-E: WAITING_ROUTE_SELECTION → apply_route_selection（用户已完成路线选择）
    # 触发条件：交互完成后 _handle_interaction 已写入 user_selected_route_index
    det_router.add_rule(DeterministicRule(
        from_state=NavState.WAITING_ROUTE_SELECTION,
        condition=lambda m: bool(m.get("route_candidates")) and "user_selected_route_index" in m,
        action_name="apply_route_selection",
        next_state=NavState.ROUTE_SELECTED,
        action_inputs_extractor=lambda m: {
            "route_candidates": m.get("route_candidates", []),
        },
        reasoning="SOP: 用户路线选择已完成，直接应用",
        priority=10,
    ))

    # --- LLM 规划器 ---
    planner_llm = SuperNavPlannerLLM(
        config=LLMConfig(model=llm_model_name),
        llm_client=llm_client,
        input_resolvers=input_resolvers,
    )

    # -------------------------------------------------------------------
    # 完整性评估器 → PlannerEngine → PlannerDecisionContract
    # -------------------------------------------------------------------
    # PlannerEngine 每步规划前自动执行 _evaluate_completeness(state, memory)，
    # 将 CompletenessReport（level/missing_keys/present_keys）注入规划上下文。
    # SuperNavPlannerLLM._decide_with_llm() 从 context["completeness"] 读取
    # 并将缺失字段信息附加到 prompt，让 LLM 明确感知数据缺口。
    # -------------------------------------------------------------------
    # 【Cognition】完整性评估器 + FallbackPolicy → PlannerEngine
    # -------------------------------------------------------------------
    # CompletenessEvaluator：每步规划前评估 memory 完整性，注入 LLM prompt
    # RetryWithBackoffFallback：PlannerEngine 级兜底策略；当 LLM.plan() 完全
    #   失败（网络中断/超时等）时，按指数退避重试规划，不立即崩溃。
    #   注意：SuperNavPlannerLLM.plan() 内部已有 _fallback_decision，
    #   RetryWithBackoffFallback 是外层防护，面向极端故障场景。
    completeness_evaluator = _build_completeness_evaluator()
    planner_engine = PlannerEngine(
        llm=planner_llm,
        transition_guard=transition_guard,
        completeness_evaluator=completeness_evaluator,
        deterministic_router=det_router,
        fallback_policy=RetryWithBackoffFallback(
            max_retries=2,      # 最多重试 2 次
            base_delay=0.5,     # 初始退避 0.5s
            max_delay=3.0,      # 最大退避 3s
        ),
    )
    decision_contract = PlannerDecisionContract(
        planner=planner_engine,
        llm=planner_llm,
    )

    # -------------------------------------------------------------------
    # 【Execution】StopCondition 停止条件
    # -------------------------------------------------------------------
    # StateBasedStopCondition：状态机到达 DONE 时框架自动终止循环
    #   （补充 planner_done 机制，形成双重保险；
    #    当 stop_condition 触发时，run_navigation_session 中的
    #    state==DONE 检测作为会话层退出信号）
    # MaxStepsStopCondition：Step 数超 40 时强制退出，防止无限循环
    stop_condition = CompositeStopCondition([
        StateBasedStopCondition(stop_states=[NavState.DONE]),
        MaxStepsStopCondition(max_steps=40),
    ])

    # -------------------------------------------------------------------
    # 【Execution】RecoveryStrategy 工具级恢复策略
    # -------------------------------------------------------------------
    # RetryRecovery：工具调用失败时，按指数退避重试（最多 2 次）
    #   覆盖场景：高德 API 超时、POI 搜索偶发失败、网络抖动
    # CompositeRecovery：支持后续扩展叠加 GracefulDegradationRecovery
    recovery_strategy = CompositeRecovery([
        NetworkOnlyRetryRecovery(
            max_retries=2,
            backoff_factor=1.5,
            base_delay=0.5,
        ),
    ])

    return Agent(
        initial_state=NavState.IDLE,
        llm=planner_llm,
        transition_guard=transition_guard,
        tool_registry=registry,
        max_steps=40,
        agent_name="super_navigate_agent",
        ui_available=ui_available,           # ← 从参数传入，支持驾驶模式自动降级
        deterministic_router=det_router,
        decision_contract=decision_contract, # ← 带完整性评估的规划引擎
        stop_condition=stop_condition,       # ← DONE 状态自动停止 + Step 上限防护
        recovery_strategy=recovery_strategy, # ← 工具失败指数退避重试
    )


# ---------------------------------------------------------------------------
# 交互处理（HITL）
# ---------------------------------------------------------------------------


def _pick_index(raw_text: str, option_size: int) -> int:
    """从用户输入文本中解析出选项序号（0-based）。"""
    if option_size <= 0 or not raw_text:
        return 0
    m = re.search(r"\d+", raw_text)
    if not m:
        return 0
    idx = int(m.group()) - 1
    return max(0, min(idx, option_size - 1))


def _handle_interaction(context: RunContext, auto_select: bool) -> None:
    """处理 HITL 交互：展示候选项，获取用户选择，写回 memory。

    结构化交互事件通过框架 logger（_log_nav_event）落盘，无需额外日志实例。
    """
    state_name = context.state.name
    schema = context.metadata.get("interaction_schema", {})
    data = context.metadata.get("interaction_data", {})
    interaction_type = schema.get("type", "select_one")

    prompt_text = schema.get("prompt", "请选择一个选项")
    options = schema.get("options", [])

    print("\n" + "─" * 80)
    print(f"[需要您的选择] 当前状态: {state_name}")
    print(prompt_text)
    if options:
        for opt in options:
            print(f"  {opt}")

    if interaction_type == "text_input":
        if auto_select:
            refined = "跳过"
            print("[AUTO] 自动输入：跳过")
        else:
            refined = input('请输入新的关键词（或输入"跳过"）：').strip() or "跳过"
        context.memory["user_refined_query"] = refined
        _log_nav_event("interaction_choice", {
            "state": state_name,
            "interaction_type": interaction_type,
            "selected_value": refined,
        })
    else:
        if auto_select or not options:
            selected_idx = 0
            print(f"[AUTO] 自动选择第 1 项")
        else:
            raw = input("请输入选项序号（默认 1）: ").strip()
            selected_idx = _pick_index(raw, len(options))

        # 写回 memory
        if state_name == "WAITING_POI_SELECTION":
            context.memory["user_selected_poi_index"] = selected_idx
        elif state_name == "WAITING_ROUTE_SELECTION":
            context.memory["user_selected_route_index"] = selected_idx

        _log_nav_event("interaction_choice", {
            "state": state_name,
            "interaction_type": interaction_type,
            "selected_index": selected_idx,
            "selected_value": options[selected_idx] if options and selected_idx < len(options) else None,
        })

    # 清除 stop 标志，继续运行
    context.metadata.pop("stop_reason", None)
    context.metadata.pop("interaction_data", None)
    context.metadata.pop("interaction_schema", None)


# ---------------------------------------------------------------------------
# 导航会话运行
# ---------------------------------------------------------------------------


def run_navigation_session(
    agent: Agent,
    query: str,
    current_city: str,
    origin: str,
    auto_select: bool,
) -> RunContext:
    """执行一次完整的导航会话（支持多轮 HITL）。

    结构化步骤事件通过框架 logger（_log_nav_event / _flush_nav_steps）记录，
    无需独立 StepTraceLogger 实例。last_step_ref 是局部可变计数器，跨循环
    追踪已记录的最大 step_number，功能与原 StepTraceLogger._last_step_number 等价。
    """
    agent.receive_input(query)
    _log_nav_event("run_start", {
        "query": query,
        "current_city": current_city,
        "origin": origin,
        "agent": "super_navigate_agent",
    })

    initial_memory = Memory({"current_city": current_city, "origin": origin})
    context: Optional[RunContext] = None
    last_step_ref: Dict[str, int] = {"n": 0}  # 替代原 StepTraceLogger._last_step_number
    loop_guard = 0

    while loop_guard < 100:
        loop_guard += 1

        if context is None:
            context = agent.run_step(memory=initial_memory)
            if context is None:
                raise RuntimeError("Agent 初始化失败，run_step 返回 None")
        else:
            context = agent.run_step(context=context)

        _flush_nav_steps(context, last_step_ref)

        stop_reason = context.metadata.get("stop_reason")

        if stop_reason == "interaction_required":
            _log_nav_event("interaction_required", {
                "state": context.state.name,
                "schema": context.metadata.get("interaction_schema"),
                "data": context.metadata.get("interaction_data"),
            })
            _handle_interaction(context, auto_select=auto_select)
            continue

        # planner_done 是主停止路径（Planner 返回 is_done=True）
        if stop_reason == "planner_done" and context.state.name == "DONE":
            _log_nav_event("run_end", {
                "stop_reason": stop_reason,
                "state": context.state.name,
                "step_count": context.get_step_count(),
            })
            return context

        # StateBasedStopCondition（框架）触发时 stop_reason 可能为 None；
        # 此时 state=DONE 是会话层退出信号（双重保险）
        if context.state.name == "DONE":
            _log_nav_event("run_end", {
                "stop_reason": "state_based_stop_condition",
                "state": context.state.name,
                "step_count": context.get_step_count(),
            })
            return context

        if stop_reason and stop_reason != "interaction_required":
            _log_nav_event("run_end", {
                "stop_reason": stop_reason,
                "state": context.state.name,
                "step_count": context.get_step_count(),
                "error": context.metadata.get("error"),
            })
            return context

    raise RuntimeError("导航会话超过最大循环次数（100），请检查日志")


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="超级导航智能体 —— 基于 agent_sdk + 高德地图 API + LLM",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
示例：
  # 场景一：直接目的地
  python navigate_agent.py --query "导航去成都体育馆" \\
      --gaode-api-key KEY --llm-api-key KEY --llm-base-url URL --llm-model-name MODEL

  # 场景二：模糊地名
  python navigate_agent.py --query "导航去成都最直的地方" ...

  # 场景三：活动场景
  python navigate_agent.py --query "带小孩去徒步你准备下" ...

  # 场景四：多目的地
  python navigate_agent.py \\
      --query "我先去附近吃个饭再去成都图书馆最后回一品CG小区" \\
      --auto-select ...
        """,
    )

    # API 密钥和地址（CLI 参数或环境变量）
    parser.add_argument("--gaode-api-key",
                        default=os.getenv("GAODE_API_KEY",
                                          os.getenv("AMAP_API_KEY", "")), help="高德地图 API Key")
    parser.add_argument("--llm-api-key",
                        default=os.getenv("LLM_API_KEY",
                                          os.getenv("OPENAI_API_KEY", "")), help="大模型 API Key")
    parser.add_argument("--llm-base-url",
                        default=os.getenv("LLM_BASE_URL",
                                          os.getenv("OPENAI_BASE_URL", "")), help="大模型 API Base URL")
    parser.add_argument("--llm-model-name",
                        default=os.getenv("LLM_MODEL_NAME",
                                          os.getenv("OPENAI_MODEL_NAME", "")), help="大模型名称")

    # 业务参数
    parser.add_argument("--query",        default="", help="用户导航请求")
    parser.add_argument("--current-city", default=DEFAULT_CITY, help=f"当前所在城市（默认：{DEFAULT_CITY}）")
    parser.add_argument("--origin",       default=DEFAULT_ORIGIN, help="出发点经纬度 lng,lat")
    parser.add_argument("--auto-select",  action="store_true", help="自动选择第一个选项（跳过交互）")
    parser.add_argument("--ui-available", dest="ui_available", action="store_true", default=True, help="启用 UI 交互（默认）")
    parser.add_argument("--no-ui-available", dest="ui_available", action="store_false", help="禁用 UI，交互态按 fallback 降级")
    parser.add_argument("--driving-mode", action="store_true", help="驾驶模式，等价于禁用 UI 交互")
    parser.add_argument("--log-file",     default="", help="JSONL 日志文件路径（不填则自动生成）")

    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    missing = []
    if not args.gaode_api_key:
        missing.append("gaode_api_key（或环境变量 GAODE_API_KEY）")
    if not args.llm_api_key:
        missing.append("llm_api_key（或环境变量 LLM_API_KEY）")
    if not args.llm_base_url:
        missing.append("llm_base_url（或环境变量 LLM_BASE_URL）")
    if not args.llm_model_name:
        missing.append("llm_model_name（或环境变量 LLM_MODEL_NAME）")
    if missing:
        raise ValueError(
            "缺少必要参数：\n  " + "\n  ".join(missing)
        )


def main() -> int:
    args = _parse_args()
    _validate_args(args)

    query = args.query.strip()
    if not query:
        query = input("请输入导航请求（例如：导航去成都体育馆）：").strip()
    if not query:
        print("错误：导航请求不能为空。")
        return 1

    # 日志文件路径：沿用原 --log-file 参数语义，扩展名改为 .log
    # （框架 RotatingFileHandler 会将结构化 JSON 事件行写入同一文件，
    #  与普通日志共存；日志可按行 grep "\"event\":" 过滤结构化事件）
    log_file = (
        Path(args.log_file)
        if args.log_file
        else Path(__file__).resolve().parent / "logs" / f"nav_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    # 用框架 setup_logger() 替代原 logging.basicConfig + StepTraceLogger：
    #   - name="examples.navigate_agent"：与 LOGGER = get_logger(...) 对应，共享单例
    #   - log_file：RotatingFileHandler（5MB/最多3备份），自动创建目录
    #   - console_output=True：同时输出到控制台
    #   - sanitize_logs=True（默认）：自动脱敏 api_key / token 等敏感字段
    # 调用后，模块级 LOGGER 立即继承此配置，_log_nav_event / _flush_nav_steps
    # 的所有输出均会同时落盘到 log_file 并显示在控制台。
    setup_logger(
        name="examples.navigate_agent",
        log_file=str(log_file),
        console_output=True,
        sanitize_logs=True,
    )

    print("\n" + "=" * 80)
    print("  超级导航智能体")
    print("=" * 80)
    print(f"  请求：{query}")
    print(f"  城市：{args.current_city}   起点：{args.origin}")
    ui_available = bool(args.ui_available and not args.driving_mode)
    print(f"  交互：{'完整 UI 交互' if ui_available else '降级模式（fallback）'}")
    print(f"  日志：{log_file}")
    print("=" * 80 + "\n")

    # 创建导航agent
    agent = build_navigation_agent(
        gaode_api_key=args.gaode_api_key,
        llm_api_key=args.llm_api_key,
        llm_base_url=args.llm_base_url,
        llm_model_name=args.llm_model_name,
        current_city=args.current_city,
        origin=args.origin,
        ui_available=ui_available,
    )

    try:
        context = run_navigation_session(
            agent=agent,
            query=query,
            current_city=args.current_city,
            origin=args.origin,
            auto_select=args.auto_select,
        )

        memory = context.memory.to_dict()
        stop_reason = context.metadata.get("stop_reason", "N/A")

        print("\n" + "=" * 80)
        print("【导航结果】")
        print(f"最终状态：{context.state.name}   停止原因：{stop_reason}   步数：{context.get_step_count()}")

        selected_stops = memory.get("selected_stops", [])
        if selected_stops:
            print("\n行程站点：")
            for i, stop in enumerate(selected_stops, 1):
                print(f"  {i}. {stop.get('name')} | {stop.get('address')} | {stop.get('location')}")

        selected_route = memory.get("selected_route", {})
        if selected_route:
            print(f"\n选择路线：{selected_route.get('strategy_label')} | "
                  f"{selected_route.get('distance_text')} | {selected_route.get('duration_text')}")

        reply = memory.get("navigation_reply", "")
        if reply:
            print("\n导航摘要：")
            print(reply)

        print(f"\n执行日志已保存至：{log_file}")
        return 0

    except Exception as exc:
        LOGGER.exception("导航会话异常：%s", exc)
        print(f"\n[错误] {exc}")
        return 1
    finally:
        agent.shutdown()


if __name__ == "__main__":
    # raise SystemExit(main())
    main()