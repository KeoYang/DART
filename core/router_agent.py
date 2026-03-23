"""
Router Agent - 专门负责意图分发的路由 Agent

Architecture Suggestion:
引入一个轻量级的"路由 Agent（Router Agent）"来专门负责意图分发，
这样连 Orchestrator 都不用硬编码维护 Intent 映射。

Router Agent 的职责:
1. 接收所有用户输入
2. 解析用户意图
3. 根据意图注册表分发给目标 Agent
4. 处理未知意图的回退逻辑
5. 提供 Agent 能力发现
"""

from collections import OrderedDict
from typing import Dict, Any, Optional, List
import logging
import re

from agent_sdk.runtime.agent import Agent
from agent_sdk.core.memory import Memory
from agent_sdk.runtime.context import RunContext
from agent_sdk.core.handoff import (
    IntentRegistry,
    HandoffResult,
    HandoffReason,
    HandoffCoordinator
)

logger = logging.getLogger("agent_sdk.router")


class RouterAgent(Agent):
    """
    路由 Agent（Router Agent）。
    
    专门负责意图分发的轻量级 Agent，实现智能路由逻辑。
    
    特性:
    - 自动解析用户意图
    - 根据意图注册表动态路由
    - 支持能力发现和匹配
    - 处理未知意图的回退
    - 提供 Agent 能力查询接口
    
    使用方式:
        >>> router = RouterAgent(
        ...     llm=llm,
        ...     transition_guard=guard,
        ...     tool_registry=registry
        ... )
        >>> 
        >>> # 注册意图映射
        >>> router.intent_registry.register_intent(
        ...     "navigate_home", "navigation_agent"
        ... )
        >>> router.intent_registry.register_intent(
        ...     "play_music", "media_agent"
        ... )
        >>> 
        >>> # 路由用户输入
        >>> context = router.run_step(memory={"user_input": "导航回家"})
    """
    
    def __init__(
        self,
        *args,
        intent_registry: Optional[IntentRegistry] = None,
        handoff_coordinator: Optional[HandoffCoordinator] = None,
        fallback_agent: Optional[str] = "general_assistant",
        intent_rules: Optional[Dict[str, str]] = None,
        enable_rule_routing: bool = True,
        enable_intent_cache: bool = True,
        intent_cache_size: int = 256,
        **kwargs
    ):
        """
        Initialize router agent.
        
        Args:
            intent_registry: Intent registry for routing (creates new if not provided)
            handoff_coordinator: Handoff coordinator for coordination
            fallback_agent: Default agent for unknown intents
            intent_rules: Optional keyword -> intent 映射（规则前置）
            enable_rule_routing: Whether to enable rule-based parsing before LLM
            enable_intent_cache: Whether to cache parsed intent by normalized input
            intent_cache_size: Max cache entries for parsed intents
            *args, **kwargs: Arguments passed to parent Agent
        """
        # Call parent init
        super().__init__(*args, **kwargs)
        
        # Router-specific components
        self.intent_registry = intent_registry or IntentRegistry()
        self.handoff_coordinator = handoff_coordinator or HandoffCoordinator(
            intent_registry=self.intent_registry
        )
        self.fallback_agent = fallback_agent
        
        # Router-specific state
        if hasattr(self, "set_display_name"):
            self.set_display_name("router_agent")
        else:
            self.name = "router_agent"
        self._agent_capabilities: Dict[str, List[str]] = {}
        self.enable_rule_routing = enable_rule_routing
        self.enable_intent_cache = enable_intent_cache
        self.intent_cache_size = max(1, int(intent_cache_size))
        self._intent_rules: "OrderedDict[str, str]" = OrderedDict()
        self._intent_cache: "OrderedDict[str, str]" = OrderedDict()

        # Parse path stats
        self._rule_hit_count = 0
        self._cache_hit_count = 0
        self._llm_call_count = 0
        self._llm_failure_count = 0

        if intent_rules:
            for keyword, intent in intent_rules.items():
                self.register_intent_rule(keyword, intent)
        
        # Mark router as always active (for event-driven scheduling)
        self._always_active = True
    
    def register_agent_capability(
        self,
        agent_name: str,
        capabilities: List[str]
    ) -> None:
        """
        注册 Agent 能力。
        
        用于能力发现和匹配。
        
        Args:
            agent_name: Agent name
            capabilities: List of capability strings
        """
        self._agent_capabilities[agent_name] = capabilities
        logger.info(
            f"Registered capabilities for '{agent_name}': {capabilities}"
        )

    def register_intent_rule(self, keyword: str, intent: str) -> None:
        """
        注册规则路由映射：当输入包含 keyword 时命中 intent。
        """
        normalized_keyword = self._normalize_text(keyword)
        if not normalized_keyword:
            return
        self._intent_rules[normalized_keyword] = intent
        logger.info(
            "Registered intent rule: '%s' -> '%s'",
            keyword,
            intent,
        )

    def clear_intent_cache(self) -> None:
        """清理路由缓存（测试和热更新场景）。"""
        self._intent_cache.clear()

    @staticmethod
    def _normalize_text(text: str) -> str:
        if not text:
            return ""
        normalized = text.strip().lower()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    def _remember_intent_cache(self, normalized_input: str, intent: str) -> None:
        if not self.enable_intent_cache:
            return
        self._intent_cache[normalized_input] = intent
        self._intent_cache.move_to_end(normalized_input)
        while len(self._intent_cache) > self.intent_cache_size:
            self._intent_cache.popitem(last=False)

    def _intent_matches_input(self, intent: str, normalized_input: str) -> bool:
        normalized_intent = self._normalize_text(intent).replace("_", " ")

        if normalized_intent and normalized_intent in normalized_input:
            return True

        tokens = [
            token for token in re.split(r"[_\s-]+", normalized_intent)
            if len(token) >= 2
        ]
        if tokens and all(token in normalized_input for token in tokens):
            return True

        metadata = self.intent_registry.get_intent_metadata(intent) or {}
        meta_payload = metadata.get("metadata", {})
        keywords = meta_payload.get("keywords", [])
        if isinstance(keywords, list):
            for keyword in keywords:
                if self._normalize_text(str(keyword)) in normalized_input:
                    return True

        return False

    def _parse_intent_by_rules(self, normalized_input: str) -> Optional[str]:
        if not self.enable_rule_routing:
            return None

        all_intents = set(self.intent_registry.list_intents())

        # Explicit keyword -> intent mapping has highest priority
        for keyword, mapped_intent in self._intent_rules.items():
            if keyword and keyword in normalized_input:
                if mapped_intent in all_intents:
                    return mapped_intent
                logger.debug(
                    "Intent rule matched keyword '%s' but intent '%s' is not registered",
                    keyword,
                    mapped_intent,
                )

        # Fallback deterministic match from registered intent names / metadata keywords
        for intent in sorted(all_intents, key=len, reverse=True):
            if self._intent_matches_input(intent, normalized_input):
                return intent

        return None
    
    def route_input(
        self,
        user_input: str,
        context: Optional[RunContext] = None
    ) -> Optional[HandoffResult]:
        """
        路由用户输入到目标 Agent。
        
        这是 Router 的核心方法：
        1. 解析用户意图
        2. 查找目标 Agent
        3. 返回 HandoffResult
        
        Args:
            user_input: User input text
            context: Optional run context
            
        Returns:
            HandoffResult or None if routing failed
        """
        # 1. 解析意图
        intent = self._parse_intent(user_input, context)
        
        if not intent:
            logger.warning(f"Could not parse intent from input: {user_input}")
            return None
        
        # 2. 查找目标 Agent
        target_agent = self.intent_registry.get_agent(intent)
        
        if not target_agent:
            # 尝试通过能力匹配
            target_agent = self._find_agent_by_intent(intent)
        
        if not target_agent:
            # 使用回退 Agent
            logger.warning(
                f"No agent found for intent '{intent}', "
                f"using fallback: {self.fallback_agent}"
            )
            target_agent = self.fallback_agent
        
        # 3. 构造 HandoffResult
        handoff = HandoffResult(
            target_agent=target_agent,
            intent=intent,
            payload={
                "user_input": user_input,
                "original_intent": intent,
                "routing_agent": self.name
            },
            reason=HandoffReason.INTENT_CHANGE,
            priority=50  # Router handoffs have high priority
        )
        
        logger.info(
            f"Router: '{user_input}' -> '{target_agent}' "
            f"(intent={intent})"
        )
        
        return handoff
    
    def _parse_intent(
        self,
        user_input: str,
        context: Optional[RunContext]
    ) -> Optional[str]:
        """
        解析用户意图。
        
        默认实现使用 LLM 解析意图。
        子类可以覆盖此方法使用自定义解析逻辑。
        
        Args:
            user_input: User input text
            context: Optional run context
            
        Returns:
            Intent string or None
        """
        normalized_input = self._normalize_text(user_input)
        if not normalized_input:
            return None

        # Rule layer: hit keyword mapping / deterministic intent matching first.
        rule_intent = self._parse_intent_by_rules(normalized_input)
        if rule_intent:
            self._rule_hit_count += 1
            self._remember_intent_cache(normalized_input, rule_intent)
            logger.debug("Parsed intent via rules: %s", rule_intent)
            return rule_intent

        # Cache layer: avoid repeated LLM calls for repeated utterances.
        if self.enable_intent_cache and normalized_input in self._intent_cache:
            cached_intent = self._intent_cache[normalized_input]
            self._intent_cache.move_to_end(normalized_input)
            self._cache_hit_count += 1
            logger.debug("Parsed intent via cache: %s", cached_intent)
            return cached_intent

        try:
            # 使用 LLM 解析意图
            # 构造 prompt
            prompt = self._build_intent_prompt(user_input)

            # 调用LLM
            self._llm_call_count += 1
            llm_response = self.llm.chat(
                messages=[
                    {"role": "system", "content": "You are an intent classifier."},
                    {"role": "user", "content": prompt}
                ]
            )
            response_content = getattr(llm_response, "content", llm_response)
            intent = self._extract_intent(str(response_content))
            
            if intent:
                self._remember_intent_cache(normalized_input, intent)
                logger.debug(f"Parsed intent: {intent} from input: {user_input}")
                return intent
            
            return None
            
        except Exception as e:
            self._llm_failure_count += 1
            logger.error(f"Failed to parse intent: {e}")
            return None
    
    def _build_intent_prompt(self, user_input: str) -> str:
        """
        构造意图解析的 prompt。
        
        Args:
            user_input: User input text
            
        Returns:
            Prompt string
        """
        # 获取所有注册的意图
        intents = self.intent_registry.list_intents()
        intents_str = ", ".join(intents) if intents else "general_assistant"
        
        prompt = f"""You are an intent classifier. Classify the user's intent.

Available intents: {intents_str}

User input: {user_input}

Respond with ONLY the intent name. If none matches, respond with "general_assistant".

Example:
Input: "导航回家"
Intent: navigate_home

Input: "播放音乐"
Intent: play_music

Now classify:
Intent:"""

        return prompt
    
    def _extract_intent(self, llm_response: str) -> Optional[str]:
        """
        从 LLM 响应中提取意图。
        
        Args:
            llm_response: LLM response text
            
        Returns:
            Intent string or None
        """
        # 清理响应
        intent = llm_response.strip()
        
        # 移除常见的前缀
        prefixes = ["Intent:", "intent:", "The intent is:", "Intent is:"]
        for prefix in prefixes:
            if intent.lower().startswith(prefix.lower()):
                intent = intent[len(prefix):].strip()
                break
        
        # 验证意图是否存在
        all_intents = self.intent_registry.list_intents()
        if intent in all_intents:
            return intent
        
        # 如果意图不存在，返回 general_assistant
        logger.debug(
            f"Intent '{intent}' not in registry, "
            f"returning general_assistant"
        )
        return "general_assistant"
    
    def _find_agent_by_intent(self, intent: str) -> Optional[str]:
        """
        根据意图查找 Agent（通过能力匹配）。
        
        这是回退机制，当直接意图映射不存在时使用。
        
        Args:
            intent: Intent string
            
        Returns:
            Agent name or None
        """
        # 尝试通过能力匹配
        return self.intent_registry.find_agent_by_capability(intent)
    
    def get_agent_for_capability(self, capability: str) -> Optional[str]:
        """
        获取能够处理特定能力的 Agent。
        
        用于动态 Agent 发现。
        
        Args:
            capability: Capability name
            
        Returns:
            Agent name or None
        """
        return self.intent_registry.find_agent_by_capability(capability)
    
    def list_available_capabilities(self) -> Dict[str, List[str]]:
        """
        列出所有可用能力。
        
        Returns:
            Dictionary mapping agent names to capabilities
        """
        return dict(self._agent_capabilities)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取路由统计信息。
        
        Returns:
            Statistics dictionary
        """
        return {
            "intents_registered": len(self.intent_registry.list_intents()),
            "agents_with_capabilities": len(self._agent_capabilities),
            "rule_routing_enabled": self.enable_rule_routing,
            "configured_rules": len(self._intent_rules),
            "intent_cache_enabled": self.enable_intent_cache,
            "intent_cache_size": self.intent_cache_size,
            "intent_cache_entries": len(self._intent_cache),
            "rule_hit_count": self._rule_hit_count,
            "cache_hit_count": self._cache_hit_count,
            "llm_call_count": self._llm_call_count,
            "llm_failure_count": self._llm_failure_count,
            "handoff_stats": self.handoff_coordinator.get_statistics()
        }
    
    # ============ Agent Lifecycle Methods ============
    
    def run_step(
        self,
        memory: Optional[Any] = None,
        context: Optional[RunContext] = None
    ) -> Optional[RunContext]:
        """
        执行路由步骤。
        
        Router Agent 的 run_step 逻辑：
        1. 从 memory 获取用户输入
        2. 路由到目标 Agent
        3. 返回 HandoffResult
        
        Args:
            memory: Memory with user_input
            context: Optional existing context
            
        Returns:
            Updated context or None
        """
        # Initialize context if needed
        if context is None:
            if self._current_context is None:
                context = RunContext(
                    initial_state=self.initial_state,
                    state=self.initial_state,
                    memory=memory or Memory()
                )
                self._current_context = context
            else:
                context = self._current_context
        
        # 获取用户输入
        user_input = context.memory.get("user_input", "")
        
        if not user_input:
            # 没有输入，等待
            return context
        
        # 路由输入
        handoff = self.route_input(user_input, context)
        
        if handoff and self.orchestrator:
            # 执行 Handoff
            success = self.handoff_coordinator.execute_handoff(
                from_agent=self.name,
                handoff_result=handoff,
                orchestrator=self.orchestrator,
                context=context.memory.to_dict()
            )
            
            # 清除用户输入（已处理）
            context.memory.set("user_input", "")
            
            # 记录路由历史
            context.add_step(
                action=None,
                action_inputs={},
                action_outputs={"routed_to": handoff.target_agent},
                next_state=context.state,
                reasoning=f"Routed to {handoff.target_agent}",
                metadata={
                    "routed_intent": handoff.intent,
                    "routed_agent": handoff.target_agent,
                    "handoff_success": success
                }
            )
            
            # Router 完成任务，标记为 inactive
            if self.orchestrator:
                self.orchestrator.mark_inactive(self.name)
        else:
            # 路由失败，记录错误
            logger.error(f"Router failed to route input: {user_input}")
            context.metadata["error"] = "routing_failed"
        
        return context
    
    # ============ Registration Helpers ============
    
    def register_intents_from_config(
        self,
        config: Dict[str, Dict[str, Any]]
    ) -> None:
        """
        从配置批量注册意图。
        
        Args:
            config: Dictionary mapping agent names to their config
                     Example:
                     {
                         "navigation_agent": {
                             "intents": ["navigate_home", "navigate_work"],
                             "capabilities": ["navigation", "route_planning"]
                         },
                         "media_agent": {
                             "intents": ["play_music", "pause_music"],
                             "capabilities": ["media_control"]
                         }
                     }
        """
        for agent_name, agent_config in config.items():
            intents = agent_config.get("intents", [])
            capabilities = agent_config.get("capabilities", [])
            intent_keywords = agent_config.get("intent_keywords", {})
            intent_rules = agent_config.get("intent_rules", {})
            
            # 注册意图
            for intent in intents:
                metadata = {"capabilities": capabilities}
                keywords = intent_keywords.get(intent, [])
                if keywords:
                    metadata["keywords"] = list(keywords)
                self.intent_registry.register_intent(
                    intent=intent,
                    agent_name=agent_name,
                    metadata=metadata
                )
            
            # 注册能力
            if capabilities:
                self.register_agent_capability(agent_name, capabilities)

            # 注册规则层映射
            if isinstance(intent_rules, dict):
                for keyword, mapped_intent in intent_rules.items():
                    self.register_intent_rule(keyword, mapped_intent)
            
            logger.info(
                f"Registered {len(intents)} intents, {len(capabilities)} "
                f"capabilities, {len(intent_rules) if isinstance(intent_rules, dict) else 0} "
                f"intent rules for '{agent_name}'"
            )
