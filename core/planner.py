"""
Core planning engine.

This module implements PlannerEngine, which is responsible for:
- Interacting with the LLM.
- Filtering available actions.
- Validating state transitions.
- Producing a single next-step decision.

PlannerEngine responsibilities:
- Enforce FSM constraints.
- Enforce action preconditions.
- Enforce data completeness logic.
- Act as the only component allowed to call the LLM.

What the planner does NOT do:
- Execute tools.
- Modify memory directly.
- Handle retries or side effects.

This separation ensures:
- Deterministic execution layer.
- Auditable decision logic.
"""

from typing import Any, Dict, List, Optional, Callable

import threading
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

from .action import Action, ActionSpec
from .state import AgentState
from .memory import Memory
from .completeness import CompletenessEvaluator, CompletenessReport
from .transition import TransitionGuard
from .exceptions import PlanningError, TransitionError
from agent_sdk.llm.base import BaseLLM
from agent_sdk.policy.action_filter import ActionFilter
from agent_sdk.policy.fallback import FallbackPolicy

logger = logging.getLogger(__name__)


@dataclass
class DeterministicRule:
    """
    Define a deterministic routing (short-circuit) rule.
    
    This rule enables fast-path execution by bypassing LLM calls
    for standard operating procedures (SOPs) with predictable outcomes.
    
    改进：添加内部使用字段 _insertion_id 用于确定性排序
    """
    
    from_state: AgentState
    """The state from which this rule applies"""
    
    condition: Callable[[Dict[str, Any]], bool]
    """Condition function that returns True if rule should be triggered"""
    
    action_name: Optional[str]
    """Name of the action to execute (None if only transitioning state)"""
    
    next_state: AgentState
    """The state to transition to after executing this rule"""
    
    action_inputs_extractor: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    """Function to extract action inputs from memory (optional)"""
    
    reasoning: str = "Executed via deterministic SOP rule."
    """Explanation for why this rule was triggered (used for logging)"""
    
    priority: int = 0
    """Rule priority (higher values take precedence)"""
    
    # 内部使用字段（由 Router 设置）
    _insertion_id: int = 0
    """Internal: Unique insertion order for deterministic tie-breaking"""


@dataclass
class ValidationResult:
    """
    Result of rule validation.
    
    Attributes:
        is_valid: True if no errors were found
        errors: List of error messages (must be fixed)
        warnings: List of warning messages (should be addressed)
        info: List of informational messages (optimization suggestions)
    """
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    info: List[str]
    
    def has_errors(self) -> bool:
        """Check if there are any errors."""
        return len(self.errors) > 0
    
    def has_warnings(self) -> bool:
        """Check if there are any warnings."""
        return len(self.warnings) > 0
    
    def summary(self) -> str:
        """Get a summary of validation results."""
        lines = [f"Validation Result: {'✓ PASSED' if self.is_valid else '✗ FAILED'}"]
        
        if self.errors:
            lines.append(f"\n❌ Errors ({len(self.errors)}):")
            for error in self.errors:
                lines.append(f"  {error}")
        
        if self.warnings:
            lines.append(f"\n⚠️ Warnings ({len(self.warnings)}):")
            for warning in self.warnings:
                lines.append(f"  {warning}")
        
        if self.info:
            lines.append(f"\nℹ️ Info ({len(self.info)}):")
            for info_msg in self.info:
                lines.append(f"  {info_msg}")
        
        return "\n".join(lines)


class DeterministicRouter:
    """
    Deterministic router for managing and matching SOP rules.
    
    This router enables fast-path execution by checking deterministic rules
    before consulting LLM, dramatically reducing latency for common
    scenarios like HITL confirmations and fixed workflows.
    
    改进：添加线程安全、规则索引、冲突检测 特性
    """
    
    def __init__(self, transition_guard: Optional[TransitionGuard] = None):
        """Initialize the deterministic router."""
        self._rules: List[DeterministicRule] = []
        self._stats: Dict[str, int] = {}
        self._rule_index: Dict[str, List[DeterministicRule]] = {}  # {from_state.name: [rules]}
        self._rule_counter: int = 0  # 自增计数器，用于生成 _insertion_id
        self._lock = threading.RLock()  # 线程安全锁
        self._transition_guard: Optional[TransitionGuard] = None
        self._rebuild_rule_index()
        if transition_guard is not None:
            self.set_transition_guard(transition_guard, validate_existing=True)

    def has_transition_guard(self) -> bool:
        """Whether transition guard is attached for registration-time validation."""
        return self._transition_guard is not None

    def set_transition_guard(
        self,
        transition_guard: TransitionGuard,
        validate_existing: bool = True
    ) -> None:
        """
        Attach transition guard for registration-time rule prevalidation.

        Args:
            transition_guard: Guard used to prevalidate from->to transitions
            validate_existing: Whether to validate all existing rules immediately

        Raises:
            ValueError: If existing rules contain invalid transitions
        """
        with self._lock:
            self._transition_guard = transition_guard
            if not validate_existing:
                return
            invalid_rules = []
            for rule in self._rules:
                try:
                    self._transition_guard.validate(rule.from_state, rule.next_state)
                except TransitionError as e:
                    invalid_rules.append(
                        f"{rule.from_state.name} -> {rule.next_state.name}: {str(e)}"
                    )
            if invalid_rules:
                raise ValueError(
                    "DeterministicRouter existing rules contain invalid transitions:\n"
                    + "\n".join(invalid_rules)
                )
    
    def _rebuild_rule_index(self) -> None:
        """
        Rebuild the rule index for faster lookups.
        
        将 O(N) 的规则查找优化到 O(K)，其中 K 是单一状态下的规则数。
        """
        self._rule_index = {}
        for rule in self._rules:
            state_name = rule.from_state.name
            if state_name not in self._rule_index:
                self._rule_index[state_name] = []
            self._rule_index[state_name].append(rule)
    
    def _detect_priority_conflicts(self, new_rule: DeterministicRule) -> List[str]:
        """
        Detect priority conflicts between a new rule and existing rules.
        
        改进：移除危险的黑盒试探，仅基于 (State, Priority) 进行严格检查。
        这符合"Fail-Fast"的设计原则，将条件互斥的责任明确交给开发者。
        
        检测类型：
        1. 优先级冲突：Same state + same priority
        2. 语义冲突：Same state + same action but different next_state
        
        Args:
            new_rule: The rule to check for conflicts
            
        Returns:
            List of conflict descriptions (empty if no conflicts)
        """
        conflicts = []
        
        # 查找相同状态的现有规则
        same_state_rules = [
            r for r in self._rules
            if r.from_state == new_rule.from_state
        ]
        
        for existing_rule in same_state_rules:
            # Type 1: 优先级冲突（严格检查）
            if existing_rule.priority == new_rule.priority:
                conflicts.append(
                    f"  - Priority Conflict with existing rule:\n"
                    f"    Existing: {existing_rule.from_state.name} -> {existing_rule.next_state.name} "
                    f"(priority={existing_rule.priority}, id={existing_rule._insertion_id})\n"
                    f"    New: {new_rule.from_state.name} -> {new_rule.next_state.name} "
                    f"(priority={new_rule.priority})\n"
                    f"    ✗ Issue: Same (state, priority) causes non-deterministic behavior\n"
                    f"    Solution: Use different priorities or ensure conditions are mutually exclusive."
                )
            
            # Type 2: 语义冲突（相同动作，不同下一状态）
            if (existing_rule.action_name == new_rule.action_name and 
                existing_rule.action_name is not None and
                existing_rule.next_state != new_rule.next_state):
                conflicts.append(
                    f"  - Semantic Conflict with existing rule:\n"
                    f"    Existing: {existing_rule.from_state.name} -> {existing_rule.next_state.name} "
                    f"(action={existing_rule.action_name}, priority={existing_rule.priority})\n"
                    f"    New: {new_rule.from_state.name} -> {new_rule.next_state.name} "
                    f"(action={new_rule.action_name}, priority={new_rule.priority})\n"
                    f"    ⚠️ Issue: Same action leads to different next states\n"
                    f"    Solution: Use different actions or ensure priorities clearly distinguish behavior."
                )
        
        return conflicts
    
    def _detect_cycles(self) -> List[str]:
        """
        Detect circular dependencies in state transitions.
        
        Returns:
            List of cycle descriptions
        """
        cycles = []
        
        # Build transition graph
        graph = {}
        for rule in self._rules:
            from_state = rule.from_state
            to_state = rule.next_state
            
            if from_state not in graph:
                graph[from_state] = []
            graph[from_state].append(to_state)
        
        # Detect cycles using DFS
        visited = set()
        rec_stack = set()
        
        def dfs(node, path):
            visited.add(node)
            rec_stack.add(node)
            
            if node in graph:
                for neighbor in graph[node]:
                    if neighbor not in visited:
                        if dfs(neighbor, path + [neighbor]):
                            return True
                    elif neighbor in rec_stack:
                        # Found a cycle
                        cycle_path = path + [neighbor]
                        cycles.append(
                            " -> ".join([s.name for s in cycle_path])
                        )
                        return True
            
            rec_stack.remove(node)
            return False
        
        for state in graph:
            if state not in visited:
                dfs(state, [state])
        
        return cycles
    
    def _find_unreachable_rules(self) -> List[str]:
        """
        Find rules that may never be matched.
        
        改进：简化检测逻辑，仅检查被高优先级规则阴影的情况。
        
        This is a heuristic analysis. A rule may be unreachable if:
        1. It's shadowed by higher-priority rules in the same state
        
        Returns:
            List of unreachable rule descriptions
        """
        unreachable = []
        
        # Group rules by from_state
        rules_by_state = {}
        for i, rule in enumerate(self._rules):
            if rule.from_state not in rules_by_state:
                rules_by_state[rule.from_state] = []
            rules_by_state[rule.from_state].append((i, rule))
        
        # For each state, check if lower priority rules are shadowed
        for state, rules in rules_by_state.items():
            # Sort by priority (descending) and insertion order
            sorted_rules = sorted(rules, key=lambda x: (-x[1].priority, x[1]._insertion_id))
            
            for i in range(1, len(sorted_rules)):
                idx, rule = sorted_rules[i]
                higher_priority_rule = sorted_rules[i-1][1]
                
                # 如果高优先级规则的条件总是 True，则低优先级规则永远不会被触发
                # 注意：这里不做黑盒试探，只是警告开发者注意
                unreachable.append(
                    f"Rule {idx} ({state.name} -> {rule.next_state.name}, priority={rule.priority}) "
                    f"may be shadowed by higher priority rule "
                    f"({state.name} -> {higher_priority_rule.next_state.name}, priority={higher_priority_rule.priority}). "
                    f"Ensure conditions are mutually exclusive if both rules should be active."
                )
        
        return unreachable
    
    def _validate_priority_hierarchy(self) -> List[str]:
        """
        Validate priority hierarchy and provide suggestions.
        
        Returns:
            List of hierarchy observations/suggestions
        """
        observations = []
        
        # Group rules by from_state
        rules_by_state = {}
        for rule in self._rules:
            if rule.from_state not in rules_by_state:
                rules_by_state[rule.from_state] = []
            rules_by_state[rule.from_state].append(rule)
        
        # Check each state
        for state, rules in rules_by_state.items():
            if len(rules) > 5:
                observations.append(
                    f"State {state.name} has {len(rules)} rules. "
                    f"Consider refactoring to reduce complexity."
                )
            
            # Check priority distribution
            priorities = [r.priority for r in rules]
            if len(set(priorities)) < len(priorities):
                observations.append(
                    f"State {state.name} has {len(priorities) - len(set(priorities))} "
                    f"duplicate priorities. Consider using unique priorities."
                )
        
        return observations
    
    def add_rule(self, rule: DeterministicRule, allow_conflicts: bool = False) -> None:
        """
        Register a routing rule with conflict detection (thread-safe).
        
        This method now performs comprehensive conflict checking before adding a rule:
        1. Checks for priority conflicts with existing rules in the same state
        2. Validates rule semantics
        3. Uses strict (State, Priority) tuple for conflict detection
        
        Args:
            rule: The deterministic rule to add
            allow_conflicts: If True, allows adding conflicting rules (not recommended)
            
        Raises:
            ValueError: If rule conflicts with existing rules and allow_conflicts=False
            
        Example:
            >>> router.add_rule(
            ...     DeterministicRule(
            ...         from_state=NavState.IDLE,
            ...         condition=lambda m: m.get("intent") == "navigate",
            ...         action_name="search_poi",
            ...         next_state=NavState.SEARCHING_POI,
            ...         priority=10
            ...     )
            ... )
        """
        with self._lock:  # 线程安全保护
            # Step-4: 注册期做状态转移预校验，禁止把非法规则写入运行时
            if self._transition_guard is not None:
                try:
                    self._transition_guard.validate(rule.from_state, rule.next_state)
                except TransitionError as e:
                    raise ValueError(
                        f"Invalid deterministic rule transition at registration: "
                        f"{rule.from_state.name} -> {rule.next_state.name}. {str(e)}"
                    ) from e

            # Step 1: 检查与现有规则的冲突（简化版：仅检查 State + Priority）
            conflicts = self._detect_priority_conflicts(rule)
            
            if conflicts and not allow_conflicts:
                conflict_details = "\n".join(conflicts)
                raise ValueError(
                    f"Rule conflict detected when adding rule:\n"
                    f"  From State: {rule.from_state.name}\n"
                    f"  Priority: {rule.priority}\n"
                    f"  Next State: {rule.next_state.name}\n"
                    f"\nConflicts:\n{conflict_details}\n"
                    f"✗ Rules with same (state, priority) are not allowed.\n"
                    f"  Solution: Use different priorities or mutually exclusive conditions.\n"
                    f"To override this check, set allow_conflicts=True (not recommended for production)."
                )
            
            # Step 2: 分配插入 ID（用于确定性排序）
            rule._insertion_id = self._rule_counter
            self._rule_counter += 1
            
            # Step 3: Log warning if conflicts exist but are allowed
            if conflicts:
                logger.warning(
                    f"⚠️ Adding conflicting rule (allow_conflicts=True):\n"
                    f"  New Rule: {rule.from_state.name} -> {rule.next_state.name} (priority={rule.priority})\n"
                    f"  Conflicts:\n" + "\n".join(conflicts)
                )
            
            # Step 4: 添加规则
            self._rules.append(rule)
            
            # Step 5: 重建规则索引
            self._rebuild_rule_index()
    
    def match(
        self, 
        current_state: AgentState, 
        memory: Dict[str, Any],
        warn_on_multiple_matches: bool = True
    ) -> Optional[DeterministicRule]:
        """
        Match current state and memory against all rules with conflict awareness (thread-safe).
        
        改进：
        1. 使用 _rule_index 进行 O(K) 快速查找（K 为单一状态下的规则数）
        2. 使用 _insertion_id 进行 O(1) 的确定性排序，替代 O(N) 的 list.index()
        3. 添加线程锁保护
        
        Args:
            current_state: Current FSM state
            memory: Current memory dictionary
            warn_on_multiple_matches: If True, log warning when multiple rules match
            
        Returns:
            Matched rule with highest priority, or None if no match
        """
        with self._lock:  # 线程安全保护
            # Step 1: 使用索引快速查找相同状态的规则
            state_name = current_state.name
            same_state_rules = self._rule_index.get(state_name, [])
            
            # Step 2: 执行条件匹配
            matched_rules = [
                rule for rule in same_state_rules
                if rule.condition(memory)
            ]
            
            if matched_rules:
                # Warn if multiple rules matched
                if warn_on_multiple_matches and len(matched_rules) > 1:
                    logger.warning(
                        f"⚠️ Multiple rules matched for state {state_name}:\n" +
                        "\n".join([
                            f"  - {r.from_state.name} -> {r.next_state.name} "
                            f"(priority={r.priority}, id={r._insertion_id})"
                            for r in matched_rules
                        ]) +
                        f"\nSelected: {matched_rules[0].from_state.name} -> "
                        f"{matched_rules[0].next_state.name} (priority={matched_rules[0].priority}, "
                        f"id={matched_rules[0]._insertion_id})"
                    )
                
                # Step 3: 检查优先级冲突（理论上应该在 add_rule 时就被阻止）
                priorities = [r.priority for r in matched_rules]
                if len(set(priorities)) < len(matched_rules):
                    # Multiple rules with same priority matched
                    # 这是一个严重的运行时错误，说明配置有漏洞
                    logger.error(
                        f"❌ CRITICAL: Priority conflict detected at runtime: "
                        f"State {state_name} has multiple matching rules with same priority. "
                        f"This should have been caught during rule validation! "
                        f"Using tie-breaker based on insertion order."
                    )
                
                # Step 4: 确定性排序（优先级降序 + 插入顺序升序）
                # 改进：使用 _insertion_id 替代 list.index()，从 O(N) 降到 O(1)
                matched_rules.sort(key=lambda r: (-r.priority, r._insertion_id))
                
                # Step 5: 返回最高优先级的规则
                matched_rule = matched_rules[0]
                
                # Track statistics
                key = f"{matched_rule.from_state.name} -> {matched_rule.next_state.name}"
                self._stats[key] = self._stats.get(key, 0) + 1
                
                return matched_rule
            
            return None
    
    def validate_rules(self, available_actions: List[ActionSpec]) -> ValidationResult:
        """
        Comprehensive validation of all rules.
        
        改进：将循环依赖检测从 Error 降级为 Warning，因为某些业务场景下的循环是合理的。
        
        This method performs multiple validation checks:
        1. Action availability check (existing functionality)
        2. Rule conflict detection (new)
        3. Circular dependency detection (new, downgraded to warning)
        4. Unreachable rules detection (new)
        5. Priority hierarchy validation (new)
        
        Args:
            available_actions: List of available action specifications
            
        Returns:
            ValidationResult with detailed validation information
            
        Example:
            >>> result = router.validate_rules(available_actions)
            >>> if not result.is_valid:
            ...     print("Validation errors:")
            ...     for error in result.errors:
            ...         print(f"  - {error}")
        """
        with self._lock:  # 🔒 线程安全保护
            errors = []
            warnings = []
            info = []
            
            action_names = {a.name for a in available_actions}
            
            # Check 1: Action availability (existing)
            for rule in self._rules:
                if rule.action_name and rule.action_name not in action_names:
                    errors.append(
                        f"Rule for {rule.from_state.name} requires action "
                        f"'{rule.action_name}' which is not available"
                    )
            
            # Check 2: Rule conflicts (new - strict)
            for i, rule1 in enumerate(self._rules):
                for rule2 in self._rules[i+1:]:
                    if rule1.from_state == rule2.from_state:
                        if rule1.priority == rule2.priority:
                            errors.append(
                                f"Priority conflict: {rule1.from_state.name} has multiple rules "
                                f"with priority {rule1.priority} (rules {i} and {i+1}). "
                                f"Use different priorities to ensure deterministic behavior."
                            )
            
            # Check 3: Circular dependencies (downgraded to warning)
            cycles = self._detect_cycles()
            if cycles:
                warnings.append(
                    f"Circular dependencies detected in state transitions:\n" +
                    "\n".join(cycles) +
                    f"\n⚠️ Some cycles may be intentional (e.g., retry flows). "
                    f"Please verify these are expected in your business logic."
                )
            
            # Check 4: Unreachable rules (new)
            unreachable = self._find_unreachable_rules()
            if unreachable:
                warnings.append(
                    f"Potentially unreachable rules:\n" +
                    "\n".join(unreachable)
                )
            
            # Check 5: Priority hierarchy (new)
            hierarchy_issues = self._validate_priority_hierarchy()
            if hierarchy_issues:
                info.append(
                    f"Priority hierarchy observations:\n" +
                    "\n".join(hierarchy_issues)
                )
            
            return ValidationResult(
                is_valid=len(errors) == 0,
                errors=errors,
                warnings=warnings,
                info=info
            )
    
    def get_stats(self) -> Dict[str, int]:
        """
        Get rule matching statistics.
        
        Returns:
            Dictionary mapping state transitions to match counts
        """
        with self._lock:  # 线程安全保护
            return dict(self._stats)
    
    def get_rule_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive rule statistics.
        
        Returns:
            Dictionary with rule statistics
        """
        with self._lock:  # 线程安全保护
            # Group by state
            rules_by_state = {}
            for rule in self._rules:
                state_name = rule.from_state.name
                if state_name not in rules_by_state:
                    rules_by_state[state_name] = []
                rules_by_state[state_name].append(rule)
            
            # Calculate statistics
            stats = {
                "total_rules": len(self._rules),
                "states": len(rules_by_state),
                "rules_by_state": {
                    state: {
                        "count": len(rules),
                        "priorities": sorted(list(set(r.priority for r in rules)), reverse=True),
                        "transition_counts": {
                            f"{r.next_state.name}": self._stats.get(
                                f"{state} -> {r.next_state.name}", 0
                            )
                            for r in rules
                        }
                    }
                    for state, rules in rules_by_state.items()
                },
                "match_stats": dict(self._stats)
            }
            
            return stats
    
    def visualize_rule_graph(self) -> str:
        """
        Generate a visual representation of the rule graph.
        
        Returns:
            Mermaid graph definition
        """
        with self._lock:  # 线程安全保护
            lines = ["graph LR"]
            
            # Group rules by priority
            rules_by_priority = {}
            for rule in self._rules:
                if rule.priority not in rules_by_priority:
                    rules_by_priority[rule.priority] = []
                rules_by_priority[rule.priority].append(rule)
            
            # Add nodes
            for priority, rules in sorted(rules_by_priority.items(), key=lambda x: -x[0]):
                for rule in rules:
                    label = f"{rule.from_state.name} --> {rule.next_state.name}"
                    if rule.action_name:
                        label += f"\\n({rule.action_name})"
                    lines.append(f"  {rule.from_state.name}({rule.from_state.name}) -->|P{priority}| {rule.next_state.name}({rule.next_state.name})")
            
            return "\n".join(lines)


@dataclass
class PlanningResult:
    """
    Result of a planning operation.
    """
    
    action: Optional[Action]
    """The selected action to execute, or None if done"""
    
    next_state: Optional[AgentState]
    """The next FSM state after executing the action"""
    
    reasoning: str
    """Explanation of the planning decision"""
    
    metadata: Dict[str, Any]
    """Additional planning metadata"""
    
    def is_done(self) -> bool:
        """Check if planning indicates task is complete."""
        return self.action is None


class BasePlanner(ABC):
    """
    Abstract base class for planners.
    
    Concrete implementations define how to plan the next action
    given the current state and memory.
    """
    
    @abstractmethod
    def plan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        """
        Plan the next action to execute.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            available_actions: List of available action specifications
            
        Returns:
            PlanningResult with the selected action and next state
        """
        pass


class PlannerEngine:
    """
    Main planning engine that coordinates all planning logic.
    
    This engine integrates LLM calls with deterministic constraints
    to produce safe and validated planning decisions.
    """
    
    def __init__(
        self,
        llm: BaseLLM,
        transition_guard: TransitionGuard,
        completeness_evaluator: Optional[CompletenessEvaluator] = None,
        action_filter: Optional[ActionFilter] = None,
        fallback_policy: Optional[FallbackPolicy] = None,
        deterministic_router: Optional[DeterministicRouter] = None
    ):
        """
        Initialize the planner engine.
        
        Args:
            llm: The LLM interface to use for planning
            transition_guard: Guard for validating state transitions
            completeness_evaluator: Optional evaluator for data completeness
            action_filter: Optional filter for restricting available actions
            fallback_policy: Optional policy for handling planning failures
            deterministic_router: Optional router for deterministic shortcuts
        """
        self.llm = llm
        self.transition_guard = transition_guard
        self.completeness_evaluator = completeness_evaluator
        self.action_filter = action_filter
        self.fallback_policy = fallback_policy
        self.deterministic_router = deterministic_router
        if self.deterministic_router is not None:
            # Step-4: Router 必须在注册期绑定 TransitionGuard 做预校验
            self.deterministic_router.set_transition_guard(
                transition_guard,
                validate_existing=True
            )
    
    def plan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        """
        Plan the next action with full validation.
        
        This method:
        1. Filters available actions based on preconditions
        2. Evaluates data completeness
        3. Checks deterministic router for shortcuts
        4. Consults the LLM for decision
        5. Validates the proposed state transition
        6. Applies fallback if needed
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            available_actions: List of available action specifications
            
        Returns:
            PlanningResult with validated action and next state
        """
        # Convert memory to dict for easier access
        memory_dict = memory.to_dict()
        
        # Step 1: Filter actions based on preconditions
        valid_actions = self._filter_actions(available_actions, memory_dict)
        
        # ==========================================
        # Step 2: Check deterministic router for shortcuts
        # ==========================================
        if self.deterministic_router:
            matched_rule = self.deterministic_router.match(current_state, memory_dict)
            if matched_rule:
                target_action = None
                
                # If the rule specifies an action to execute
                if matched_rule.action_name:
                    # Ensure the action is in the available whitelist
                    spec = next((a for a in valid_actions if a.name == matched_rule.action_name), None)
                    if not spec:
                        raise PlanningError(
                            f"Deterministic route requires action '{matched_rule.action_name}', "
                            f"but it is not available"
                        )
                    
                    # Dynamically extract parameters
                    inputs = {}
                    if matched_rule.action_inputs_extractor:
                        inputs = matched_rule.action_inputs_extractor(memory_dict)
                        
                    target_action = Action(spec=spec, inputs=inputs)
                
                # Step-4: 快路径仍强制过 TransitionGuard，且不允许 fallback 兜底补救
                if matched_rule.next_state:
                    self._validate_transition_strict(
                        current_state,
                        matched_rule.next_state,
                    )
                
                # 🚀 Ultra-fast return, perfectly bypassing LLM!
                return PlanningResult(
                    action=target_action,
                    next_state=matched_rule.next_state,
                    reasoning=f"[SOP Router] {matched_rule.reasoning}",
                    metadata={
                        "deterministic_routed": True,
                        "rule_action": matched_rule.action_name
                    }
                )
        
        # ==========================================
        # Step 3: Evaluate data completeness
        # ==========================================
        completeness = self._evaluate_completeness(current_state, memory_dict)
        
        # ==========================================
        # Step 4: Get planning decision from LLM
        # ==========================================
        try:
            result = self._get_llm_decision(
                current_state,
                memory_dict,
                valid_actions,
                completeness
            )
        except Exception as e:
            # Apply fallback policy on LLM failure
            if self.fallback_policy:
                result = self.fallback_policy.on_planning_failure(
                    current_state,
                    memory_dict,
                    valid_actions,
                    str(e)
                )
            else:
                raise PlanningError(f"LLM planning failed: {str(e)}")
        
        # Step 5: Validate state transition
        if result.next_state:
            self._validate_transition(current_state, result.next_state, memory_dict)
        
        return result
    
    async def aplan(
        self,
        current_state: AgentState,
        memory: Memory,
        available_actions: List[ActionSpec]
    ) -> PlanningResult:
        """
        Plan next action asynchronously（架构级：原生异步链路）。
        
        直接 await LLM 的异步接口，无需判断 is_native_async。
        具体是真异步还是伪异步，由 LLM 实现类自行决定。
        
        这符合面向对象设计的里氏替换原则（LSP）和开闭原则（OCP）。
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            available_actions: List of available action specifications
            
        Returns:
            PlanningResult with validated action and next state
        """
        # Convert memory to dict for easier access
        memory_dict = memory.to_dict()
        
        # Step 1: Filter actions based on preconditions
        valid_actions = self._filter_actions(available_actions, memory_dict)
        
        # ==========================================
        # Step 2: Check deterministic router for shortcuts
        # ==========================================
        if self.deterministic_router:
            matched_rule = self.deterministic_router.match(current_state, memory_dict)
            if matched_rule:
                target_action = None
                
                # If rule specifies an action to execute
                if matched_rule.action_name:
                    # Ensure the action is in the available whitelist
                    spec = next((a for a in valid_actions if a.name == matched_rule.action_name), None)
                    if not spec:
                        raise PlanningError(
                            f"Deterministic route requires action '{matched_rule.action_name}', "
                            f"but it is not available"
                        )
                    
                    # Dynamically extract parameters
                    inputs = {}
                    if matched_rule.action_inputs_extractor:
                        inputs = matched_rule.action_inputs_extractor(memory_dict)
                        
                    target_action = Action(spec=spec, inputs=inputs)
                
                # Step-4: 快路径仍强制过 TransitionGuard，且不允许 fallback 兜底补救
                if matched_rule.next_state:
                    self._validate_transition_strict(
                        current_state,
                        matched_rule.next_state,
                    )
                
                # 🚀 Ultra-fast return, perfectly bypassing LLM!
                return PlanningResult(
                    action=target_action,
                    next_state=matched_rule.next_state,
                    reasoning=f"[SOP Router] {matched_rule.reasoning}",
                    metadata={
                        "deterministic_routed": True,
                        "rule_action": matched_rule.action_name
                    }
                )
        
        # ==========================================
        # Step 3: Evaluate data completeness
        # ==========================================
        completeness = self._evaluate_completeness(current_state, memory_dict)
        
        # ==========================================
        # Step 4: 直接 await LLM 的异步接口，无需判断 is_native_async
        # 具体是真异步还是伪异步，由 LLM 实现类自行决定
        # ==========================================
        try:
            result = await self.llm.aplan(
                self._build_planning_context(
                    current_state,
                    memory_dict,
                    valid_actions,
                    completeness
                )
            )
        except Exception as e:
            # Apply fallback policy on LLM failure
            if self.fallback_policy:
                result = self.fallback_policy.on_planning_failure(
                    current_state,
                    memory_dict,
                    valid_actions,
                    str(e)
                )
            else:
                raise PlanningError(f"LLM aplan failed: {str(e)}")
        
        # Step 5: Validate state transition
        if result.next_state:
            self._validate_transition(current_state, result.next_state, memory_dict)
        
        return result
    
    def _filter_actions(
        self,
        actions: List[ActionSpec],
        memory: Dict[str, Any]
    ) -> List[ActionSpec]:
        """
        Filter actions based on preconditions.
        
        Args:
            actions: List of action specifications
            memory: Current memory state
            
        Returns:
            List of actions that can be executed
        """
        # First check basic preconditions
        valid = [
            action for action in actions
            if action.check_precondition(memory)
        ]
        
        # Apply custom filter if provided
        if self.action_filter:
            valid = self.action_filter.filter(valid, memory)
        
        return valid
    
    def _evaluate_completeness(
        self,
        current_state: AgentState,
        memory: Dict[str, Any]
    ) -> Optional[CompletenessReport]:
        """
        Evaluate data completeness for current state.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            
        Returns:
            Completeness report if evaluator is configured, else None
        """
        if self.completeness_evaluator:
            return self.completeness_evaluator.evaluate(current_state, memory)
        return None
    
    def _get_llm_decision(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        completeness: Optional[CompletenessReport]
    ) -> PlanningResult:
        """
        Get planning decision from LLM.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            available_actions: List of available actions
            completeness: Data completeness report
            
        Returns:
            Planning result from LLM
        """
        # Build planning context
        context = self._build_planning_context(
            current_state,
            memory,
            available_actions,
            completeness
        )
        
        # Call LLM
        result = self.llm.plan(context)
        
        return result
    
    def _build_planning_context(
        self,
        current_state: AgentState,
        memory: Dict[str, Any],
        available_actions: List[ActionSpec],
        completeness: Optional[CompletenessReport]
    ) -> Dict[str, Any]:
        """
        Build context dictionary for LLM planning.
        
        Args:
            current_state: Current FSM state
            memory: Current memory state
            available_actions: List of available actions
            completeness: Data completeness report
            
        Returns:
            Context dictionary for LLM
        """
        # Get valid next states from transition guard
        valid_next_states = self.transition_guard.get_valid_next_states(current_state)
        
        context = {
            "current_state": current_state.name,
            "valid_next_states": [state.name for state in valid_next_states],
            "memory": memory,
            "available_actions": [
                {
                    "name": action.name,
                    "description": action.description,
                    "required_inputs": action.required_inputs,
                    "produces_outputs": action.produces_outputs
                }
                for action in available_actions
            ]
        }
        
        # Add completeness information if available
        if completeness:
            context["completeness"] = completeness.to_dict()
        
        return context
    
    def _validate_transition(
        self,
        current_state: AgentState,
        next_state: AgentState,
        memory: Dict[str, Any]
    ) -> None:
        """
        Validate a state transition.
        
        Args:
            current_state: Current FSM state
            next_state: Proposed next state
            memory: Current memory state
            
        Raises:
            TransitionError: If transition is invalid
        """
        try:
            self.transition_guard.validate(current_state, next_state)
        except TransitionError as e:
            # Apply fallback policy if available
            if self.fallback_policy:
                fallback_result = self.fallback_policy.on_invalid_transition(
                    current_state,
                    next_state,
                    memory,
                    str(e)
                )
                if fallback_result is not None:
                    return
            
            raise TransitionError(
                f"Invalid state transition {current_state.name} -> {next_state.name}: {str(e)}"
            )

    def _validate_transition_strict(
        self,
        current_state: AgentState,
        next_state: AgentState,
    ) -> None:
        """
        Strict transition validation without fallback recovery.

        Used by deterministic fast-path to enforce Step-4 guarantee:
        invalid deterministic transition must fail hard.
        """
        try:
            self.transition_guard.validate(current_state, next_state)
        except TransitionError as e:
            raise TransitionError(
                f"Invalid deterministic transition "
                f"{current_state.name} -> {next_state.name}: {str(e)}"
            )
