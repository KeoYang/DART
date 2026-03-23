"""
State transition validation and guarding.

This module provides the TransitionGuard, which enforces
合法状态转移 (legal state transitions) for an Agent FSM.

Responsibilities:
- Maintain a whitelist of valid state transitions.
- Prevent illegal jumps between unrelated states.
- Serve as a hard constraint for LLM planning results.

Why this exists:
- LLMs are probabilistic and may hallucinate invalid states.
- TransitionGuard provides deterministic safety guarantees.

Typical usage:
    valid_transitions = {
        StateA: [StateB, StateC],
        StateB: [StateD],
    }

    guard = TransitionGuard(valid_transitions)
    guard.validate(current_state, next_state)
"""

from typing import Any, Dict, List, Set, Optional, Callable
from .exceptions import TransitionError


class TransitionGuard:
    """
    Guard for validating legal state transitions.
    
    This class maintains a whitelist of valid state transitions
    and validates proposed transitions against this whitelist.
    """
    
    def __init__(
        self,
        valid_transitions: Optional[Dict[Any, List[Any]]] = None
    ):
        """
        Initialize the transition guard.
        
        Args:
            valid_transitions: Mapping from state to list of valid next states
        """
        self.valid_transitions: Dict[Any, Set[Any]] = {}
        
        if valid_transitions:
            for state, next_states in valid_transitions.items():
                self.valid_transitions[state] = set(next_states)
    
    def add_transition(self, from_state: Any, to_state: Any) -> None:
        """
        Add a single valid transition.
        
        Args:
            from_state: The source state
            to_state: The destination state
        """
        if from_state not in self.valid_transitions:
            self.valid_transitions[from_state] = set()
        self.valid_transitions[from_state].add(to_state)
    
    def add_transitions(
        self,
        from_state: Any,
        to_states: List[Any]
    ) -> None:
        """
        Add multiple valid transitions from a single state.
        
        Args:
            from_state: The source state
            to_states: List of destination states
        """
        if from_state not in self.valid_transitions:
            self.valid_transitions[from_state] = set()
        self.valid_transitions[from_state].update(to_states)
    
    def validate(
        self,
        current_state: Any,
        next_state: Any,
        raise_on_invalid: bool = True
    ) -> bool:
        """
        Validate if a transition is legal.
        
        Args:
            current_state: The current FSM state
            next_state: The proposed next state
            raise_on_invalid: Whether to raise an exception for invalid transitions
            
        Returns:
            True if the transition is valid
            
        Raises:
            TransitionError: If transition is invalid and raise_on_invalid is True
        """
        # If current state has no defined transitions, reject it (for safety)
        if current_state not in self.valid_transitions:
            if raise_on_invalid:
                raise TransitionError(
                    f"No transitions defined for state: {current_state}. "
                    "Consider using explicit allow-list or define transitions for all states."
                )
            return False
        
        # Check if next_state is in the allowed transitions
        if next_state in self.valid_transitions[current_state]:
            return True
        
        # Transition is invalid
        if raise_on_invalid:
            allowed = self.valid_transitions[current_state]
            raise TransitionError(
                f"Invalid state transition: {current_state} -> {next_state}. "
                f"Allowed transitions from {current_state}: {allowed}"
            )
        
        return False
    
    def get_valid_next_states(self, current_state: Any) -> List[Any]:
        """
        Get list of valid next states for a given current state.
        
        Args:
            current_state: The current FSM state
            
        Returns:
            List of valid next states (empty if none defined)
        """
        if current_state not in self.valid_transitions:
            return []
        return list(self.valid_transitions[current_state])
    
    def is_valid(self, current_state: Any, next_state: Any) -> bool:
        """
        Check if a transition is valid without raising an exception.
        
        Args:
            current_state: The current FSM state
            next_state: The proposed next state
            
        Returns:
            True if the transition is valid
        """
        return self.validate(current_state, next_state, raise_on_invalid=False)
    
    def get_all_states(self) -> Set[Any]:
        """
        Get all states that have defined transitions.
        
        Returns:
            Set of all states that appear in the transition graph
        """
        all_states = set(self.valid_transitions.keys())
        for next_states in self.valid_transitions.values():
            all_states.update(next_states)
        return all_states
    
    def to_dict(self) -> Dict[str, List[str]]:
        """
        Convert transition rules to dictionary.
        
        Returns:
            Dictionary mapping state names to lists of next state names
        """
        return {
            str(from_state): [str(to_state) for to_state in to_states]
            for from_state, to_states in self.valid_transitions.items()
        }


class ConditionalTransitionGuard(TransitionGuard):
    """
    Transition guard with conditional logic.
    
    This guard extends TransitionGuard to support conditional
    transitions based on memory state or other factors.
    """
    
    def __init__(self):
        """Initialize the conditional transition guard."""
        super().__init__()
        self._conditional_transitions: Dict[
            tuple,  # (from_state, to_state)
            Callable[[Dict[str, Any]], bool]
        ] = {}
    
    def add_conditional_transition(
        self,
        from_state: Any,
        to_state: Any,
        condition: Callable[[Dict[str, Any]], bool]
    ) -> None:
        """
        Add a conditional transition.
        
        Args:
            from_state: The source state
            to_state: The destination state
            condition: Function that takes memory and returns True if transition is allowed
        """
        # First add the base transition
        self.add_transition(from_state, to_state)
        
        # Then add the condition
        self._conditional_transitions[(from_state, to_state)] = condition
    
    def validate(
        self,
        current_state: Any,
        next_state: Any,
        memory: Optional[Dict[str, Any]] = None,
        raise_on_invalid: bool = True
    ) -> bool:
        """
        Validate if a transition is legal, checking conditions if provided.
        
        Args:
            current_state: The current FSM state
            next_state: The proposed next state
            memory: Optional memory state for condition evaluation
            raise_on_invalid: Whether to raise an exception for invalid transitions
            
        Returns:
            True if the transition is valid
            
        Raises:
            TransitionError: If transition is invalid and raise_on_invalid is True
        """
        # First check base validity
        if not super().validate(current_state, next_state, raise_on_invalid):
            return False
        
        # Check conditional validity if condition exists
        transition_key = (current_state, next_state)
        if transition_key in self._conditional_transitions:
            if memory is None:
                if raise_on_invalid:
                    raise TransitionError(
                        f"Conditional transition {current_state} -> {next_state} "
                        "requires memory but none was provided"
                    )
                return False
            
            condition = self._conditional_transitions[transition_key]
            if not condition(memory):
                if raise_on_invalid:
                    raise TransitionError(
                        f"Transition condition not met for {current_state} -> {next_state}"
                    )
                return False
        
        return True


class DynamicTransitionGuard(ConditionalTransitionGuard):
    """
    动态状态转换守卫
    
    扩展ConditionalTransitionGuard，支持基于上下文动态决定下一个状态。
    这允许在运行时根据memory内容选择不同的目标状态。
    
    使用场景：
    - 导航过程中检测到需要加油，从NAVIGATING临时跳转到SEARCH_POI
    - 根据用户偏好动态选择不同的流程分支
    - 根据中间结果决定下一步状态
    """
    
    def __init__(self):
        """初始化动态转换守卫"""
        super().__init__()
        self._dynamic_transition_rules: List[Dict[str, Any]] = []
    
    def add_dynamic_transition_rule(
        self,
        from_state: Any,
        condition: Callable[[Dict[str, Any]], bool],
        to_state_factory: Callable[[Dict[str, Any]], Any]
    ) -> None:
        """
        添加动态转换规则
        
        Args:
            from_state: 源状态
            condition: 判断条件，接收memory字典，返回bool
            to_state_factory: 目标状态工厂函数，接收memory字典，返回目标状态
        
        示例：
            guard.add_dynamic_transition_rule(
                from_state=NavState.NAVIGATING,
                condition=lambda m: m.get('fuel_level', 100) < 20,
                to_state_factory=lambda m: NavState.SEARCH_GAS_STATION
            )
        """
        # 存储动态转换规则
        rule = {
            'from_state': from_state,
            'condition': condition,
            'to_state_factory': to_state_factory
        }
        self._dynamic_transition_rules.append(rule)
    
    def get_dynamic_next_state(
        self,
        current_state: Any,
        memory: Dict[str, Any]
    ) -> Optional[Any]:
        """
        根据动态规则获取下一个状态
        
        Args:
            current_state: 当前状态
            memory: 当前内存状态
            
        Returns:
            如果有匹配的动态规则，返回动态生成的目标状态；否则返回None
        """
        for rule in self._dynamic_transition_rules:
            if rule['from_state'] != current_state:
                continue
            
            if rule['condition'](memory):
                # 条件匹配，动态生成目标状态
                to_state = rule['to_state_factory'](memory)
                return to_state
        
        return None
    
    def validate(
        self,
        current_state: Any,
        next_state: Any,
        memory: Optional[Dict[str, Any]] = None,
        raise_on_invalid: bool = True
    ) -> bool:
        """
        验证状态转换，支持动态规则
        
        Args:
            current_state: 当前状态
            next_state: 拟转换到的状态
            memory: 可选的内存状态（用于评估动态规则）
            raise_on_invalid: 是否在无效时抛出异常
            
        Returns:
            如果转换有效则返回True
        """
        # 首先检查基本转换规则
        try:
            if not super().validate(current_state, next_state, raise_on_invalid=False):
                # 基本规则不通过，检查动态规则
                pass
            else:
                return True
        except Exception:
            pass
        
        # 检查动态规则
        if memory is not None:
            # 检查next_state是否来自动态规则
            dynamic_to_state = self.get_dynamic_next_state(current_state, memory)
            if dynamic_to_state and dynamic_to_state == next_state:
                # 这是一个有效的动态转换
                return True
            
            # 如果动态规则生成了其他状态，而当前next_state不在基本规则中
            if dynamic_to_state and dynamic_to_state != next_state:
                # 说明应该转换到动态生成的状态，而不是next_state
                if raise_on_invalid:
                    raise TransitionError(
                        f"Expected dynamic transition to {dynamic_to_state.name}, "
                        f"but got {next_state.name}"
                    )
                return False
        
        # 都不匹配，抛出错误或返回False
        if raise_on_invalid:
            allowed = self.get_valid_next_states(current_state)
            # 也检查动态规则
            if memory:
                dynamic_state = self.get_dynamic_next_state(current_state, memory)
                if dynamic_state:
                    allowed_str = f"{allowed} or dynamic {dynamic_state.name}"
                else:
                    allowed_str = str(allowed)
            else:
                allowed_str = str(allowed)
            
            raise TransitionError(
                f"Invalid state transition: {current_state} -> {next_state}. "
                f"Allowed transitions from {current_state}: {allowed_str}"
            )
        
        return False
    
    def get_valid_next_states(
        self,
        current_state: Any,
        memory: Optional[Dict[str, Any]] = None
    ) -> List[Any]:
        """
        获取有效的下一个状态列表（包括动态状态）
        
        Args:
            current_state: 当前状态
            memory: 可选的内存状态（用于评估动态规则）
            
        Returns:
            有效的下一个状态列表
        """
        # 获取基本的有效状态
        valid_states = super().get_valid_next_states(current_state)
        
        # 如果有memory，检查所有动态规则
        if memory:
            for rule in self._dynamic_transition_rules:
                if rule['from_state'] != current_state:
                    continue
                
                if rule['condition'](memory):
                    # 条件匹配，动态生成目标状态
                    to_state = rule['to_state_factory'](memory)
                    if to_state and to_state not in valid_states:
                        valid_states.append(to_state)
        
        return valid_states
