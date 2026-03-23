"""
Agent Handoff Mechanism - 系统级 Agent 动态跳跃机制（P1-1 修复）

This module provides a standardized protocol for Agent handoff,
enabling smooth cooperation between multiple agents.

Key features:
- Standardized HandoffResult data structure
- Intent Registry for agent routing
- Optional Router Agent for centralized intent distribution
- Prevention of circular handoff loops
- Handoff history tracking

This is a P1-level core enhancement for multi-agent collaboration.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum
import logging
import threading
import time

logger = logging.getLogger("agent_sdk.handoff")


class HandoffReason(Enum):
    """
    Reasons for handoff between agents.
    
    Helps with debugging and understanding why a handoff occurred.
    """
    INTENT_CHANGE = "intent_change"  # User intent changed
    CAPABILITY_REQUIRED = "capability_required"  # Required capability not available
    CONTEXT_CHANGE = "context_change"  # Context changed significantly
    USER_REQUEST = "user_request"  # User explicitly requested handoff
    ERROR_HANDOFF = "error_handoff"  # Error occurred, handoff to specialist
    TASK_COMPLETED = "task_completed"  # Current task completed, handoff to next
    TIMEOUT = "timeout"  # Agent timed out, handoff to alternative
    POLICY = "policy"  # Policy-based handoff


class HandoffPriority(Enum):
    """
    Priority levels for handoff requests.
    
    Higher priority handoffs are processed first.
    """
    LOW = 10      # Normal handoff
    NORMAL = 30    # Standard handoff
    HIGH = 50      # Urgent handoff
    EMERGENCY = 99  # Critical handoff


@dataclass
class HandoffResult:
    """
    Agent 跳跃结果（Handoff Result）。
    
    When an agent decides to hand off to another agent,
    it returns this result to indicate the target and context.
    
    Example:
        >>> # In agent.run_step()
        >>> if user_intent == "navigate_home":
        ...     return HandoffResult(
        ...         target_agent="navigation_agent",
        ...         intent="navigate_home",
        ...         payload={"destination": "home"},
        ...         reason=HandoffReason.INTENT_CHANGE
        ...     )
    """
    target_agent: str  # 目标 Agent 名称
    intent: str  # 意图标识符
    payload: Dict[str, Any] = field(default_factory=dict)  # 传递的参数
    reason: HandoffReason = HandoffReason.INTENT_CHANGE  # Handoff 原因
    priority: int = HandoffPriority.NORMAL.value  # 优先级
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外元数据
    
    def __repr__(self) -> str:
        return (
            f"HandoffResult({self.target_agent}, intent={self.intent}, "
            f"reason={self.reason.value}, priority={self.priority})"
        )


class IntentRegistry:
    """
    意图注册表（Intent Registry）。
    
    Maps intents to target agents, enabling dynamic routing.
    This decouples agent routing logic from individual agents.
    
    Example:
        >>> registry = IntentRegistry()
        >>> registry.register_intent("navigate_home", "navigation_agent")
        >>> registry.register_intent("play_music", "media_agent")
        >>> 
        >>> target = registry.get_agent("navigate_home")
        >>> print(target)  # "navigation_agent"
    """
    
    def __init__(self):
        """Initialize intent registry."""
        self._registry: Dict[str, str] = {}  # intent -> agent_name
        self._intent_metadata: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
    
    def register_intent(
        self,
        intent: str,
        agent_name: str,
        priority: int = HandoffPriority.NORMAL.value,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Register an intent with a target agent.
        
        Args:
            intent: Intent identifier (e.g., "navigate_home", "play_music")
            agent_name: Name of the target agent
            priority: Priority for this intent (higher = preferred)
            metadata: Optional metadata for this intent
        """
        with self._lock:
            # If intent already registered, check if we should update
            if intent in self._registry:
                existing_priority = self._intent_metadata.get(intent, {}).get("priority", 0)
                if priority <= existing_priority:
                    logger.debug(
                        f"Intent '{intent}' already registered with "
                        f"higher priority {existing_priority}, keeping existing"
                    )
                    return
            
            self._registry[intent] = agent_name
            self._intent_metadata[intent] = {
                "priority": priority,
                "metadata": metadata or {}
            }
            logger.info(
                f"Registered intent '{intent}' -> '{agent_name}' "
                f"(priority={priority})"
            )
    
    def unregister_intent(self, intent: str) -> Optional[str]:
        """
        Unregister an intent.
        
        Args:
            intent: Intent identifier
            
        Returns:
            The agent name that was unregistered, or None
        """
        with self._lock:
            agent_name = self._registry.pop(intent, None)
            self._intent_metadata.pop(intent, None)
            if agent_name:
                logger.info(f"Unregistered intent '{intent}' from '{agent_name}'")
            return agent_name
    
    def get_agent(self, intent: str) -> Optional[str]:
        """
        Get the target agent for an intent.
        
        Args:
            intent: Intent identifier
            
        Returns:
            Agent name or None if not found
        """
        with self._lock:
            return self._registry.get(intent)
    
    def get_intent_metadata(self, intent: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for an intent.
        
        Args:
            intent: Intent identifier
            
        Returns:
            Metadata dict or None
        """
        with self._lock:
            return self._intent_metadata.get(intent)
    
    def list_intents(self, agent_name: Optional[str] = None) -> List[str]:
        """
        List all registered intents.
        
        Args:
            agent_name: Optional agent name to filter by
            
        Returns:
            List of intent identifiers
        """
        with self._lock:
            if agent_name:
                return [
                    intent for intent, agent in self._registry.items()
                    if agent == agent_name
                ]
            return list(self._registry.keys())
    
    def find_agent_by_capability(self, capability: str) -> Optional[str]:
        """
        Find an agent that can handle a capability.
        
        This is a fallback mechanism for when no direct
        intent mapping exists.
        
        Args:
            capability: Capability name
            
        Returns:
            Agent name or None
        """
        with self._lock:
            # Search metadata for capability
            for intent, meta in self._intent_metadata.items():
                if "capabilities" in meta["metadata"]:
                    if capability in meta["metadata"]["capabilities"]:
                        return self._registry[intent]
            return None


class HandoffHistory:
    """
    Handoff 历史记录。
    
    Tracks handoff operations to prevent loops
    and enable debugging.
    """
    
    def __init__(self, max_size: int = 100):
        """
        Initialize handoff history.
        
        Args:
            max_size: Maximum number of handoffs to track
        """
        self._history: List[Dict[str, Any]] = []
        self._max_size = max_size
        self._lock = threading.Lock()
    
    def add_handoff(
        self,
        from_agent: str,
        to_agent: str,
        intent: str,
        reason: HandoffReason
    ) -> None:
        """
        Record a handoff operation.
        
        Args:
            from_agent: Source agent name
            to_agent: Target agent name
            intent: Intent identifier
            reason: Handoff reason
        """
        with self._lock:
            record = {
                "timestamp": time.time(),
                "from_agent": from_agent,
                "to_agent": to_agent,
                "intent": intent,
                "reason": reason.value
            }
            self._history.append(record)
            
            # Trim to max size
            if len(self._history) > self._max_size:
                self._history.pop(0)
    
    def check_loop(
        self,
        from_agent: str,
        to_agent: str,
        intent: str,
        max_depth: int = 3
    ) -> bool:
        """
        Check if this handoff would create a loop.
        
        Args:
            from_agent: Source agent name
            to_agent: Target agent name
            intent: Intent identifier
            max_depth: Maximum depth to check for loops
            
        Returns:
            True if this would create a loop
        """
        with self._lock:
            # Check if there's a recent handoff from to_agent to from_agent
            # with the same intent
            for i in range(len(self._history) - 1, -1, -1):
                record = self._history[i]
                depth = len(self._history) - i
                
                if depth > max_depth:
                    break
                
                # Check for immediate back-and-forth
                if (record["from_agent"] == to_agent and 
                    record["to_agent"] == from_agent and 
                    record["intent"] == intent):
                    logger.warning(
                        f"Detected handoff loop: {from_agent} <-> {to_agent} "
                        f"with intent '{intent}' (depth={depth})"
                    )
                    return True
            
            return False
    
    def get_recent_handoffs(
        self,
        agent_name: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get recent handoff records.
        
        Args:
            agent_name: Optional agent name to filter by
            limit: Maximum number of records to return
            
        Returns:
            List of handoff records (most recent first)
        """
        with self._lock:
            records = self._history[-limit:]
            
            if agent_name:
                records = [
                    r for r in records
                    if r["from_agent"] == agent_name or r["to_agent"] == agent_name
                ]
            
            return list(reversed(records))
    
    def clear(self) -> None:
        """Clear all handoff history."""
        with self._lock:
            self._history.clear()
            logger.debug("Cleared handoff history")


class HandoffCoordinator:
    """
    Handoff 协调器（Handoff Coordinator）。
    
    Coordinates handoff operations between agents, preventing
    loops and managing handoff history.
    
    This is an optional component - agents can also handoff
    directly through the MessageBus.
    """
    
    def __init__(
        self,
        intent_registry: Optional[IntentRegistry] = None,
        max_handoff_depth: int = 3
    ):
        """
        Initialize handoff coordinator.
        
        Args:
            intent_registry: Optional intent registry (creates new if not provided)
            max_handoff_depth: Maximum depth to check for handoff loops
        """
        self.intent_registry = intent_registry or IntentRegistry()
        self.history = HandoffHistory()
        self._max_handoff_depth = max_handoff_depth
        self._lock = threading.RLock()
    
    def prepare_handoff(
        self,
        from_agent: str,
        handoff_result: HandoffResult
    ) -> bool:
        """
        Prepare a handoff operation.
        
        Validates the handoff and checks for loops.
        
        Args:
            from_agent: Name of the agent initiating handoff
            handoff_result: The handoff result
            
        Returns:
            True if handoff is allowed, False if blocked
        """
        with self._lock:
            # Check for loops
            if self.history.check_loop(
                from_agent=from_agent,
                to_agent=handoff_result.target_agent,
                intent=handoff_result.intent,
                max_depth=self._max_handoff_depth
            ):
                logger.warning(
                    f"Handoff blocked due to loop: "
                    f"{from_agent} -> {handoff_result.target_agent}"
                )
                return False
            
            # Validate target agent exists (if registry is available)
            target = self.intent_registry.get_agent(handoff_result.intent)
            if target and target != handoff_result.target_agent:
                logger.warning(
                    f"Handoff target mismatch: "
                    f"result.target_agent='{handoff_result.target_agent}' "
                    f"vs registry.target='{target}'"
                )
            
            return True
    
    def execute_handoff(
        self,
        from_agent: str,
        handoff_result: HandoffResult,
        orchestrator: Any,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Execute a handoff operation.
        
        Args:
            from_agent: Name of the agent initiating handoff
            handoff_result: The handoff result
            orchestrator: AgentOrchestrator instance
            context: Optional context to pass to target agent
            
        Returns:
            True if handoff was successful
        """
        with self._lock:
            # Record handoff in history
            self.history.add_handoff(
                from_agent=from_agent,
                to_agent=handoff_result.target_agent,
                intent=handoff_result.intent,
                reason=handoff_result.reason
            )
            
            # Prepare message payload
            payload = {
                "handoff_intent": handoff_result.intent,
                "handoff_payload": handoff_result.payload,
                "handoff_reason": handoff_result.reason.value,
                "handoff_from": from_agent,
                "context": context or {}
            }
            
            # Send message to target agent via orchestrator
            success = orchestrator.send_message(
                sender=from_agent,
                recipient=handoff_result.target_agent,
                content=payload,
                message_type="handoff"
            )
            
            if success:
                logger.info(
                    f"Handoff executed: {from_agent} -> "
                    f"{handoff_result.target_agent} "
                    f"(intent={handoff_result.intent})"
                )
            else:
                logger.error(
                    f"Handoff failed: {from_agent} -> "
                    f"{handoff_result.target_agent}"
                )
            
            return success
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get handoff statistics.
        
        Returns:
            Statistics dictionary
        """
        recent_handoffs = self.history.get_recent_handoffs(limit=100)
        
        # Count by intent
        intent_counts = {}
        for record in recent_handoffs:
            intent = record["intent"]
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
        
        # Count by agent
        agent_counts = {}
        for record in recent_handoffs:
            agent = record["to_agent"]
            agent_counts[agent] = agent_counts.get(agent, 0) + 1
        
        return {
            "total_handoffs": len(self.history._history),
            "recent_handoffs": len(recent_handoffs),
            "intent_distribution": intent_counts,
            "agent_distribution": agent_counts
        }