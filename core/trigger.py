"""
Trigger system for agent execution.

This module provides a flexible trigger system that
determines when agents should execute.

Key features:
- Multiple trigger policies (once, per-day, per-entity, cooldown)
- Persistent state for crash protection
- User preference support
- Thread-safe operations
"""

import time
import threading
from enum import Enum
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass
import logging
from collections import OrderedDict

from .trigger_state_store import TriggerState, get_global_store
from .user_preference_store import get_global_store as get_pref_store

logger = logging.getLogger("agent_sdk.trigger")


class TriggerPolicy(Enum):
    """
    Trigger policies for controlling when an agent should execute.
    
    Policies:
    - ALWAYS: Execute every time condition is met
    - ONCE: Execute only once ever
    - ONCE_PER_SESSION: Execute once per session/process
    - ONCE_PER_DAY: Execute once per calendar day
    - ONCE_PER_ENTITY: Execute once per unique entity (e.g., geofence)
    - COOLDOWN: Execute only if cooldown period has passed
    """
    ALWAYS = "always"
    ONCE = "once"
    ONCE_PER_SESSION = "once_per_session"
    ONCE_PER_DAY = "once_per_day"
    ONCE_PER_ENTITY = "once_per_entity"
    COOLDOWN = "cooldown"


@dataclass
class TriggerContext:
    """
    Context information for trigger evaluation.
    
    Attributes:
        current_time: Current timestamp
        feature_id: Unique identifier for the feature/agent
        entity_id: Optional entity identifier (for ONCE_PER_ENTITY policy)
        user_id: Optional user identifier (for user preferences)
        shared_memory: Current shared memory state
        session_id: Optional session identifier
    """
    current_time: float
    feature_id: str
    entity_id: Optional[str] = None
    user_id: Optional[str] = None
    shared_memory: Dict[str, Any] = None
    session_id: Optional[str] = None


class TTLEntityCache:
    """
    TTL + LRU cache for entity tracking.
    
    Prevents memory leak by:
    1. Limiting max number of entities (LRU eviction)
    2. Auto-expiring entities after TTL
    
    Example:
        >>> cache = TTLEntityCache(maxsize=100, ttl=7*24*3600)
        >>> cache.add("mall_1")  # Add entity
        >>> cache.contains("mall_1")  # Check if exists
        True
        >>> cache.add("mall_2", max(100))  # Add many entities
        >>> # Old entities evicted by LRU
    """
    
    def __init__(self, maxsize: int = 100, ttl: float = 7*24*3600):
        """
        Initialize cache.
        
        Args:
            maxsize: Maximum number of entities (LRU eviction)
            ttl: Time-to-live in seconds (default: 7 days)
        """
        self.maxsize = maxsize
        self.ttl = ttl
        self._cache: OrderedDict[str, float] = OrderedDict()  # entity_id -> timestamp
        self._lock = threading.RLock()
    
    def add(self, entity_id: str, timestamp: Optional[float] = None):
        """
        Add entity to cache.
        
        Args:
            entity_id: Entity identifier
            timestamp: Optional timestamp (default: current time)
        """
        if timestamp is None:
            timestamp = time.time()
        
        with self._lock:
            # Remove if exists (to update position)
            if entity_id in self._cache:
                del self._cache[entity_id]
            
            # Add to end (most recently used)
            self._cache[entity_id] = timestamp
            
            # Evict oldest if over capacity
            while len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)
    
    def contains(self, entity_id: str) -> bool:
        """
        Check if entity exists and not expired.
        
        Args:
            entity_id: Entity identifier
            
        Returns:
            True if entity exists and not expired
        """
        with self._lock:
            if entity_id not in self._cache:
                return False
            
            # Check TTL
            timestamp = self._cache[entity_id]
            if time.time() - timestamp > self.ttl:
                # Expired, remove it
                del self._cache[entity_id]
                return False
            
            # Update access order (move to end)
            self._cache.move_to_end(entity_id)
            return True
    
    def get_size(self) -> int:
        """Get current cache size."""
        with self._lock:
            # Clean expired entries
            current_time = time.time()
            expired = [k for k, v in self._cache.items() 
                      if current_time - v > self.ttl]
            for k in expired:
                del self._cache[k]
            return len(self._cache)
    
    def clear(self):
        """Clear all entities."""
        with self._lock:
            self._cache.clear()


class BaseTrigger:
    """
    Base class for triggers.
    
    Triggers determine when an agent should execute based on
    policies and conditions.
    
    Example:
        >>> trigger = BaseTrigger(
        ...     policy=TriggerPolicy.ONCE_PER_DAY,
        ...     feature_id="weather_broadcast"
        ... )
        >>> 
        >>> # Check if should trigger
        >>> context = TriggerContext(
        ...     current_time=time.time(),
        ...     feature_id="weather_broadcast"
        ... )
        >>> should_trigger = trigger.evaluate(context)
        >>> print(should_trigger)
        True
    """
    
    def __init__(
        self,
        policy: TriggerPolicy,
        feature_id: str,
        cooldown_seconds: float = 0.0,
        entity_extractor: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
        state_store=None,
        enable_persistence: bool = True,
        entity_cache_maxsize: int = 100,
        entity_cache_ttl: float = 7*24*3600,
        user_preference_store=None
    ):
        """
        Initialize trigger.
        
        Args:
            policy: Trigger policy (e.g., ONCE_PER_DAY)
            feature_id: Unique identifier for this trigger
            cooldown_seconds: Cooldown period in seconds (for COOLDOWN policy)
            entity_extractor: Function to extract entity ID from shared memory
            state_store: Optional custom state store (uses global if None)
            enable_persistence: Enable persistent state storage (default: True)
            entity_cache_maxsize: Max entities in cache (default: 100)
            entity_cache_ttl: Entity TTL in seconds (default: 7 days)
            user_preference_store: Optional user preference store (uses global if None, P1-3)
        """
        self.policy = policy
        self.feature_id = feature_id
        self.cooldown_seconds = cooldown_seconds
        self.entity_extractor = entity_extractor
        self.enable_persistence = enable_persistence
        
        # Get state store
        self.state_store = state_store or get_global_store()
        
        # Get user preference store (双层触发防护)
        self.user_preference_store = user_preference_store or get_pref_store()
        
        # Session tracking (for ONCE_PER_SESSION)
        self._triggered_in_session = False
        self._session_id: Optional[str] = None
        
        # Entity cache for ONCE_PER_ENTITY
        self._entity_cache = TTLEntityCache(
            maxsize=entity_cache_maxsize,
            ttl=entity_cache_ttl
        )
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Load persistent state
        if self.enable_persistence and self.state_store:
            self._load_persistent_state()
    
    def evaluate(self, context: TriggerContext) -> bool:
        """
        Evaluate if trigger should fire.
        
        This is the main entry point for trigger evaluation.
        
        双层触发防护机制（用户 + 系统）
        Layer 1: 用户偏好拦截（最高优先级）
        - 检查功能是否被静音
        - 检查特定实体是否被静音
        
        Layer 2: 系统触发策略评估
        - 评估 ONCE, ONCE_PER_DAY, COOLDOWN 等策略
        
        Args:
            context: TriggerContext with evaluation information
            
        Returns:
            True if trigger should fire
        """
        with self._lock:
            # ============ Layer 1 - 用户偏好拦截 ============
            # 这是最外层的拦截，必须在条件评估之前执行（性能优化关键）
            if self._is_user_muted(context):
                logger.debug(
                    f"Trigger {self.feature_id} blocked by user preference "
                    f"(user={context.user_id}, entity={context.entity_id})"
                )
                return False
            
            # ============ Layer 2 - 系统触发策略评估 ============
            # Get or create state
            if self.enable_persistence and self.state_store:
                state = self.state_store.get_state(self.feature_id)
            else:
                # Use in-memory state (no persistence)
                state = self._get_memory_state()
            
            # Check policy
            should_trigger = self._evaluate_policy(context, state)
            
            if should_trigger:
                # Update state
                state.trigger_count += 1
                state.last_trigger_time = context.current_time
                
                # For ONCE_PER_ENTITY, add to cache (P0-3 fix)
                if self.policy == TriggerPolicy.ONCE_PER_ENTITY and context.entity_id:
                    self._entity_cache.add(context.entity_id, context.current_time)
                
                # Save state
                if self.enable_persistence and self.state_store:
                    self.state_store.save_state(state)
                
                # Update session tracking
                if self.policy == TriggerPolicy.ONCE_PER_SESSION:
                    self._triggered_in_session = True
                    self._session_id = context.session_id
            
            return should_trigger
    
    def _is_user_muted(self, context: TriggerContext) -> bool:
        """
        Check if trigger is muted by user preference (P1-3).
        
        This implements Layer 1 of the dual-layer protection:
        1. First check if entire feature is muted (highest priority)
        2. Then check if specific entity is muted (if entity_id provided)
        
        Args:
            context: Trigger context
            
        Returns:
            True if trigger is muted by user
        """
        # Extract entity_id if not provided (for ONCE_PER_ENTITY)
        entity_id = context.entity_id
        if not entity_id and self.entity_extractor:
            entity_id = self.entity_extractor(context.shared_memory or {})
        
        # Check user preference store
        return self.user_preference_store.is_muted(
            feature_id=self.feature_id,
            user_id=context.user_id,
            entity_id=entity_id
        )
    
    def _evaluate_policy(
        self,
        context: TriggerContext,
        state: TriggerState
    ) -> bool:
        """
        Evaluate trigger policy.
        
        Args:
            context: Trigger context
            state: Current trigger state
            
        Returns:
            True if trigger should fire
        """
        policy = self.policy
        
        if policy == TriggerPolicy.ALWAYS:
            return True
        
        elif policy == TriggerPolicy.ONCE:
            return state.trigger_count == 0
        
        elif policy == TriggerPolicy.ONCE_PER_SESSION:
            # Check if triggered in current session
            if self._session_id != context.session_id:
                # New session, reset
                self._triggered_in_session = False
                self._session_id = context.session_id
            return not self._triggered_in_session
        
        elif policy == TriggerPolicy.ONCE_PER_DAY:
            # Check if triggered today
            return self._is_new_day(
                state.last_trigger_time,
                context.current_time
            )
        
        elif policy == TriggerPolicy.ONCE_PER_ENTITY:
            # Check if entity has been triggered before
            if not self.entity_extractor:
                # No entity extractor, always allow trigger (backward compatibility)
                logger.warning(f"ONCE_PER_ENTITY policy but no entity_extractor for {self.feature_id}")
                return True
            
            entity_id = self.entity_extractor(context.shared_memory or {})
            if not entity_id:
                # No entity found, allow trigger
                return True
            
            # Check entity cache (P0-3 fix: LRU + TTL)
            if not self._entity_cache.contains(entity_id):
                # New entity or expired, allow trigger
                # Store entity ID in context for updating after evaluation
                context.entity_id = entity_id
                return True
            else:
                # Entity already triggered and not expired
                return False
        
        elif policy == TriggerPolicy.COOLDOWN:
            # Check if cooldown period has passed
            time_since_last = context.current_time - state.last_trigger_time
            return time_since_last >= self.cooldown_seconds
        
        else:
            logger.warning(f"Unknown trigger policy: {policy}")
            return False
    
    def _is_new_day(
        self,
        last_time: float,
        current_time: float
    ) -> bool:
        """
        Check if current time is in a new day compared to last time.
        
        Args:
            last_time: Last trigger timestamp
            current_time: Current timestamp
            
        Returns:
            True if in a new day
        """
        if last_time == 0:
            # Never triggered before
            return True
        
        # Convert to local date
        from datetime import datetime
        last_date = datetime.fromtimestamp(last_time).date()
        current_date = datetime.fromtimestamp(current_time).date()
        
        return current_date > last_date
    
    def _load_persistent_state(self):
        """Load persistent state from store."""
        if not self.state_store or not self.state_store._initialized:
            return
        
        try:
            state = self.state_store.get_state(self.feature_id)
            logger.debug(
                f"Loaded persistent state for {self.feature_id}: "
                f"trigger_count={state.trigger_count}, "
                f"last_trigger={state.last_trigger_time}"
            )
        except Exception as e:
            logger.error(f"Failed to load persistent state: {e}", exc_info=True)
    
    def _get_memory_state(self) -> TriggerState:
        """Get in-memory state (no persistence)."""
        if not hasattr(self, '_memory_state'):
            self._memory_state = TriggerState(feature_id=self.feature_id)
        return self._memory_state
    
    def reset(self):
        """
        Reset trigger state.
        
        Clears all tracking, allowing the trigger to fire again.
        """
        with self._lock:
            if self.enable_persistence and self.state_store:
                self.state_store.reset_state(self.feature_id)
            else:
                self._memory_state = TriggerState(feature_id=self.feature_id)
            
            # Reset session tracking
            self._triggered_in_session = False
            self._session_id = None
            
            # Clear entity cache (P0-3 fix)
            self._entity_cache.clear()
            
            logger.info(f"Reset trigger state for {self.feature_id}")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get trigger statistics.
        
        Returns:
            Dictionary with statistics
        """
        with self._lock:
            if self.enable_persistence and self.state_store:
                state = self.state_store.get_state(self.feature_id)
            else:
                state = self._get_memory_state()
            
            stats = {
                "feature_id": self.feature_id,
                "policy": self.policy.value,
                "trigger_count": state.trigger_count,
                "last_trigger_time": state.last_trigger_time,
                "last_reset_time": state.last_reset_time,
                "metadata": state.metadata
            }
            
            # Add entity cache stats (P0-3 fix)
            if self.policy == TriggerPolicy.ONCE_PER_ENTITY:
                stats["entity_cache_size"] = self._entity_cache.get_size()
                stats["entity_cache_maxsize"] = self._entity_cache.maxsize
                stats["entity_cache_ttl"] = self._entity_cache.ttl
            
            return stats


# ============ Utility Functions ============

def evaluate_triggers(
    triggers: List[BaseTrigger],
    context: TriggerContext
) -> List[BaseTrigger]:
    """
    Evaluate multiple triggers and return ones that should fire.
    
    Args:
        triggers: List of triggers to evaluate
        context: Trigger context
        
    Returns:
        List of triggers that should fire
    """
    firing_triggers = []
    
    for trigger in triggers:
        try:
            if trigger.evaluate(context):
                firing_triggers.append(trigger)
        except Exception as e:
            logger.error(
                f"Error evaluating trigger {trigger.feature_id}: {e}",
                exc_info=True
            )
    
    return firing_triggers


def reset_all_triggers(triggers: List[BaseTrigger]) -> None:
    """
    Reset all triggers.
    
    Args:
        triggers: List of triggers to reset
    """
    for trigger in triggers:
        try:
            trigger.reset()
        except Exception as e:
            logger.error(
                f"Error resetting trigger {trigger.feature_id}: {e}",
                exc_info=True
            )


def get_all_trigger_stats(triggers: List[BaseTrigger]) -> Dict[str, Dict[str, Any]]:
    """
    Get statistics for all triggers.
    
    Args:
        triggers: List of triggers
        
    Returns:
        Dictionary mapping feature_id to stats
    """
    stats = {}
    
    for trigger in triggers:
        try:
            stats[trigger.feature_id] = trigger.get_stats()
        except Exception as e:
            logger.error(
                f"Error getting stats for trigger {trigger.feature_id}: {e}",
                exc_info=True
            )
    
    return stats