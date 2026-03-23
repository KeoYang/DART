"""
Core modules for Agent SDK.

This package contains the fundamental building blocks
for the Agent SDK including state management, actions,
planning, execution, and transitions.

Phase 1 Infrastructure (MERGED-STEPS-GLM-FINAL.md):
- EventBus: Unified event bus for loose coupling
- Metrics: Lightweight metrics registry (in-memory + Prometheus)
- HistoryManager: Event-driven history tracking
- PrometheusExporter: HTTP endpoint for metrics scraping
"""

from .state import AgentState, StateContext
from .action import Action, ActionSpec, BaseActionExecutor, ExecutionStatus, ActionExecutionResult
from .memory import Memory
from .planner import PlannerEngine, PlanningResult, BasePlanner
from .executor import Executor, SimpleActionExecutor
from .completeness import (
    CompletenessEvaluator,
    CompletenessLevel,
    CompletenessReport,
    StateBasedCompletenessEvaluator,
    RuleBasedCompletenessEvaluator
)
from .transition import TransitionGuard, ConditionalTransitionGuard
from .policy import (
    BasePolicy,
    RetryPolicy,
    StopPolicy,
    FallbackActionPolicy,
    ChainPolicy,
    ConditionalPolicy
)
from .exceptions import (
    AgentSDKError,
    PlanningError,
    ExecutionError,
    TransitionError,
    ValidationError,
    MemoryError,
    ToolError,
    PolicyError,
    RecoveryError
)

# Phase 1 Infrastructure
from .event_bus import (
    EventBus,
    EventType,
    EventMetadata,
    BaseEvent,
    EventQueueOverflowPolicy,
)
from .metrics import MetricsRegistry, Counter, Gauge, MetricValue, MetricType
from .history_manager import HistoryManager, HistoryQueueOverflowPolicy
from .prometheus_exporter import PrometheusExporter, PrometheusExporterContext

# Phase 2 Infrastructure
from .resource_manager import ResourceManager, TokenBucket, TokenBucketConfig
from .governance import (
    ResourceGovernor,
    GovernanceDecision,
    GovernanceDecisionReason,
    NullResourceGovernor,
    ResourceManagerGovernor,
)
from .decision_contract import DecisionContract, PlannerDecisionContract

__all__ = [
    # State
    'AgentState',
    'StateContext',
    
    # Action
    'Action',
    'ExecutionStatus',
    'ActionExecutionResult',
    'ActionSpec',
    'BaseActionExecutor',
    
    # Memory
    'Memory',
    
    # Planner
    'PlannerEngine',
    'PlanningResult',
    'BasePlanner',
    
    # Executor
    'Executor',
    'SimpleActionExecutor',
    
    # Completeness
    'CompletenessEvaluator',
    'CompletenessLevel',
    'CompletenessReport',
    'StateBasedCompletenessEvaluator',
    'RuleBasedCompletenessEvaluator',
    
    # Transition
    'TransitionGuard',
    'ConditionalTransitionGuard',
    
    # Policy
    'BasePolicy',
    'RetryPolicy',
    'StopPolicy',
    'FallbackActionPolicy',
    'ChainPolicy',
    'ConditionalPolicy',
    
    # Exceptions
    'AgentSDKError',
    'PlanningError',
    'ExecutionError',
    'TransitionError',
    'ValidationError',
    'MemoryError',
    'ToolError',
    'PolicyError',
    'RecoveryError',
    
    # Phase 1 Infrastructure
    'EventBus',
    'EventType',
    'EventMetadata',
    'BaseEvent',
    'EventQueueOverflowPolicy',
    'MetricsRegistry',
    'Counter',
    'Gauge',
    'MetricValue',
    'MetricType',
    'HistoryManager',
    'HistoryQueueOverflowPolicy',
    'PrometheusExporter',
    'PrometheusExporterContext',
    
    # Phase 2 Infrastructure
    'ResourceManager',
    'TokenBucket',
    'TokenBucketConfig',
    'ResourceGovernor',
    'GovernanceDecision',
    'GovernanceDecisionReason',
    'NullResourceGovernor',
    'ResourceManagerGovernor',
    'DecisionContract',
    'PlannerDecisionContract',
]
