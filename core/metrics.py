"""
Metrics - Lightweight Metrics Registry (Phase 1).

This module provides a lightweight metrics system for the Agent SDK.
It maintains metrics in memory only (no storage overhead) and exports
in Prometheus format.

Key features:
- In-memory only (zero storage overhead)
- Prometheus format export
- Counter and Gauge metrics
- Label support with cardinality limits (architect suggestion)
- Thread-safe operations

Architecture (MERGED-STEPS-GLM-FINAL.md):
    - P1-18 lightweight observability
    - Memory counting + Prometheus Endpoint
    - Zero storage overhead

Architect Suggestions:
    1. Label cardinality limit (1000) to prevent OOM
    2. Use defaultdict with hard limit on dictionary size
"""

import time
import threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
import logging

logger = logging.getLogger("agent_sdk.metrics")


class MetricType:
    """Metric types."""
    COUNTER = "counter"
    GAUGE = "gauge"


@dataclass
class MetricValue:
    """Metric value with labels."""
    value: float
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class Counter:
    """
    Counter metric (lightweight).
    
    A counter is a cumulative metric that represents a single monotonically
    increasing counter whose value can only increase or be reset to zero.
    
    Maintains counts in memory only (no storage overhead).
    
    Architect suggestion: Cardinality limit of 1000 label combinations.
    
    Example:
        >>> counter = Counter("requests_total", "Total requests", labels=["method", "path"])
        >>> counter.inc(labels={"method": "GET", "path": "/api"})
        >>> counter.inc(labels={"method": "POST", "path": "/api"})
        >>> print(counter.to_prometheus())
    """
    
    # Architect suggestion: Cardinality limit to prevent OOM
    MAX_LABEL_COMBINATIONS = 1000
    
    def __init__(
        self,
        name: str,
        description: str = "",
        labels: Optional[List[str]] = None
    ):
        """
        Initialize counter.
        
        Args:
            name: Metric name
            description: Metric description
            labels: List of label names
        """
        self.name = name
        self.description = description
        self.label_names = labels or []
        self._values: Dict[tuple, float] = defaultdict(float)
        self._lock = threading.Lock()
    
    def inc(
        self,
        amount: float = 1.0,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Increment counter.
        
        Architect suggestion: Hard limit on dictionary size to prevent OOM.
        
        Args:
            amount: Amount to increment (must be non-negative)
            labels: Label values
            
        Raises:
            ValueError: If amount is negative
        """
        if amount < 0:
            raise ValueError(
                f"Counter '{self.name}' can only be incremented by non-negative amount"
            )
        
        label_tuple = self._get_label_tuple(labels)
        
        with self._lock:
            # Architect suggestion: Prevent high cardinality labels
            if (
                len(self._values) >= self.MAX_LABEL_COMBINATIONS and
                label_tuple not in self._values
            ):
                logger.warning(
                    f"Counter '{self.name}' cardinality limit reached "
                    f"({self.MAX_LABEL_COMBINATIONS}). Dropping metric."
                )
                return
            
            self._values[label_tuple] += amount
    
    def get_value(
        self,
        labels: Optional[Dict[str, str]] = None
    ) -> MetricValue:
        """
        Get current value.
        
        Args:
            labels: Label values
            
        Returns:
            MetricValue instance
        """
        label_tuple = self._get_label_tuple(labels)
        value = self._values[label_tuple]
        
        return MetricValue(value=value, labels=labels or {})
    
    def _get_label_tuple(self, labels: Optional[Dict[str, str]]) -> tuple:
        """
        Convert labels to tuple for dictionary key.
        
        Args:
            labels: Label dictionary
            
        Returns:
            Tuple of label values
        """
        if labels is None:
            return tuple()
        
        return tuple(labels.get(name, "") for name in self.label_names)
    
    def to_prometheus(self) -> str:
        """
        Export metric in Prometheus format.
        
        Returns:
            Prometheus format string
        """
        lines = []
        lines.append(f"# HELP {self.name} {self.description}")
        lines.append(f"# TYPE {self.name} counter")
        
        with self._lock:
            for label_tuple, value in self._values.items():
                if label_tuple:
                    label_str = "{" + ",".join(
                        f'{name}="{value}"'
                        for name, value in zip(self.label_names, label_tuple)
                    ) + "}"
                else:
                    label_str = ""
                
                lines.append(f"{self.name}{label_str} {value}")
        
        return "\n".join(lines)
    
    def reset(self):
        """Reset counter to zero."""
        with self._lock:
            self._values.clear()


class Gauge:
    """
    Gauge metric (lightweight).
    
    A gauge is a metric that represents a single numerical value that can
    arbitrarily go up and down.
    
    Maintains values in memory only (no storage overhead).
    
    Architect suggestion: Cardinality limit of 1000 label combinations.
    
    Example:
        >>> gauge = Gauge("temperature_celsius", "Temperature in Celsius", labels=["location"])
        >>> gauge.set(25.5, labels={"location": "room1"})
        >>> gauge.set(23.8, labels={"location": "room2"})
        >>> print(gauge.to_prometheus())
    """
    
    # Architect suggestion: Cardinality limit to prevent OOM
    MAX_LABEL_COMBINATIONS = 1000
    
    def __init__(
        self,
        name: str,
        description: str = "",
        labels: Optional[List[str]] = None
    ):
        """
        Initialize gauge.
        
        Args:
            name: Metric name
            description: Metric description
            labels: List of label names
        """
        self.name = name
        self.description = description
        self.label_names = labels or []
        self._values: Dict[tuple, float] = defaultdict(float)
        self._lock = threading.Lock()
    
    def set(
        self,
        value: float,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Set gauge value.
        
        Architect suggestion: Hard limit on dictionary size to prevent OOM.
        
        Args:
            value: Value to set
            labels: Label values
        """
        label_tuple = self._get_label_tuple(labels)
        
        with self._lock:
            # Architect suggestion: Prevent high cardinality labels
            if (
                len(self._values) >= self.MAX_LABEL_COMBINATIONS and
                label_tuple not in self._values
            ):
                logger.warning(
                    f"Gauge '{self.name}' cardinality limit reached "
                    f"({self.MAX_LABEL_COMBINATIONS}). Dropping metric."
                )
                return
            
            self._values[label_tuple] = value
    
    def inc(
        self,
        amount: float = 1.0,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Increment gauge value.
        
        Args:
            amount: Amount to increment
            labels: Label values
        """
        label_tuple = self._get_label_tuple(labels)
        
        with self._lock:
            # Architect suggestion: Prevent high cardinality labels
            if (
                len(self._values) >= self.MAX_LABEL_COMBINATIONS and
                label_tuple not in self._values
            ):
                logger.warning(
                    f"Gauge '{self.name}' cardinality limit reached "
                    f"({self.MAX_LABEL_COMBINATIONS}). Dropping metric."
                )
                return
            
            self._values[label_tuple] += amount
    
    def dec(
        self,
        amount: float = 1.0,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Decrement gauge value.
        
        Args:
            amount: Amount to decrement
            labels: Label values
        """
        label_tuple = self._get_label_tuple(labels)
        
        with self._lock:
            # Architect suggestion: Prevent high cardinality labels
            if (
                len(self._values) >= self.MAX_LABEL_COMBINATIONS and
                label_tuple not in self._values
            ):
                logger.warning(
                    f"Gauge '{self.name}' cardinality limit reached "
                    f"({self.MAX_LABEL_COMBINATIONS}). Dropping metric."
                )
                return
            
            self._values[label_tuple] -= amount
    
    def get_value(
        self,
        labels: Optional[Dict[str, str]] = None
    ) -> MetricValue:
        """
        Get current value.
        
        Args:
            labels: Label values
            
        Returns:
            MetricValue instance
        """
        label_tuple = self._get_label_tuple(labels)
        value = self._values[label_tuple]
        
        return MetricValue(value=value, labels=labels or {})
    
    def _get_label_tuple(self, labels: Optional[Dict[str, str]]) -> tuple:
        """
        Convert labels to tuple for dictionary key.
        
        Args:
            labels: Label dictionary
            
        Returns:
            Tuple of label values
        """
        if labels is None:
            return tuple()
        
        return tuple(labels.get(name, "") for name in self.label_names)
    
    def to_prometheus(self) -> str:
        """
        Export metric in Prometheus format.
        
        Returns:
            Prometheus format string
        """
        lines = []
        lines.append(f"# HELP {self.name} {self.description}")
        lines.append(f"# TYPE {self.name} gauge")
        
        with self._lock:
            for label_tuple, value in self._values.items():
                if label_tuple:
                    label_str = "{" + ",".join(
                        f'{name}="{value}"'
                        for name, value in zip(self.label_names, label_tuple)
                    ) + "}"
                else:
                    label_str = ""
                
                lines.append(f"{self.name}{label_str} {value}")
        
        return "\n".join(lines)
    
    def reset(self):
        """Reset gauge to zero."""
        with self._lock:
            self._values.clear()


class MetricsRegistry:
    """
    Metrics registry (singleton, lightweight).
    
    Maintains all metrics in memory only (no storage overhead).
    Provides HTTP endpoint for Prometheus scraping.
    
    Key features:
    - Singleton pattern for global access
    - Thread-safe operations
    - Prometheus format export
    - Automatic metric creation on first use
    
    Example:
        >>> registry = MetricsRegistry.get_instance()
        >>> 
        >>> # Create metrics
        >>> counter = registry.counter("requests_total", "Total requests", labels=["method"])
        >>> counter.inc(labels={"method": "GET"})
        >>> 
        >>> gauge = registry.gauge("temperature", "Temperature", labels=["location"])
        >>> gauge.set(25.5, labels={"location": "room1"})
        >>> 
        >>> # Export all metrics
        >>> print(registry.to_prometheus())
    """
    
    _instance: Optional['MetricsRegistry'] = None
    _lock = threading.Lock()
    
    def __init__(self):
        self._metrics: Dict[str, Any] = {}
        self._lock = threading.RLock()
    
    @classmethod
    def get_instance(cls) -> 'MetricsRegistry':
        """
        Get singleton instance.
        
        Returns:
            MetricsRegistry instance
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance
    
    def register(self, metric: Any) -> Any:
        """
        Register metric.
        
        Args:
            metric: Metric instance (Counter or Gauge)
            
        Returns:
            Registered metric instance
        """
        with self._lock:
            if metric.name in self._metrics:
                logger.warning(f"Metric '{metric.name}' already registered")
                return self._metrics[metric.name]
            
            self._metrics[metric.name] = metric
            return metric
    
    def counter(
        self,
        name: str,
        description: str = "",
        labels: Optional[List[str]] = None
    ) -> Counter:
        """
        Create or get counter metric.
        
        Args:
            name: Metric name
            description: Metric description
            labels: List of label names
            
        Returns:
            Counter instance
        """
        metric = self._metrics.get(name)
        
        if metric is None:
            metric = Counter(name, description, labels)
            metric = self.register(metric)
        elif not isinstance(metric, Counter):
            raise ValueError(
                f"Metric '{name}' is already registered as {type(metric).__name__}"
            )
        
        return metric
    
    def gauge(
        self,
        name: str,
        description: str = "",
        labels: Optional[List[str]] = None
    ) -> Gauge:
        """
        Create or get gauge metric.
        
        Args:
            name: Metric name
            description: Metric description
            labels: List of label names
            
        Returns:
            Gauge instance
        """
        metric = self._metrics.get(name)
        
        if metric is None:
            metric = Gauge(name, description, labels)
            metric = self.register(metric)
        elif not isinstance(metric, Gauge):
            raise ValueError(
                f"Metric '{name}' is already registered as {type(metric).__name__}"
            )
        
        return metric
    
    def get_metric(self, name: str) -> Optional[Any]:
        """
        Get metric by name.
        
        Args:
            name: Metric name
            
        Returns:
            Metric instance or None if not found
        """
        return self._metrics.get(name)
    
    def get_all_metrics(self) -> Dict[str, Any]:
        """
        Get all registered metrics.
        
        Returns:
            Dictionary of metric name to metric instance
        """
        with self._lock:
            return dict(self._metrics)
    
    def to_prometheus(self) -> str:
        """
        Export all metrics in Prometheus format.
        
        Returns:
            Prometheus format string
        """
        lines = []
        
        with self._lock:
            for metric in self._metrics.values():
                lines.append(metric.to_prometheus())
        
        return "\n\n".join(lines)
    
    def reset(self):
        """Reset all metrics."""
        with self._lock:
            for metric in self._metrics.values():
                if hasattr(metric, 'reset'):
                    metric.reset()