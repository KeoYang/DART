"""
Driving Context Guard - 驾驶情境守卫（P0-4 修复）

This module provides driving context evaluation to prevent
interrupting the driver during critical driving situations.

Key features:
- Evaluates driving safety based on vehicle state
- Prevents cognitive overload during dangerous moments
- Priority-based interruption filtering
- Configurable safety rules

Safety Critical: This is a P0-level safety feature.
"""

from enum import Enum
from typing import Dict, Any, Optional, Deque, List
from dataclasses import dataclass, replace
from collections import deque, Counter
import logging
import threading
import time


logger = logging.getLogger("agent_sdk.driving_context_guard")


class TriggerPriority(Enum):
    """
    Trigger priority levels for driving context evaluation.
    
    Higher priority = more important to interrupt the driver.
    """
    LOW = 10          # Low priority: general info, optional features
    NORMAL = 30       # Normal: routine notifications, reminders
    HIGH = 50         # High: important alerts, warnings
    CRITICAL = 70      # Critical: urgent safety warnings
    EMERGENCY = 99     # Emergency: life-threatening situations (always interrupt)


class DrivingRiskLevel(Enum):
    """
    Risk level of current driving situation.
    """
    SAFE = "safe"           # Safe to interrupt
    LOW_RISK = "low_risk"   # Minor risk, allow normal priority
    MEDIUM_RISK = "medium_risk"  # Moderate risk, allow high priority
    HIGH_RISK = "high_risk"  # High risk, allow only critical
    EXTREME_RISK = "extreme_risk"  # Extreme risk, only emergency


@dataclass
class DrivingRiskThresholdConfig:
    """
    驾驶风险阈值配置。

    默认值保持现有行为，仅把硬编码阈值收敛为可注入配置。
    """

    high_risk_speed_kmh: float = 100.0
    high_risk_turn_signal_speed_kmh: float = 80.0
    high_risk_steering_angle_deg: float = 45.0
    high_risk_navigation_speed_kmh: float = 80.0

    medium_risk_speed_high_kmh: float = 80.0
    medium_risk_speed_kmh: float = 60.0
    medium_risk_turn_signal_speed_kmh: float = 40.0
    medium_risk_steering_speed_kmh: float = 20.0
    medium_risk_steering_angle_deg: float = 20.0

    low_risk_speed_kmh: float = 10.0


class DebounceConfig:
    """
    防抖配置（P1-7: 防抖机制）
    
    配置防抖机制的参数，包括时间窗口、滞后时间、阈值滞回等。
    """
    
    def __init__(
        self,
        enable_debounce: bool = True,           # 是否启用防抖
        window_size: int = 5,                    # 滑动窗口大小（采样点数）
        sampling_rate: float = 10.0,            # 采样率（Hz）
        hysteresis_seconds: float = 3.0,         # 滞后时间（秒）
        threshold_hysteresis: float = 0.1,      # 阈值滞回比例（10%）
        min_stable_samples: int = 3             # 最小稳定样本数
    ):
        """
        初始化防抖配置
        
        Args:
            enable_debounce: 是否启用防抖机制
            window_size: 滑动窗口大小（采样点数）
            sampling_rate: 采样率（Hz）
            hysteresis_seconds: 滞后时间（秒）
            threshold_hysteresis: 阈值滞回比例（10%）
            min_stable_samples: 最小稳定样本数
        """
        self.enable_debounce = enable_debounce
        self.window_size = window_size
        self.sampling_rate = sampling_rate
        self.hysteresis_seconds = hysteresis_seconds
        self.threshold_hysteresis = threshold_hysteresis
        self.min_stable_samples = min_stable_samples


@dataclass
class SignalSample:
    """
    信号采样点（P1-7: 防抖机制）
    
    存储单个采样点的数据，包括时间戳和车辆状态。
    """
    timestamp: float
    speed: float
    steering_angle: float
    gear: str
    risk_level: DrivingRiskLevel


class SignalHistory:
    """
    信号历史缓存（P1-7: 防抖机制）
    
    设计要点：
    1. 使用 deque(maxlen=...) 实现定长滑动窗口，防止内存泄漏
    2. 所有操作使用 RLock 保护，确保线程安全
    3. 提供安全的公共接口，避免外部直接访问内部数据
    
    已修复：
    - Bug 1: get_smoothed_value() 空列表除零错误
    - Bug 3: 破坏封装（添加安全接口）
    - Bug 4: _get_dominant_risk_level 破坏封装（新增方法）
    """
    
    def __init__(self, config: DebounceConfig):
        """
        初始化信号历史缓存
        
        Args:
            config: 防抖配置
        """
        self.config = config
        self._samples: Deque[SignalSample] = deque(maxlen=config.window_size)
        self._lock = threading.RLock()
    
    def add_sample(
        self,
        speed: float,
        steering_angle: float,
        gear: str,
        risk_level: DrivingRiskLevel
    ) -> None:
        """
        添加采样点
        
        Args:
            speed: 车速（km/h）
            steering_angle: 方向盘角度（度）
            gear: 档位
            risk_level: 风险等级
        """
        with self._lock:
            sample = SignalSample(
                timestamp=time.time(),
                speed=speed,
                steering_angle=steering_angle,
                gear=gear,
                risk_level=risk_level
            )
            self._samples.append(sample)
    
    def get_smoothed_value(self, key: str) -> float:
        """
        获取平滑后的值
        
        已修复 Bug 1: 添加空列表检查，防止 ZeroDivisionError
        
        Args:
            key: 要平滑的字段名（"speed" 或 "steering_angle"）
            
        Returns:
            平滑后的值
        """
        with self._lock:
            if not self._samples:
                return 0.0
            
            values = []
            for sample in self._samples:
                if key == "speed":
                    values.append(sample.speed)
                elif key == "steering_angle":
                    values.append(sample.steering_angle)
            
            # 修复：添加空列表检查
            if not values:
                return 0.0
            
            return sum(values) / len(values)
    
    def get_sample_count(self) -> int:
        """
        获取当前样本数量
        
        已修复 Bug 3: 提供安全的公共接口，避免外部直接访问 _samples
        
        Returns:
            样本数量
        """
        with self._lock:
            return len(self._samples)
    
    def get_all_risk_levels(self) -> List[DrivingRiskLevel]:
        """
        获取所有历史风险等级（安全接口）
        
        已修复 Bug 4: 新增安全接口，避免外部直接访问 _samples
        
        Returns:
            所有历史风险等级列表
        """
        with self._lock:
            return [sample.risk_level for sample in self._samples]
    
    def get_dominant_risk_level(self, default_level: DrivingRiskLevel) -> DrivingRiskLevel:
        """
        获取历史中出现频率最高的风险等级（安全接口）
        
        已修复 Bug 4: 封装主导风险等级计算逻辑，避免外部直接访问 _samples
        
        Args:
            default_level: 默认风险等级（当历史为空时返回）
            
        Returns:
            主导风险等级
        """
        with self._lock:
            if not self._samples:
                return default_level
            
            levels = [sample.risk_level for sample in self._samples]
            counter = Counter(levels)
            dominant, _ = counter.most_common(1)[0]
            return dominant
    
    def get_stable_duration(self, risk_level: DrivingRiskLevel) -> float:
        """
        获取当前风险等级持续的时长
        
        Args:
            risk_level: 风险等级
            
        Returns:
            持续时长（秒）
        """
        with self._lock:
            if not self._samples:
                return 0.0
            
            current_time = time.time()
            duration = 0.0
            
            # 从最新到最旧查找相同风险等级的样本
            for sample in reversed(self._samples):
                if sample.risk_level == risk_level:
                    duration = current_time - sample.timestamp
                else:
                    break
            
            return duration
    
    def get_risk_level_consistency(self, target_level: DrivingRiskLevel) -> int:
        """
        获取目标风险等级在窗口内的出现次数
        
        Args:
            target_level: 目标风险等级
            
        Returns:
            出现次数
        """
        with self._lock:
            count = 0
            for sample in self._samples:
                if sample.risk_level == target_level:
                    count += 1
            return count
    
    def clear(self) -> None:
        """
        清空历史
        """
        with self._lock:
            self._samples.clear()


class DrivingContextGuard:
    """
    驾驶情境守卫：评估当前是否适合打扰驾驶员（P0-4 修复 + P1-7: 防抖机制）。
    
    This guard evaluates the current driving context to determine
    if it's safe to interrupt the driver with agent-triggered
    notifications or interactions.
    
    Key principles:
    - Safety is always the first priority
    - Prevent cognitive overload during critical driving moments
    - Priority-based filtering for different risk levels
    - Debounce mechanism to filter signal noise (P1-7)
    
    Example:
        >>> guard = DrivingContextGuard()
        >>> 
        >>> # Check if it's safe to trigger an agent
        >>> context = {
        ...     "sys.vehicle.gear": "D",
        ...     "sys.vehicle.speed_kmh": 60,
        ...     "sys.vehicle.aeb_active": False,
        ...     "sys.vehicle.turn_signal": "OFF"
        ... }
        >>> 
        >>> is_safe = guard.is_safe_to_interrupt(
        ...     context_memory=context,
        ...     trigger_priority=TriggerPriority.NORMAL.value
        ... )
        >>> print(is_safe)
        True
    """
    
    def __init__(
        self,
        strict_mode: bool = True,
        debounce_config: Optional[DebounceConfig] = None,
        risk_threshold_config: Optional[DrivingRiskThresholdConfig] = None,
    ):
        """
        Initialize driving context guard.
        
        Args:
            strict_mode: If True, be more conservative (default: True)
                       In automotive safety scenarios, strict mode is recommended
            debounce_config: 防抖配置（如果为None，使用默认配置）
            risk_threshold_config: 风险阈值配置（如果为None，使用默认配置）
        """
        self.strict_mode = strict_mode
        self._lock = threading.RLock()
        self._risk_thresholds = risk_threshold_config or DrivingRiskThresholdConfig()
        self._validate_risk_threshold_config(self._risk_thresholds)
        
        # 防抖配置 (P1-7)
        self.debounce_config = debounce_config or DebounceConfig()
        
        # 信号历史缓存 (P1-7)
        self._signal_history = SignalHistory(self.debounce_config)
        
        # 滞后机制状态 (P1-7)
        self._last_high_risk_time = 0.0
        self._current_locked_risk_level: Optional[DrivingRiskLevel] = None
        
        # Safety rules configuration
        self._min_priority_by_risk = {
            DrivingRiskLevel.SAFE: 0,
            DrivingRiskLevel.LOW_RISK: TriggerPriority.LOW.value,
            DrivingRiskLevel.MEDIUM_RISK: TriggerPriority.NORMAL.value,
            DrivingRiskLevel.HIGH_RISK: TriggerPriority.HIGH.value,
            DrivingRiskLevel.EXTREME_RISK: TriggerPriority.EMERGENCY.value,  # Only allow emergency
        }
        
        if not strict_mode:
            # More permissive in non-strict mode
            self._min_priority_by_risk[DrivingRiskLevel.MEDIUM_RISK] = TriggerPriority.LOW.value
            self._min_priority_by_risk[DrivingRiskLevel.HIGH_RISK] = TriggerPriority.NORMAL.value

    @staticmethod
    def _validate_risk_threshold_config(config: DrivingRiskThresholdConfig) -> None:
        numeric_fields = (
            config.high_risk_speed_kmh,
            config.high_risk_turn_signal_speed_kmh,
            config.high_risk_steering_angle_deg,
            config.high_risk_navigation_speed_kmh,
            config.medium_risk_speed_high_kmh,
            config.medium_risk_speed_kmh,
            config.medium_risk_turn_signal_speed_kmh,
            config.medium_risk_steering_speed_kmh,
            config.medium_risk_steering_angle_deg,
            config.low_risk_speed_kmh,
        )
        if any(v < 0 for v in numeric_fields):
            raise ValueError("Risk thresholds must be non-negative")

        if config.high_risk_speed_kmh <= config.medium_risk_speed_high_kmh:
            raise ValueError(
                "high_risk_speed_kmh must be greater than medium_risk_speed_high_kmh"
            )
        if config.medium_risk_speed_high_kmh <= config.medium_risk_speed_kmh:
            raise ValueError(
                "medium_risk_speed_high_kmh must be greater than medium_risk_speed_kmh"
            )
        if config.medium_risk_speed_kmh <= config.low_risk_speed_kmh:
            raise ValueError(
                "medium_risk_speed_kmh must be greater than low_risk_speed_kmh"
            )
    
    def is_safe_to_interrupt(
        self,
        context_memory: Dict[str, Any],
        trigger_priority: int,
        feature_id: Optional[str] = None
    ) -> bool:
        """
        Evaluate if it's safe to interrupt the driver (增强版 with P1-7 防抖机制).
        
        This is the main entry point for driving context evaluation.
        
        Args:
            context_memory: Shared memory dictionary with vehicle state
            trigger_priority: Priority of the trigger (0-100)
            feature_id: Optional feature identifier for logging
            
        Returns:
            True if it's safe to interrupt the driver
        """
        with self._lock:
            # 1. 提取车辆状态
            gear = context_memory.get("sys.vehicle.gear", "P")
            speed = float(context_memory.get("sys.vehicle.speed_kmh", 0))
            steering_angle = float(context_memory.get("sys.vehicle.steering_angle", 0))
            
            # 2. 原始风险等级评估（瞬时判断）
            raw_risk_level = self._evaluate_risk_level(context_memory)
            
            # 3. 应用防抖机制 (P1-7)
            if self.debounce_config.enable_debounce:
                risk_level = self._apply_debounce(
                    raw_risk_level=raw_risk_level,
                    speed=speed,
                    steering_angle=steering_angle,
                    gear=gear
                )
            else:
                risk_level = raw_risk_level
            
            # 4. 添加到历史缓存
            # 关键修复（Bug 5）: 必须存储 raw_risk_level 而非 risk_level
            # 原因：存储平滑后的输出会导致正反馈循环，造成状态死锁
            # 重要：必须在 _apply_debounce 之后调用，因为防抖需要访问历史数据
            self._signal_history.add_sample(
                speed=speed,
                steering_angle=steering_angle,
                gear=gear,
                risk_level=raw_risk_level  # 必须存入未经防抖的 raw_risk_level
            )
            
            # 5. 获取最小优先级
            min_priority = self._min_priority_by_risk[risk_level]
            
            # 6. 检查优先级
            is_safe = trigger_priority >= min_priority
            
            # 7. 记录决策
            self._log_decision(
                context_memory=context_memory,
                raw_risk_level=raw_risk_level,
                debounced_risk_level=risk_level,
                trigger_priority=trigger_priority,
                min_priority=min_priority,
                is_safe=is_safe,
                feature_id=feature_id
            )
            
            return is_safe
    
    def _apply_debounce(
        self,
        raw_risk_level: DrivingRiskLevel,
        speed: float,
        steering_angle: float,
        gear: str
    ) -> DrivingRiskLevel:
        """
        应用防抖机制 (P1-7)
        
        包括：
        1. 滞后机制（Hysteresis）
        2. 时间窗口平滑
        3. 阈值滞回（Threshold Hysteresis）
        
        已修复 Bug 3: 使用安全接口 get_sample_count() 而非直接访问 _samples
        已修复 Bug 4: 使用安全接口 get_dominant_risk_level() 而非直接访问 _samples
        
        Args:
            raw_risk_level: 原始风险等级
            speed: 车速（km/h）
            steering_angle: 方向盘角度（度）
            gear: 档位
            
        Returns:
            防抖后的风险等级
        """
        now = time.time()
        
        # ===== 机制1: 阈值滞回（Threshold Hysteresis） - 修复版本 =====
        # 如果当前处于高风险锁定状态，检查是否需要保持锁定
        if self._current_locked_risk_level in (DrivingRiskLevel.HIGH_RISK, DrivingRiskLevel.EXTREME_RISK):
            # 检查当前瞬时状态是否已经降级
            if raw_risk_level.value in ["medium_risk", "low_risk", "safe"]:
                # 检查是否达到"滞回释放阈值"
                # 只有降到90以下（而不是95）才允许解除高风险锁定
                if not self._is_high_risk_transition_possible(speed, steering_angle, gear):
                    # 速度虽然掉到了100以下（95），但还没掉到90以下，强制保持 HIGH_RISK
                    return self._current_locked_risk_level
                else:
                    # 已达到释放阈值（90以下），解除锁定
                    self._current_locked_risk_level = None
            else:
                # 仍然处于高风险状态，保持锁定
                return self._current_locked_risk_level
        
        # ===== 机制2: 时间窗口平滑 =====
        # 修复 Bug 3: 使用安全接口
        sample_count = self._signal_history.get_sample_count()
        if sample_count >= self.debounce_config.min_stable_samples:
            # 计算窗口内风险等级的稳定性
            consistency = self._signal_history.get_risk_level_consistency(raw_risk_level)
            consistency_ratio = consistency / min(sample_count, self.debounce_config.window_size)
            
            # 如果一致性不足，使用历史中的主导等级
            if consistency_ratio < 0.6:  # 至少60%的样本一致
                # 修复 Bug 4: 使用安全接口
                smoothed_level = self._signal_history.get_dominant_risk_level(DrivingRiskLevel.SAFE)
                return smoothed_level
        
        # ===== 更新高风险锁定状态 =====
        if raw_risk_level.value in ["high_risk", "extreme_risk"]:
            # 记录最后一次高风险时间，用于未来可能的滞后判断
            self._last_high_risk_time = now
            self._current_locked_risk_level = raw_risk_level
        
        return raw_risk_level
    
    def _is_high_risk_transition_possible(
        self,
        speed: float,
        steering_angle: float,
        gear: str
    ) -> bool:
        """
        检查是否可以从高风险降级 (P1-7)
        
        使用滞回阈值：需要更严格的条件才能降级
        
        Args:
            speed: 车速（km/h）
            steering_angle: 方向盘角度（度）
            gear: 档位
            
        Returns:
            True 如果可以降级（即已达到释放阈值）
        """
        # 使用滞回阈值（阈值滞回10%）
        # 例如：正常阈值45度，降级需要低于40.5度
        hysteresis_factor = 1.0 - self.debounce_config.threshold_hysteresis
        
        # 检查方向盘角度
        steering_threshold = self._risk_thresholds.high_risk_steering_angle_deg * hysteresis_factor
        if abs(steering_angle) > steering_threshold:
            return False
        
        # 检查速度
        speed_threshold = self._risk_thresholds.high_risk_speed_kmh * hysteresis_factor
        if speed > speed_threshold:
            return False
        
        return True
    
    def _evaluate_risk_level(
        self,
        context_memory: Dict[str, Any]
    ) -> DrivingRiskLevel:
        """
        Evaluate risk level of current driving situation.
        
        Args:
            context_memory: Shared memory dictionary with vehicle state
            
        Returns:
            Risk level enum
        """
        # Extract vehicle state from shared memory
        gear = context_memory.get("sys.vehicle.gear", "P")
        speed = float(context_memory.get("sys.vehicle.speed_kmh", 0))
        is_aeb_active = bool(context_memory.get("sys.vehicle.aeb_active", False))
        is_ldw_active = bool(context_memory.get("sys.vehicle.ldw_active", False))  # Lane Departure Warning
        is_fcw_active = bool(context_memory.get("sys.vehicle.fcw_active", False))  # Forward Collision Warning
        turn_signal = context_memory.get("sys.vehicle.turn_signal", "OFF")
        is_parking = bool(context_memory.get("sys.vehicle.is_parking", False))
        steering_angle = float(context_memory.get("sys.vehicle.steering_angle", 0))
        is_navigation_active = bool(context_memory.get("sys.navigation.active", False))
        thresholds = self._risk_thresholds
        
        # Check for extreme risk situations (CRITICAL)
        if is_aeb_active:
            # AEB is active = imminent collision, don't interrupt
            return DrivingRiskLevel.EXTREME_RISK
        
        if gear == "R" or is_parking:
            # Reversing or parking = high risk, don't interrupt
            return DrivingRiskLevel.EXTREME_RISK
        
        if is_fcw_active:
            # Forward collision warning = high risk
            return DrivingRiskLevel.EXTREME_RISK
        
        # Check for high risk situations (HIGH)
        if is_ldw_active:
            # Lane departure warning = high risk
            return DrivingRiskLevel.HIGH_RISK
        
        if speed > thresholds.high_risk_speed_kmh:
            # High speed = high risk
            return DrivingRiskLevel.HIGH_RISK
        
        if speed > thresholds.high_risk_turn_signal_speed_kmh and turn_signal != "OFF":
            # High speed with turn signal = lane change at high speed
            return DrivingRiskLevel.HIGH_RISK
        
        if abs(steering_angle) > thresholds.high_risk_steering_angle_deg:
            # Sharp turn = high cognitive load
            return DrivingRiskLevel.HIGH_RISK
        
        if speed > thresholds.high_risk_navigation_speed_kmh and is_navigation_active:
            # High speed with navigation = high cognitive load
            return DrivingRiskLevel.HIGH_RISK
        
        # Check for medium risk situations (MEDIUM)
        if speed > thresholds.medium_risk_speed_high_kmh:
            # Speeding > 80 km/h = medium risk
            return DrivingRiskLevel.MEDIUM_RISK
        
        if speed > thresholds.medium_risk_speed_kmh:
            # Speeding > 60 km/h = medium risk
            return DrivingRiskLevel.MEDIUM_RISK
        
        if speed > thresholds.medium_risk_turn_signal_speed_kmh and turn_signal != "OFF":
            # Moderate speed with turn signal
            return DrivingRiskLevel.MEDIUM_RISK
        
        if (
            speed > thresholds.medium_risk_steering_speed_kmh
            and abs(steering_angle) > thresholds.medium_risk_steering_angle_deg
        ):
            # Moderate speed with steering
            return DrivingRiskLevel.MEDIUM_RISK
        
        if is_navigation_active:
            # Navigation active = medium cognitive load
            return DrivingRiskLevel.MEDIUM_RISK
        
        # Check for low risk situations (LOW)
        if speed > thresholds.low_risk_speed_kmh:
            # Low speed = low risk
            return DrivingRiskLevel.LOW_RISK
        
        # Otherwise, safe to interrupt
        return DrivingRiskLevel.SAFE
    
    def _log_decision(
        self,
        context_memory: Dict[str, Any],
        raw_risk_level: DrivingRiskLevel,
        debounced_risk_level: DrivingRiskLevel,
        trigger_priority: int,
        min_priority: int,
        is_safe: bool,
        feature_id: Optional[str] = None
    ):
        """
        Log the interruption decision for monitoring and debugging (增强版 P1-7).
        
        Args:
            context_memory: Shared memory dictionary
            raw_risk_level: 原始风险等级（未经防抖）
            debounced_risk_level: 防抖后的风险等级
            trigger_priority: Trigger priority
            min_priority: Minimum priority for this risk level
            is_safe: Whether it's safe to interrupt
            feature_id: Optional feature identifier
        """
        speed = context_memory.get("sys.vehicle.speed_kmh", 0)
        gear = context_memory.get("sys.vehicle.gear", "P")
        
        # 构建日志消息（包含防抖信息）
        log_msg = (
            f"DrivingContextGuard decision: "
            f"raw_risk={raw_risk_level.value}, "
            f"debounced_risk={debounced_risk_level.value}, "
            f"trigger_priority={trigger_priority}, "
            f"min_priority={min_priority}, "
            f"safe={is_safe}, "
            f"speed={speed}km/h, "
            f"gear={gear}"
        )
        
        # 如果启用了防抖且风险等级被修正，添加详细信息
        if self.debounce_config.enable_debounce and raw_risk_level != debounced_risk_level:
            log_msg += f" [DEBOUNCE: {raw_risk_level.value} -> {debounced_risk_level.value}]"
        
        if feature_id:
            log_msg += f", feature={feature_id}"
        
        if is_safe:
            logger.info(log_msg)
        else:
            logger.warning(f"BLOCKED: {log_msg}")
    
    def get_risk_level(
        self,
        context_memory: Dict[str, Any]
    ) -> DrivingRiskLevel:
        """
        Get the current risk level without making a decision.
        
        Useful for monitoring and debugging.
        
        Args:
            context_memory: Shared memory dictionary with vehicle state
            
        Returns:
            Current risk level
        """
        with self._lock:
            return self._evaluate_risk_level(context_memory)
    
    def get_min_priority_for_risk(
        self,
        risk_level: DrivingRiskLevel
    ) -> int:
        """
        Get the minimum trigger priority for a given risk level.
        
        Args:
            risk_level: Risk level enum
            
        Returns:
            Minimum priority value (0-100)
        """
        with self._lock:
            return self._min_priority_by_risk.get(risk_level, 0)

    def get_risk_threshold_config(self) -> DrivingRiskThresholdConfig:
        """获取风险阈值配置副本。"""
        with self._lock:
            return replace(self._risk_thresholds)

    def set_risk_threshold_config(self, config: DrivingRiskThresholdConfig) -> None:
        """更新风险阈值配置（线程安全）。"""
        with self._lock:
            self._validate_risk_threshold_config(config)
            self._risk_thresholds = replace(config)
            logger.info(
                "DrivingContextGuard risk thresholds updated: "
                "high_speed=%s, medium_speed=%s, low_speed=%s",
                config.high_risk_speed_kmh,
                config.medium_risk_speed_kmh,
                config.low_risk_speed_kmh,
            )

    # ===== P1-7: 防抖机制调试和监控方法 =====
    
    def get_debounce_stats(self) -> Dict[str, Any]:
        """
        获取防抖机制的统计信息（P1-7）
        
        Returns:
            包含防抖统计信息的字典
        """
        with self._lock:
            return {
                "enabled": self.debounce_config.enable_debounce,
                "window_size": self.debounce_config.window_size,
                "hysteresis_seconds": self.debounce_config.hysteresis_seconds,
                "threshold_hysteresis": self.debounce_config.threshold_hysteresis,
                "min_stable_samples": self.debounce_config.min_stable_samples,
                "high_risk_speed_kmh": self._risk_thresholds.high_risk_speed_kmh,
                "medium_risk_speed_kmh": self._risk_thresholds.medium_risk_speed_kmh,
                "low_risk_speed_kmh": self._risk_thresholds.low_risk_speed_kmh,
                "current_locked_risk_level": self._current_locked_risk_level.value if self._current_locked_risk_level else None,
                "time_since_last_high_risk": time.time() - self._last_high_risk_time if self._last_high_risk_time > 0 else 0,
                "sample_count": self._signal_history.get_sample_count()
            }
    
    def get_signal_history_summary(self) -> Dict[str, Any]:
        """
        获取信号历史摘要（P1-7）
        
        Returns:
            包含信号历史摘要的字典
        """
        with self._lock:
            sample_count = self._signal_history.get_sample_count()
            
            if sample_count == 0:
                return {
                    "sample_count": 0,
                    "dominant_risk_level": None,
                    "recent_risk_levels": []
                }
            
            dominant_level = self._signal_history.get_dominant_risk_level(DrivingRiskLevel.SAFE)
            recent_levels = self._signal_history.get_all_risk_levels()
            
            return {
                "sample_count": sample_count,
                "dominant_risk_level": dominant_level.value,
                "recent_risk_levels": [level.value for level in recent_levels[-10:]]  # 最近10个样本
            }
    
    def reset_debounce_state(self) -> None:
        """
        重置防抖状态（P1-7）
        
        用于测试或特殊情况下的状态重置。
        注意：这会清空所有历史记录和锁定状态。
        """
        with self._lock:
            self._signal_history.clear()
            self._last_high_risk_time = 0.0
            self._current_locked_risk_level = None
            logger.info("DrivingContextGuard debounce state reset")
    
    def is_debounce_enabled(self) -> bool:
        """
        检查防抖机制是否启用（P1-7）
        
        Returns:
            True 如果防抖机制已启用
        """
        return self.debounce_config.enable_debounce
    
    def get_debounce_config(self) -> DebounceConfig:
        """
        获取防抖配置（P1-7）
        
        Returns:
            防抖配置对象的副本
        """
        return DebounceConfig(
            enable_debounce=self.debounce_config.enable_debounce,
            window_size=self.debounce_config.window_size,
            sampling_rate=self.debounce_config.sampling_rate,
            hysteresis_seconds=self.debounce_config.hysteresis_seconds,
            threshold_hysteresis=self.debounce_config.threshold_hysteresis,
            min_stable_samples=self.debounce_config.min_stable_samples
        )
    
    def set_debounce_config(self, config: DebounceConfig) -> None:
        """
        设置新的防抖配置（P1-7）
        
        注意：这会重置当前的信号历史缓存。
        
        Args:
            config: 新的防抖配置
        """
        with self._lock:
            self.debounce_config = config
            self._signal_history = SignalHistory(config)
            self._last_high_risk_time = 0.0
            self._current_locked_risk_level = None
            logger.info(f"DrivingContextGuard debounce config updated: window_size={config.window_size}")


# ============ Utility Functions ============

def is_safe_driving_context(
    context_memory: Dict[str, Any],
    trigger_priority: int,
    strict_mode: bool = True,
    risk_threshold_config: Optional[DrivingRiskThresholdConfig] = None,
) -> bool:
    """
    Convenience function to check if it's safe to interrupt.
    
    Args:
        context_memory: Shared memory dictionary with vehicle state
        trigger_priority: Priority of the trigger (0-100)
        strict_mode: If True, be more conservative
        risk_threshold_config: Optional risk threshold configuration
        
    Returns:
        True if it's safe to interrupt the driver
    """
    guard = DrivingContextGuard(
        strict_mode=strict_mode,
        risk_threshold_config=risk_threshold_config,
    )
    return guard.is_safe_to_interrupt(context_memory, trigger_priority)


def get_driving_risk_level(
    context_memory: Dict[str, Any],
    risk_threshold_config: Optional[DrivingRiskThresholdConfig] = None,
) -> str:
    """
    Convenience function to get the current driving risk level.
    
    Args:
        context_memory: Shared memory dictionary with vehicle state
        risk_threshold_config: Optional risk threshold configuration
        
    Returns:
        Risk level string (safe, low_risk, medium_risk, high_risk, extreme_risk)
    """
    guard = DrivingContextGuard(risk_threshold_config=risk_threshold_config)
    risk_level = guard.get_risk_level(context_memory)
    return risk_level.value
