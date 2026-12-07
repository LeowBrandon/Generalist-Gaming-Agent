"""Configuration dataclass for APEX-GGA across GPU (RTX Pro 6000) and CPU modes."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class ApexConfig:
    """Unified tuning knobs for APEX-GGA Tri-Tier Execution Architecture."""

    # Serving / Backend configuration
    vlm_base_url: str = os.getenv("APEX_VLM_URL", "http://127.0.0.1:8001/v1")
    vlm_model_name: str = os.getenv("APEX_VLM_MODEL", "flashnext")
    vlm_timeout_s: float = 12.0
    coach_timeout_s: float = 28.0
    enable_vlm_actor: bool = os.getenv("APEX_ENABLE_VLM", "1") == "1"
    enable_async_coach: bool = os.getenv("APEX_ENABLE_COACH", "1") == "1"
    enable_controllers: bool = os.getenv("APEX_ENABLE_CONTROLLERS", "1") == "1"

    # Ablation & Feature Toggles (all True in full APEX-GGA)
    enable_motion_trails: bool = True
    enable_causal_ledger: bool = True
    enable_score_stagnation: bool = True
    enable_coach_trust_gate: bool = True
    enable_reload_forensics: bool = True
    enable_phase_scheduler: bool = True
    enable_cross_game_memory: bool = True

    # Real-time timing & lockstep redline budgets
    tier0_budget_ms: float = 25.0          # Hard target well inside 130 ms GGA lockstep redline
    controller_budget_ms: float = 20.0     # Max per-step runtime for sandboxed micro-controllers
    commit_max_s: float = 1.2              # Max timed sequence hold before re-checking with VLM
    actor_min_interval_s: float = 0.20     # 5 Hz ceiling when VLM is ultra-fast
    coach_cadence_s: float = 14.0          # Nominal async background coach refresh period
    coach_urgent_cooldown_s: float = 5.0   # Minimum gap on urgent stagnation/death wakes

    # Visual perception parameters
    analysis_width: int = 160              # Downsampled width for <8ms Tier-0 visual analytics
    analysis_height: int = 100
    actor_image_max_side: int = 768        # Single cropped frame with motion trails (50% fewer tokens vs 2-frame!)
    coach_image_max_side: int = 512        # Compact 4-frame strip for thinking coach
    frozen_diff_eps: float = 0.00035       # True frozen threshold (single-tile grid moves change ~0.001-0.002!)
    scene_shift_eps: float = 0.24          # Large structural jump -> menu/level/death wake event
    stagnation_window_s: float = 35.0      # Sliding window for SCORE_STALLED detection
    episode_duration_s: float = 600.0      # Official GGA 10-minute episode clock

    # Coach Trust Gate thresholds
    coach_max_age_s: float = 22.0          # Hard staleness horizon for tactical coach directives
    coach_min_trust: float = 0.35          # Below this empirical trust, Actor ignores Coach
    high_motion_ignore_threshold: float = 0.085  # High arcade velocity favors reactive reflexes over slow text coach

    # Deterministic seed for reproducible exploration
    seed: int = int(os.getenv("GGA_SEED", "42"))
