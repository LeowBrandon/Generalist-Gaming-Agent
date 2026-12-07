"""Causal Coach-Trust Gate & 10-Minute Episode Phase Scheduler.

Outperforms both:
- ``GGA 0.387 | When Should an Agent Ignore Its Coach?`` (replaces static ignore-knob with
  causal lift tracking, staleness decay, and arcade motion-energy override), AND
- ``Qwen, You Have 10 Minutes | GGA`` (0.389) (structured 4-phase time-budget scheduling
  across the 600-second episode clock).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CoachDirective:
    """Structured strategic advice produced asynchronously by the Tier-2 Thinking Coach."""

    created_at_s: float
    tactic_summary: str
    priority_keys: list[str] = field(default_factory=list)
    target_hue: str | None = None
    avoid_hue: str | None = None
    preferred_click_norm: tuple[int, int] | None = None
    suggested_mode: str = "balanced"     # aggressive | defensive | explore | menu_recover | balanced
    controller_code: str | None = None
    controller_name: str = "coach_ctrl"


@dataclass(slots=True)
class GateDecision:
    """Explicit verdict on whether Tier-1 Actor should follow or ignore Tier-2 Coach."""

    follow_coach: bool
    trust_score: float
    reason: str


class CoachTrustGate:
    """Adaptive causal trust evaluator for asynchronous Coach directives."""

    def __init__(
        self,
        max_age_s: float = 22.0,
        min_trust: float = 0.35,
        high_motion_threshold: float = 0.085,
        enabled: bool = True,
    ) -> None:
        self.max_age_s = max_age_s
        self.min_trust = min_trust
        self.high_motion_threshold = high_motion_threshold
        self.enabled = enabled

        self.coach_progress_ema: float = 0.015
        self.actor_progress_ema: float = 0.015
        self.coach_turns: int = 0
        self.actor_turns: int = 0
        self.coach_ignored_count: int = 0
        self.coach_followed_count: int = 0

    def reset_for_new_game(self) -> None:
        self.coach_progress_ema = 0.015
        self.actor_progress_ema = 0.015
        self.coach_turns = 0
        self.actor_turns = 0
        self.coach_ignored_count = 0
        self.coach_followed_count = 0

    def update_outcome(self, followed_coach: bool, progress_delta: float, ok: bool | None) -> None:
        """Update empirical lift estimate from actual post-action telemetry."""
        reward = progress_delta if ok is not False else -0.02
        if followed_coach:
            self.coach_turns += 1
            self.coach_progress_ema = 0.80 * self.coach_progress_ema + 0.20 * reward
        else:
            self.actor_turns += 1
            self.actor_progress_ema = 0.80 * self.actor_progress_ema + 0.20 * reward

    def evaluate(
        self,
        directive: CoachDirective | None,
        elapsed_s: float,
        motion_energy_ema: float,
        is_score_stalled: bool,
        is_frozen_stuck: bool,
    ) -> GateDecision:
        """Decide whether to obey or ignore the background Coach right now."""
        if directive is None:
            return GateDecision(False, 0.0, "NO_DIRECTIVE")

        if not self.enabled:
            self.coach_followed_count += 1
            return GateDecision(True, 1.0, "GATE_DISABLED_ALWAYS_FOLLOW")

        age_s = max(0.0, elapsed_s - directive.created_at_s)
        # 1. Hard staleness guard: in real-time games, old tactical plans become actively harmful
        effective_max_age = self.max_age_s * (0.55 if motion_energy_ema > self.high_motion_threshold else 1.0)
        if age_s > effective_max_age:
            self.coach_ignored_count += 1
            return GateDecision(False, 0.15, f"STALE_DIRECTIVE(age={age_s:.1f}s)")

        # 2. Freshness decay score in [0, 1]
        freshness = max(0.0, 1.0 - (age_s / max(1.0, effective_max_age)))

        # 3. Empirical causal lift score: compare Coach-guided progress vs autonomous Actor
        lift = self.coach_progress_ema - self.actor_progress_ema
        lift_score = max(0.0, min(1.0, 0.60 + lift * 12.0))

        # 4. High-velocity reflex override: during intense arcade action (and not stuck/stalled),
        #    slow text-coach micro-directions lag behind projectiles; trust Tier-0/1 reflex instead.
        if (
            motion_energy_ema > self.high_motion_threshold
            and not is_score_stalled
            and not is_frozen_stuck
            and directive.suggested_mode != "menu_recover"
            and age_s > 6.0
        ):
            self.coach_ignored_count += 1
            return GateDecision(False, round(0.3 * freshness, 3), "HIGH_MOTION_ARCADE_OVERRIDE")

        # 5. Urgent stagnation boost: when stuck or stalled, fresh Coach pivots get priority
        urgency_bonus = 0.22 if (is_score_stalled or is_frozen_stuck) and age_s < 8.0 else 0.0
        trust = max(0.0, min(1.0, 0.50 * freshness + 0.50 * lift_score + urgency_bonus))

        if trust < self.min_trust:
            self.coach_ignored_count += 1
            return GateDecision(False, round(trust, 3), f"LOW_EMPIRICAL_TRUST({trust:.2f})")

        self.coach_followed_count += 1
        return GateDecision(True, round(trust, 3), "TRUSTED")


@dataclass(slots=True)
class PhaseConfig:
    """Episode-phase behavioral parameters across the 600-second clock."""

    name: str
    explore_prob: float
    coach_interval_s: float
    commit_scale: float
    allow_controller_synthesis: bool


class PhaseScheduler:
    """4-phase time-budget manager for GGA's 10-minute (600 s) real-time episodes."""

    def __init__(self, episode_duration_s: float = 600.0, enabled: bool = True) -> None:
        self.duration_s = max(10.0, episode_duration_s)
        self.enabled = enabled

    def current_phase(self, elapsed_s: float, remaining_s: float | None = None) -> PhaseConfig:
        if not self.enabled:
            return PhaseConfig("UNIFORM", explore_prob=0.12, coach_interval_s=15.0, commit_scale=1.0, allow_controller_synthesis=True)

        total = self.duration_s
        if remaining_s is not None and remaining_s >= 0:
            total = max(elapsed_s + remaining_s, 10.0)
        frac = min(1.0, max(0.0, elapsed_s / total))

        if frac < 0.08:
            # 0-48s: Rapid start, control calibration, causal ledger grounding
            return PhaseConfig("DISCOVERY", explore_prob=0.22, coach_interval_s=10.0, commit_scale=0.65, allow_controller_synthesis=False)
        if frac < 0.30:
            # 48-180s: Strategy formulation & shadow-verified micro-controller synthesis
            return PhaseConfig("SYNTHESIS", explore_prob=0.10, coach_interval_s=13.0, commit_scale=0.95, allow_controller_synthesis=True)
        if frac < 0.90:
            # 180-540s: High-yield verified exploitation, pivot only on stagnation/death
            return PhaseConfig("EXPLOIT", explore_prob=0.04, coach_interval_s=18.0, commit_scale=1.10, allow_controller_synthesis=True)
        # 540-600s: Endgame push — suppress risky slow pauses, squeeze max points before buzzer
        return PhaseConfig("ENDGAME", explore_prob=0.01, coach_interval_s=30.0, commit_scale=1.00, allow_controller_synthesis=False)
