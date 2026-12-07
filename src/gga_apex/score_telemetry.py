"""HUD Numeric/Visual Score Telemetry & Reward-Stagnation Detector (SCORE_STALLED).

Addresses Bottleneck #3 of existing public GGA solutions:
Current public baselines only detect pixel-frozen screens (``FROZEN_EPS``). If an agent
drives in circles or shoots empty space, pixels move so ``FROZEN`` never triggers, even
though score stays flat for minutes. ``ScoreTelemetry`` tracks incremental HUD strip
updates, visual novelty, and scene progress over a sliding window to emit ``SCORE_STALLED``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .vision import FrameFeatures


@dataclass(slots=True)
class TelemetryStatus:
    """Real-time progress and stagnation signals."""

    progress_delta: float = 0.0
    cumulative_progress: float = 0.0
    frozen_streak: int = 0
    is_frozen_stuck: bool = False
    is_score_stalled: bool = False
    stall_duration_s: float = 0.0
    motion_energy_ema: float = 0.0
    regime_shifts: int = 0


class ScoreTelemetry:
    """Sliding-window HUD activity & stagnation monitor."""

    def __init__(self, stagnation_window_s: float = 35.0, enable_stagnation: bool = True) -> None:
        self.window_s = stagnation_window_s
        self.enable_stagnation = enable_stagnation
        self._history: deque[tuple[float, float]] = deque()
        self.cumulative_progress: float = 0.0
        self.last_progress_time_s: float = 0.0
        self.frozen_streak: int = 0
        self.motion_ema: float = 0.0
        self.regime_shifts: int = 0
        self._seen_states: set[tuple[int, int, int]] = set()

    def reset_for_new_game(self) -> None:
        self._history.clear()
        self.cumulative_progress = 0.0
        self.last_progress_time_s = 0.0
        self.frozen_streak = 0
        self.motion_ema = 0.0
        self.regime_shifts = 0
        self._seen_states.clear()

    def on_browser_reload(self, elapsed_s: float) -> None:
        self.frozen_streak = 0
        self.last_progress_time_s = elapsed_s

    def update(self, elapsed_s: float, feat: FrameFeatures) -> TelemetryStatus:
        """Update progress proxy, frozen streak, motion EMA, and SCORE_STALLED flag."""
        self.motion_ema = 0.72 * self.motion_ema + 0.28 * max(feat.diff_mean, feat.subframe_motion)

        if feat.is_frozen:
            self.frozen_streak += 1
        else:
            self.frozen_streak = 0

        if feat.is_scene_shift:
            self.regime_shifts += 1

        # Composite progress signal:
        # 1. Localized HUD strip changes (score/money/floor/timer tick while rest isn't a full wipe)
        hud_signal = 0.0
        if not feat.is_scene_shift:
            hud_raw = max(feat.hud_top_diff, feat.hud_bottom_diff)
            if 0.002 < hud_raw < 0.18:
                hud_signal = min(0.08, hud_raw * 1.4)

        # 2. Visual state novelty (quantized luma/entropy/entity count tuple -> detects new levels/areas)
        state_key = (
            int(feat.mean_luma * 24),
            int(feat.color_entropy_proxy * 24),
            len(feat.entities),
        )
        novelty = 0.0
        if state_key not in self._seen_states:
            self._seen_states.add(state_key)
            novelty = 0.035

        # 3. Active non-degenerate gameplay interaction (counted in cumulative telemetry, NOT stagnation window!)
        active_play = 0.010 if (0.008 < feat.diff_mean < 0.20 and len(feat.entities) >= 2) else 0.0

        meaningful_progress = hud_signal + novelty
        progress_delta = meaningful_progress + active_play
        self.cumulative_progress += progress_delta
        self._history.append((elapsed_s, meaningful_progress))
        while self._history and (elapsed_s - self._history[0][0]) > self.window_s:
            self._history.popleft()

        if hud_signal > 0.004 or novelty > 0.01 or feat.is_scene_shift:
            self.last_progress_time_s = elapsed_s

        stall_dur = max(0.0, elapsed_s - self.last_progress_time_s)
        window_hud_progress = sum(p for _, p in self._history)

        # SCORE_STALLED fires when screen is actively moving, enough episode time has passed,
        # yet real HUD/novelty progress has plateaued over the stagnation window.
        is_stalled = (
            self.enable_stagnation
            and elapsed_s >= self.window_s * 0.75
            and not feat.is_frozen
            and stall_dur >= self.window_s * 0.65
            and window_hud_progress < 0.12
        )

        return TelemetryStatus(
            progress_delta=progress_delta,
            cumulative_progress=self.cumulative_progress,
            frozen_streak=self.frozen_streak,
            is_frozen_stuck=self.frozen_streak >= 3,
            is_score_stalled=is_stalled,
            stall_duration_s=stall_dur,
            motion_energy_ema=self.motion_ema,
            regime_shifts=self.regime_shifts,
        )
