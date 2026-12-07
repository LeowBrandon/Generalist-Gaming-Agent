"""Cross-Game Continual Meta-Memory for GGA's Single-Instance 32-Game Session.

Strictly separates:
- Per-game ephemeral state (wiped on game boundaries and reload/relaunch), vs.
- Generalizable cross-game priors (VLM RTT calibration, genre commit-horizon adaptation,
  controller verification reliability, and menu-dismissal priors) — zero game-ID leakage!
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenrePrior:
    """Running cross-game statistics for an inferred gameplay archetype."""

    episodes: int = 0
    avg_progress: float = 0.0
    preferred_commit_s: float = 0.40
    controller_win_rate: float = 0.50


class CrossGameMemory:
    """Persistent continual-learning store carried cleanly across all 32 sequential games."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.games_completed: int = 0
        self.vlm_latency_ema_s: float = 0.32
        self.genre_priors: dict[str, GenrePrior] = {}
        self.menu_dismissal_winners: dict[str, int] = {"click_play": 1, "press_space": 1, "press_enter": 1}
        self.history_log: list[dict[str, float | str | int]] = []

    def record_vlm_latency(self, latency_s: float) -> None:
        if not self.enabled or latency_s <= 0:
            return
        self.vlm_latency_ema_s = 0.80 * self.vlm_latency_ema_s + 0.20 * latency_s

    def record_menu_win(self, kind: str) -> None:
        if not self.enabled:
            return
        self.menu_dismissal_winners[kind] = self.menu_dismissal_winners.get(kind, 0) + 1

    def commit_horizon_for(self, genre_prior: str, default_s: float) -> float:
        """Select optimal timed sequence commit duration calibrated to live VLM latency."""
        if not self.enabled:
            return default_s
        gp = self.genre_priors.get(genre_prior)
        base = gp.preferred_commit_s if gp and gp.episodes > 0 else default_s
        # Scale gently with measured VLM latency so sequences bridge inference pauses smoothly
        latency_floor = min(0.85, max(0.20, self.vlm_latency_ema_s * 1.15))
        if genre_prior in ("racing_reflex", "dungeon_turn"):
            return max(0.20, min(0.45, base))
        return max(latency_floor, min(1.20, base))

    def finalize_episode(
        self,
        genre_prior: str,
        cumulative_progress: float,
        controller_steps: int,
        controller_ejections: int,
        commit_used_s: float,
    ) -> None:
        """Summarize completed game into generalizable cross-game priors (no game-specific data)."""
        self.games_completed += 1
        if not self.enabled:
            return
        gp = self.genre_priors.setdefault(genre_prior, GenrePrior(preferred_commit_s=commit_used_s))
        gp.episodes += 1
        gp.avg_progress = ((gp.episodes - 1) * gp.avg_progress + cumulative_progress) / gp.episodes
        ctrl_quality = 1.0 if controller_steps > 20 and controller_ejections <= 2 else 0.35
        gp.controller_win_rate = 0.7 * gp.controller_win_rate + 0.3 * ctrl_quality
        # Mild adaptation of commit horizon toward faster reflexes if progress was low
        if cumulative_progress < 0.5:
            gp.preferred_commit_s = max(0.20, gp.preferred_commit_s * 0.92)
        self.history_log.append(
            {
                "episode": self.games_completed,
                "genre": genre_prior,
                "progress": round(cumulative_progress, 3),
                "vlm_ema_s": round(self.vlm_latency_ema_s, 3),
            }
        )
