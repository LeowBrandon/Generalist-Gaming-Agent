"""Exact GGA API 1.3 Lifecycle, Game-Boundary, Browser Reload, and Lag Alignment Guard.

Addresses the critical state-handling bugs documented in GGA forensics analyses:
1. Clock-drop-only checks miss mid-episode ``reload``/``relaunch`` events (the episode clock
   keeps advancing while the page reloads from its initial screen).
2. Two consecutive games where the first ends on its very first observation can share an
   equal timestamp with an empty ``last_action == {}``.
3. A refused action (``ok == False``) leaves the prior input program running — over-resetting
   cached targets on ``ok == False`` destroys valid state.
4. Local harness ``notice`` turns were replaced with ``skip`` and must not be counted as played.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from .protocol import Observation, RELOAD_CODES


@dataclass(slots=True)
class LifecycleEvent:
    """Structured classification of what happened between the previous and current observation."""

    is_new_game: bool = False
    is_browser_recovery: bool = False
    recovery_code: str | None = None
    previous_action_ok: bool | None = None
    previous_action_refused: bool = False
    previous_action_skipped_by_notice: bool = False
    previous_action_tool: str | None = None
    effective_frame: int | None = None
    wall_latency_s: float | None = None
    episode_index: int = 0
    turn_in_game: int = 0
    reasons: list[str] = field(default_factory=list)


class ProtocolStateGuard:
    """Deterministic API 1.3 state-transition and causal-alignment monitor."""

    def __init__(self, enable_reload_forensics: bool = True) -> None:
        self.enable_reload_forensics = enable_reload_forensics
        self.last_elapsed_s: float | None = None
        self.last_frame: int | None = None
        self.last_brief_hash: str | None = None
        self.episode_index: int = 0
        self.turn_in_game: int = 0
        self.reload_count_in_game: int = 0
        self.refusal_count_in_game: int = 0
        self.recent_rtt_s: list[float] = []

    @staticmethod
    def _brief_fingerprint(info: dict[str, Any]) -> str:
        desc = str(info.get("description", ""))
        ctrls = str(info.get("controls", ""))
        w = info.get("width", "")
        h = info.get("height", "")
        raw = f"{desc}||{ctrls}||{w}x{h}".encode("utf-8", errors="ignore")
        return hashlib.sha1(raw).hexdigest()[:16]

    def inspect(self, obs: Observation) -> LifecycleEvent:
        """Analyze ``obs`` and emit exact transition flags without false positives."""
        ev = LifecycleEvent(episode_index=self.episode_index)
        info = obs.info or {}
        last_action = obs.last_action if isinstance(obs.last_action, dict) else {}
        brief_hash = self._brief_fingerprint(info)
        elapsed = float(obs.elapsed_s)

        # 1. Detect game boundary (new game in the 32-game sequential session)
        if self.last_elapsed_s is None:
            ev.is_new_game = True
            ev.reasons.append("initial_episode")
        else:
            if elapsed < self.last_elapsed_s - 1e-6:
                ev.is_new_game = True
                ev.reasons.append("clock_drop")
            elif (
                self.enable_reload_forensics
                and abs(elapsed - self.last_elapsed_s) <= 1e-6
                and len(last_action) == 0
            ):
                # Previous game ended on its very first observation
                ev.is_new_game = True
                ev.reasons.append("equal_clock_empty_last_action")
            elif self.enable_reload_forensics and self.last_brief_hash and brief_hash != self.last_brief_hash:
                ev.is_new_game = True
                ev.reasons.append("brief_changed")
            elif (
                self.enable_reload_forensics
                and obs.frame is not None
                and self.last_frame is not None
                and obs.frame < self.last_frame
            ):
                ev.is_new_game = True
                ev.reasons.append("frame_counter_drop")

        # 2. Detect mid-episode browser reload / relaunch WITHOUT confusing with ok=False
        if not ev.is_new_game and self.enable_reload_forensics:
            dropped = last_action.get("dropped")
            if isinstance(dropped, list):
                for entry in dropped:
                    code = entry.get("code") if isinstance(entry, dict) else None
                    if code in RELOAD_CODES:
                        ev.is_browser_recovery = True
                        ev.recovery_code = str(code)
                        ev.reasons.append(f"browser_{code}")
                        self.reload_count_in_game += 1
                        break

        # 3. Inspect previous action report (never conflate refusal with reload!)
        if last_action:
            ev.previous_action_tool = last_action.get("tool")
            if "ok" in last_action:
                ev.previous_action_ok = bool(last_action["ok"])
                if not ev.previous_action_ok:
                    ev.previous_action_refused = True
                    self.refusal_count_in_game += 1
            if last_action.get("notice"):
                ev.previous_action_skipped_by_notice = True
            if isinstance(last_action.get("frame"), int):
                ev.effective_frame = int(last_action["frame"])
            rtt = last_action.get("wall_latency_s")
            if isinstance(rtt, (int, float)) and rtt >= 0:
                ev.wall_latency_s = float(rtt)
                self.recent_rtt_s.append(float(rtt))
                if len(self.recent_rtt_s) > 40:
                    self.recent_rtt_s.pop(0)

        # 4. Update episode counters
        if ev.is_new_game:
            if self.last_elapsed_s is not None:
                self.episode_index += 1
            self.turn_in_game = 0
            self.reload_count_in_game = 0
            self.refusal_count_in_game = 0
            ev.episode_index = self.episode_index
        else:
            self.turn_in_game += 1

        ev.turn_in_game = self.turn_in_game
        self.last_elapsed_s = elapsed
        self.last_frame = obs.frame
        self.last_brief_hash = brief_hash
        return ev

    @property
    def median_rtt_s(self) -> float:
        if not self.recent_rtt_s:
            return 0.05
        s = sorted(self.recent_rtt_s)
        return s[len(s) // 2]
