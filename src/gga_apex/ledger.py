"""Deterministic Verified Causal Control & UI State Ledger.

Eliminates the #1 structural bottleneck in existing Coach+Actor notebooks ("Coach Amnesia"):
instead of letting an LLM overwrite a 220-character free-text ``LEARNED`` string every 15s,
Python tracks exact 1-step-lag-aligned causal evidence for every key, combo, and screen region.
Verified facts persist cleanly across the full 10-minute episode and are injected as a compact,
uncorruptible grounded table into both Actor and Coach prompts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .protocol import Action, action_to_signature


@dataclass
class ControlRecord:
    """Empirical causal statistics for a single action signature."""

    signature: str
    tries: int = 0
    ok_count: int = 0
    refused_count: int = 0
    diff_sum: float = 0.0
    max_diff: float = 0.0
    progress_sum: float = 0.0
    scene_shifts: int = 0
    last_where: tuple[int, int, int, int] | None = None
    last_tried_s: float = 0.0

    @property
    def mean_diff(self) -> float:
        return self.diff_sum / max(1, self.ok_count)

    @property
    def ok_rate(self) -> float:
        return self.ok_count / max(1, self.tries)

    @property
    def mean_progress(self) -> float:
        return self.progress_sum / max(1, self.ok_count)

    @property
    def effect_label(self) -> str:
        if self.tries >= 2 and self.ok_rate < 0.25:
            return "REFUSED"
        if self.scene_shifts >= 1:
            return "MENU_OR_TRANSITION"
        if self.ok_count >= 3 and self.mean_diff < 0.005:
            return "DEAD_NOOP"
        if self.mean_progress > 0.02:
            return "HIGH_REWARD"
        if self.mean_diff >= 0.03:
            return "STRONG_CONTROL"
        if self.mean_diff >= 0.006:
            return "ACTIVE_CONTROL"
        return "WEAK"


class CausalControlLedger:
    """Code-verified action->effect and UI coordinate ledger (never overwritten by LLM text)."""

    def __init__(self) -> None:
        self.records: dict[str, ControlRecord] = {}
        self.pending_action: Action | None = None
        self.pending_sig: str | None = None
        self.verified_start_action: str | None = None
        self.verified_dead_clicks: set[tuple[int, int]] = set()
        self.total_updates: int = 0

    def reset_for_new_game(self) -> None:
        self.records.clear()
        self.pending_action = None
        self.pending_sig = None
        self.verified_start_action = None
        self.verified_dead_clicks.clear()
        self.total_updates = 0

    def on_browser_reload(self) -> None:
        """On mid-episode reload, clear pending credit assignment but KEEP verified game controls!"""
        self.pending_action = None
        self.pending_sig = None

    def record_sent(self, action: Action) -> None:
        """Stage the action sent on turn t so its effect is credited cleanly on turn t+1."""
        if action.tool == "skip":
            return
        self.pending_action = action
        self.pending_sig = action_to_signature(action)

    def attribute_outcome(
        self,
        elapsed_s: float,
        ok: bool | None,
        skipped_by_notice: bool,
        diff_mean: float,
        is_scene_shift: bool,
        progress_delta: float,
        change_bbox: tuple[int, int, int, int] | None,
    ) -> None:
        """Credit turn t+1 visual & HUD outcome to turn t's actually-executed action."""
        if self.pending_sig is None or skipped_by_notice:
            self.pending_action = None
            self.pending_sig = None
            return

        sig = self.pending_sig
        rec = self.records.get(sig)
        if rec is None:
            rec = ControlRecord(signature=sig)
            self.records[sig] = rec

        rec.tries += 1
        rec.last_tried_s = elapsed_s
        if ok is False:
            rec.refused_count += 1
        else:
            rec.ok_count += 1
            rec.diff_sum += diff_mean
            rec.max_diff = max(rec.max_diff, diff_mean)
            rec.progress_sum += progress_delta
            if is_scene_shift:
                rec.scene_shifts += 1
                if self.verified_start_action is None and elapsed_s < 35.0:
                    self.verified_start_action = sig
            if change_bbox is not None:
                rec.last_where = change_bbox

            # Mark spatial dead zones so neither Actor nor Coach re-clicks useless pixels
            if (
                self.pending_action is not None
                and self.pending_action.tool == "click"
                and rec.ok_count >= 3
                and rec.mean_diff < 0.005
            ):
                bx = int(self.pending_action.params.get("x", 0)) // 50 * 50
                by = int(self.pending_action.params.get("y", 0)) // 50 * 50
                self.verified_dead_clicks.add((bx, by))

        self.total_updates += 1
        self.pending_action = None
        self.pending_sig = None

    def is_dead_click(self, x: int, y: int) -> bool:
        return (int(x) // 50 * 50, int(y) // 50 * 50) in self.verified_dead_clicks

    def ucb_score(self, sig: str, exploration_c: float = 0.35) -> float:
        """Upper Confidence Bound priority for control discovery & exploitation."""
        rec = self.records.get(sig)
        if rec is None or rec.tries == 0:
            return 1.5  # Optimistic prior for untested legal controls
        if rec.effect_label in ("REFUSED", "DEAD_NOOP"):
            return 0.02
        import math
        exploit = min(1.0, rec.mean_diff * 4.5 + max(0.0, rec.mean_progress) * 10.0)
        explore = exploration_c * math.sqrt(math.log(self.total_updates + 2.0) / (rec.tries + 0.5))
        return exploit + explore

    def top_verified_controls(self, k: int = 6) -> list[ControlRecord]:
        items = [r for r in self.records.values() if r.tries > 0]
        items.sort(
            key=lambda r: (
                r.effect_label not in ("DEAD_NOOP", "REFUSED"),
                r.mean_progress * 4.0 + r.mean_diff + 0.15 * min(r.scene_shifts, 2),
                r.ok_count,
            ),
            reverse=True,
        )
        return items[:k]

    def dead_controls(self, k: int = 4) -> list[ControlRecord]:
        dead = [r for r in self.records.values() if r.effect_label in ("DEAD_NOOP", "REFUSED")]
        dead.sort(key=lambda r: r.tries, reverse=True)
        return dead[:k]

    def render_prompt_table(self, max_rows: int = 6) -> str:
        """Render an uncorruptible, compact (<150 token) ledger table for Actor/Coach."""
        lines: list[str] = []
        if self.verified_start_action:
            lines.append(f"VERIFIED_START: {self.verified_start_action}")
        top = self.top_verified_controls(max_rows)
        if top:
            lines.append("VERIFIED_CONTROLS:")
            for r in top:
                where = f" bbox={r.last_where}" if r.last_where else ""
                lines.append(
                    f"  - {r.signature}: {r.effect_label} (n={r.tries}, ok={r.ok_rate:.0%}, "
                    f"dPix={r.mean_diff:.3f}, prog={r.mean_progress:+.3f}{where})"
                )
        dead = self.dead_controls(3)
        if dead:
            lines.append("AVOID_NOOP_OR_REFUSED: " + ", ".join(f"{d.signature}({d.effect_label})" for d in dead))
        return "\n".join(lines) if lines else "VERIFIED_CONTROLS: none yet (explore legal brief controls first)"
