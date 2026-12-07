"""APEX-GGA Unified Tri-Tier Generalist Gaming Agent (GGA API 1.3 Compliant).

Integrates all 8 architectural breakthroughs into one clean ``Agent.step(obs, tools) -> Action``:
1. ProtocolStateGuard — exact game-boundary, mid-episode reload/relaunch, refusal & lag handling
2. BriefParser — zero-LLM legal-control, start/restart, and genre-prior extraction
3. VisualAnalyzer + MotionTrailEncoder — sub-6ms features + zero-token temporal velocity trails
4. CausalControlLedger — deterministic code-verified action->effect ledger (solves Coach Amnesia)
5. ScoreTelemetry — HUD progress velocity & SCORE_STALLED stagnation detection
6. ControllerRuntime — AST-sandboxed, 4-frame shadow-verified micro-controllers + 6 wake guards
7. CoachTrustGate + PhaseScheduler — causal lift Coach gating + 4-phase 600s time-budgeting
8. CrossGameMemory — continual learning across all 32 sequential games (zero game-ID leakage)
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from .brief_parser import BriefParser, GameBriefProfile
from .coach_gate import CoachDirective, CoachTrustGate, GateDecision, PhaseScheduler
from .config import ApexConfig
from .controller_sandbox import ControllerRuntime
from .ledger import CausalControlLedger
from .lifecycle import LifecycleEvent, ProtocolStateGuard
from .meta_memory import CrossGameMemory
from .protocol import Action, Observation, ToolSpec, sanitize_action
from .reactive_policy import ReactiveGeneralistPolicy
from .score_telemetry import ScoreTelemetry, TelemetryStatus
from .vision import FrameFeatures, MotionTrailEncoder, VisualAnalyzer
from .vlm_backend import LocalVLMClient


class ApexAgent:
    """APEX-GGA v2.0: Tri-Tier Adaptive Perception-Execution Agent."""

    def __init__(self, config: ApexConfig | None = None) -> None:
        self.cfg = config or ApexConfig()
        self.guard = ProtocolStateGuard(enable_reload_forensics=self.cfg.enable_reload_forensics)
        self.vision = VisualAnalyzer(
            analysis_w=self.cfg.analysis_width,
            analysis_h=self.cfg.analysis_height,
            frozen_eps=self.cfg.frozen_diff_eps,
            scene_shift_eps=self.cfg.scene_shift_eps,
        )
        self.motion_encoder = MotionTrailEncoder(
            max_side=self.cfg.actor_image_max_side,
            draw_grid=True,
            enable_trails=self.cfg.enable_motion_trails,
        )
        self.ledger = CausalControlLedger()
        self.telemetry = ScoreTelemetry(
            stagnation_window_s=self.cfg.stagnation_window_s,
            enable_stagnation=self.cfg.enable_score_stagnation,
        )
        self.controllers = ControllerRuntime(
            budget_ms=self.cfg.controller_budget_ms,
            enabled=self.cfg.enable_controllers,
        )
        self.coach_gate = CoachTrustGate(
            max_age_s=self.cfg.coach_max_age_s,
            min_trust=self.cfg.coach_min_trust,
            high_motion_threshold=self.cfg.high_motion_ignore_threshold,
            enabled=self.cfg.enable_coach_trust_gate,
        )
        self.phase_scheduler = PhaseScheduler(
            episode_duration_s=self.cfg.episode_duration_s,
            enabled=self.cfg.enable_phase_scheduler,
        )
        self.meta_memory = CrossGameMemory(enabled=self.cfg.enable_cross_game_memory)
        self.reactive = ReactiveGeneralistPolicy(seed=self.cfg.seed)
        self.vlm = LocalVLMClient(
            base_url=self.cfg.vlm_base_url,
            model_name=self.cfg.vlm_model_name,
            actor_timeout_s=self.cfg.vlm_timeout_s,
            coach_timeout_s=self.cfg.coach_timeout_s,
        )

        # Per-game ephemeral state (strictly reset on game boundaries)
        self.brief: GameBriefProfile = GameBriefProfile()
        self._recent_features: deque[tuple[float, FrameFeatures]] = deque(maxlen=8)
        self._coach_snapshots: deque[tuple[float, bytes]] = deque(maxlen=12)
        self._coach_lock = threading.Lock()
        self._coach_directive: CoachDirective | None = None
        self._coach_busy: bool = False
        self._last_coach_launch_s: float = -999.0
        self._last_vlm_actor_s: float = -999.0
        self._last_followed_coach: bool = False
        self._parametric_ctrl_installed: bool = False
        self._episode_commit_s: float = 0.40

        # Telemetry & profiling metrics (cumulative across 32-game sequential session)
        self.step_latencies_ms: list[float] = []
        self.tier_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self._total_ctrl_steps: int = 0
        self._total_ctrl_ejections: int = 0
        self._total_reloads_handled: int = 0
        self._total_dead_clicks_pruned: int = 0
        self.last_motion_preview_jpeg: bytes = b""
        self.last_event: LifecycleEvent | None = None
        self.last_telemetry: TelemetryStatus | None = None
        self.last_gate: GateDecision | None = None

    def _reset_for_new_game(self, obs: Observation) -> None:
        # Commit completed game statistics into continual meta-memory
        if self.guard.turn_in_game > 0 or self.telemetry.cumulative_progress > 0:
            self._total_ctrl_steps += self.controllers.stats.steps_run
            self._total_ctrl_ejections += self.controllers.stats.ejections
            self._total_reloads_handled += self.guard.reload_count_in_game
            self._total_dead_clicks_pruned += len(self.ledger.verified_dead_clicks)
            self.meta_memory.finalize_episode(
                genre_prior=self.brief.genre_prior,
                cumulative_progress=self.telemetry.cumulative_progress,
                controller_steps=self.controllers.stats.steps_run,
                controller_ejections=self.controllers.stats.ejections,
                commit_used_s=self._episode_commit_s,
            )

        info = obs.info or {}
        self.brief = BriefParser.parse(
            str(info.get("description", "")),
            str(info.get("controls", "")),
        )
        self._episode_commit_s = self.meta_memory.commit_horizon_for(
            self.brief.genre_prior, self.brief.recommended_commit_s
        )
        self.vision.reset_game()
        self.ledger.reset_for_new_game()
        self.telemetry.reset_for_new_game()
        self.controllers.reset_for_new_game()
        self.coach_gate.reset_for_new_game()
        self.reactive.reset_for_new_game()
        self._recent_features.clear()
        self._coach_snapshots.clear()
        with self._coach_lock:
            self._coach_directive = None
        self._last_coach_launch_s = -999.0
        self._last_vlm_actor_s = -999.0
        self._last_followed_coach = False
        self._parametric_ctrl_installed = False

    def _handle_browser_recovery(self, elapsed_s: float) -> None:
        """Reset screen-local state on mid-episode reload/relaunch while preserving verified controls."""
        self.vision.reset_screen_cache()
        self.ledger.on_browser_reload()
        self.telemetry.on_browser_reload(elapsed_s)
        self.controllers.eject("browser_recovery")
        self.reactive.on_browser_reload()
        with self._coach_lock:
            self._coach_directive = None
        self._parametric_ctrl_installed = False

    def _maybe_launch_async_coach(
        self,
        elapsed_s: float,
        feat: FrameFeatures,
        tel: TelemetryStatus,
        phase_cfg: Any,
    ) -> None:
        """Launch Tier-2 Async Background Thinking Coach without blocking Tier-0/1."""
        if not self.cfg.enable_async_coach or not self.vlm.is_available():
            return
        urgent = tel.is_score_stalled or tel.is_frozen_stuck or feat.is_scene_shift
        min_gap = self.cfg.coach_urgent_cooldown_s if urgent else phase_cfg.coach_interval_s
        if (elapsed_s - self._last_coach_launch_s) < min_gap:
            return
        with self._coach_lock:
            if self._coach_busy:
                return
            self._coach_busy = True
        self._last_coach_launch_s = elapsed_s

        # Snapshot 4 temporal frames (t-10s, t-4s, t-1s, NOW) cleanly before spawning thread
        snaps = list(self._coach_snapshots)
        picked: list[tuple[str, bytes]] = []
        for target_dt in (10.0, 4.0, 1.0, 0.0):
            target_t = elapsed_s - target_dt
            if snaps:
                best = min(snaps, key=lambda pair: abs(pair[0] - target_t))
                lbl = "NOW" if target_dt == 0.0 else f"t-{int(target_dt)}s"
                picked.append((lbl, best[1]))
        strip_jpeg = self.motion_encoder.encode_coach_strip(picked, feat.crop_box)
        ledger_txt = self.ledger.render_prompt_table(8) if self.cfg.enable_causal_ledger else "LEDGER: disabled"
        brief_ref = self.brief
        recent_feats_snapshot = list(self._recent_features)

        def _worker() -> None:
            try:
                directive = self.vlm.query_coach(
                    strip_jpeg=strip_jpeg,
                    brief=brief_ref,
                    ledger_text=ledger_txt,
                    elapsed_s=elapsed_s,
                    phase=phase_cfg,
                    stalled=tel.is_score_stalled,
                    frozen=tel.is_frozen_stuck,
                )
                if directive is not None:
                    with self._coach_lock:
                        self._coach_directive = directive
                    self.tier_counts[2] += 1
                    # Shadow-verify any controller synthesized by the Thinking Coach
                    if directive.controller_code and phase_cfg.allow_controller_synthesis:
                        self.controllers.install_candidate(
                            name=directive.controller_name,
                            code=directive.controller_code,
                            recent_features=recent_feats_snapshot,
                            now_s=elapsed_s,
                            ttl_s=45.0,
                        )
            finally:
                with self._coach_lock:
                    self._coach_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def _maybe_install_parametric_controller(self, elapsed_s: float, tel: TelemetryStatus, phase_cfg: Any) -> None:
        """Shadow-verify and activate a fast genre-grounded closed-loop Tier-0 controller."""
        if (
            not self.cfg.enable_controllers
            or self.controllers.active
            or self._parametric_ctrl_installed
            or tel.is_frozen_stuck
            or len(self._recent_features) < 3
        ):
            return
        if self.brief.genre_prior in ("shooter", "racing_reflex") and elapsed_s >= 1.2:
            name, code = self.reactive.build_parametric_controller_code(self.brief)
            ok, _ = self.controllers.install_candidate(
                name=name,
                code=code,
                recent_features=list(self._recent_features),
                now_s=elapsed_s,
                ttl_s=60.0 if phase_cfg.name != "DISCOVERY" else 25.0,
            )
            if ok:
                self._parametric_ctrl_installed = True

    def step(self, obs: Observation, tools: list[ToolSpec] | None = None) -> Action:
        """GGA API 1.3 decision entrypoint. Guaranteed <90s, targeting <25ms on Tier 0."""
        t0 = time.perf_counter()

        # 1. Exact API 1.3 Lifecycle & Browser Reload Forensics
        ev = self.guard.inspect(obs)
        self.last_event = ev
        if ev.is_new_game:
            self._reset_for_new_game(obs)
        elif ev.is_browser_recovery:
            self._handle_browser_recovery(obs.elapsed_s)

        # 2. Sub-6ms Visual Perception & Frame Feature Extraction
        img, feat = self.vision.analyze(obs.image, subframes=obs.frames)
        self._recent_features.append((obs.elapsed_s, feat))
        if not self._coach_snapshots or (obs.elapsed_s - self._coach_snapshots[-1][0]) >= 0.8:
            self._coach_snapshots.append((obs.elapsed_s, obs.image))

        # 3. HUD Score & Reward-Stagnation Telemetry
        tel = self.telemetry.update(obs.elapsed_s, feat)
        self.last_telemetry = tel

        # 4. Exact 1-Step Lag Causal Credit Assignment (never runs on new game / browser reload)
        if not ev.is_new_game and not ev.is_browser_recovery:
            if self.cfg.enable_causal_ledger:
                self.ledger.attribute_outcome(
                    elapsed_s=obs.elapsed_s,
                    ok=ev.previous_action_ok,
                    skipped_by_notice=ev.previous_action_skipped_by_notice,
                    diff_mean=feat.diff_mean,
                    is_scene_shift=feat.is_scene_shift,
                    progress_delta=tel.progress_delta,
                    change_bbox=feat.change_bbox_norm,
                )
            self.coach_gate.update_outcome(
                followed_coach=self._last_followed_coach,
                progress_delta=tel.progress_delta,
                ok=ev.previous_action_ok,
            )

        # 5. Episode Phase & Causal Coach Trust Gate
        remaining_s = obs.info.get("remaining_s") if isinstance(obs.info, dict) else None
        phase = self.phase_scheduler.current_phase(obs.elapsed_s, remaining_s)
        with self._coach_lock:
            directive = self._coach_directive
        gate = self.coach_gate.evaluate(
            directive=directive,
            elapsed_s=obs.elapsed_s,
            motion_energy_ema=tel.motion_energy_ema,
            is_score_stalled=tel.is_score_stalled,
            is_frozen_stuck=tel.is_frozen_stuck,
        )
        self.last_gate = gate

        # 6. Trigger Async Tier-2 Background Coach when due (non-blocking!)
        self._maybe_launch_async_coach(obs.elapsed_s, feat, tel, phase)

        # 7. Tri-Tier Action Dispatch
        action: Action | None = None

        # 7a. Immediate lifecycle recovery on reload/frozen/initial menu screen
        if ev.is_browser_recovery or tel.is_frozen_stuck or ev.turn_in_game == 0:
            action = self.reactive.menu_or_restart_action(
                self.brief, feat, self.ledger, is_recovery=(ev.is_browser_recovery or tel.is_frozen_stuck)
            )
            self._last_followed_coach = False
            self.tier_counts[0] += 1

        # 7b. Timed Program Commit Governor: let healthy running `sequence` finish via <5ms `skip`
        #     unless a scene shift, freeze, or intense hazard spike requires immediate preemption!
        if (
            action is None
            and obs.program_left_s > 0.12
            and obs.program_left_s <= self.cfg.commit_max_s * phase.commit_scale
            and not feat.is_scene_shift
            and not tel.is_frozen_stuck
            and self.brief.genre_prior not in ("racing_reflex", "dungeon_turn")
        ):
            action = Action("skip", {}, {"tier": 0, "source": "commit_governor_skip", "left_s": round(obs.program_left_s, 2)})
            self.tier_counts[0] += 1

        # 7c. Tier-0 Verified Sandboxed Micro-Controller (AutoPILOT 5.0 Hz closed-loop!)
        if action is None:
            self._maybe_install_parametric_controller(obs.elapsed_s, tel, phase)
            if self.controllers.active:
                action = self.controllers.step(feat, obs.elapsed_s, tel, ev.is_browser_recovery)
                if action is not None:
                    self._last_followed_coach = False
                    self.tier_counts[0] += 1

        # 7d. Tier-1 Fast Motion-Aware VLM Actor (when offline local GPU VLM server is live)
        if (
            action is None
            and self.cfg.enable_vlm_actor
            and self.vlm.is_available()
            and (obs.elapsed_s - self._last_vlm_actor_s) >= self.cfg.actor_min_interval_s
        ):
            prior_jpegs = [jpeg for _, jpeg in (obs.history + obs.frames[:-1])[-3:]]
            banner = f"t={obs.elapsed_s:.1f}s dPix={feat.diff_mean:.3f} mode={phase.name} coach={'ON' if gate.follow_coach else 'OFF'}"
            actor_jpeg, _ = self.motion_encoder.encode_actor_frame(img, feat.crop_box, prior_jpegs, telemetry_banner=banner)
            self.last_motion_preview_jpeg = actor_jpeg
            vlm_act, vlm_dt = self.vlm.query_actor(
                actor_jpeg=actor_jpeg,
                brief=self.brief,
                feat=feat,
                ledger=self.ledger,
                phase=phase,
                directive=directive,
                gate=gate,
                elapsed_s=obs.elapsed_s,
            )
            self._last_vlm_actor_s = obs.elapsed_s
            if vlm_dt > 0:
                self.meta_memory.record_vlm_latency(vlm_dt)
            if vlm_act is not None:
                action = vlm_act
                self._last_followed_coach = gate.follow_coach
                self.tier_counts[1] += 1

        # 7e. Tier-0 Generalist CV Reflex & UCB1 Legal-Control Fallback (<25ms guaranteed!)
        if action is None:
            action = self.reactive.step(
                brief=self.brief,
                feat=feat,
                ledger=self.ledger,
                telemetry=tel,
                phase=phase,
                directive=directive,
                follow_coach=gate.follow_coach,
            )
            self._last_followed_coach = gate.follow_coach and directive is not None
            self.tier_counts[0] += 1

        # Record for exact 1-step-lag causal attribution on next turn
        self.ledger.record_sent(action)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.step_latencies_ms.append(dt_ms)
        if len(self.step_latencies_ms) > 5000:
            self.step_latencies_ms = self.step_latencies_ms[-2500:]
        return action

    def render_diagnostic_frame(self, obs: Observation) -> bytes:
        """Render the exact motion-trail + 0-999 coordinate grid view seen by the VLM Actor."""
        img, feat = self.vision.analyze(obs.image, subframes=obs.frames)
        prior_jpegs = [jpeg for _, jpeg in (obs.history + obs.frames[:-1])[-3:]]
        banner = (
            f"APEX-GGA | t={obs.elapsed_s:.1f}s | {self.brief.genre_prior} | "
            f"dPix={feat.diff_mean:.3f} | ents={len(feat.entities)} | ctrl={'ON' if self.controllers.active else 'OFF'}"
        )
        jpeg, _ = self.motion_encoder.encode_actor_frame(img, feat.crop_box, prior_jpegs, telemetry_banner=banner, jpeg_quality=92)
        return jpeg

    def get_diagnostics(self) -> dict[str, Any]:
        """Return structured latency, tier-usage, ledger, and forensics telemetry."""
        lats = sorted(self.step_latencies_ms)
        n = len(lats)
        p50 = lats[n // 2] if n else 0.0
        p95 = lats[min(n - 1, int(n * 0.95))] if n else 0.0
        p99 = lats[min(n - 1, int(n * 0.99))] if n else 0.0
        return {
            "turns": n,
            "latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2), "p99": round(p99, 2), "max": round(max(lats) if lats else 0.0, 2)},
            "tier_counts": dict(self.tier_counts),
            "ledger_verified_controls": len(self.ledger.records),
            "dead_clicks_pruned": self._total_dead_clicks_pruned + len(self.ledger.verified_dead_clicks),
            "reloads_handled": self._total_reloads_handled + self.guard.reload_count_in_game,
            "controller_steps": self._total_ctrl_steps + self.controllers.stats.steps_run,
            "controller_ejections": self._total_ctrl_ejections + self.controllers.stats.ejections,
            "coach_followed": self.coach_gate.coach_followed_count,
            "coach_ignored": self.coach_gate.coach_ignored_count,
            "cross_game_episodes": self.meta_memory.games_completed,
        }


# Standard Kaggle GGA entrypoint alias
Agent = ApexAgent
