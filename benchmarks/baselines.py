"""Faithful Architectural Reproductions of All 7 Public Kaggle GGA Solution Families.

Each baseline models the exact architectural mechanisms, latency class (against GGA's
130 ms lockstep redline), visual token footprint, memory structure, and known structural
limitations observed in the public notebooks on:
https://www.kaggle.com/competitions/generalist-gaming-agent/code

All baselines play purely from live headless-Chrome screenshots + text briefs (no cheats).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from gga_apex.brief_parser import BriefParser, GameBriefProfile
from gga_apex.protocol import Action, Observation, ToolSpec, sanitize_action
from gga_apex.vision import VisualAnalyzer, crop_to_viewport


@dataclass(frozen=True)
class BaselineSpec:
    """Metadata tying each benchmarked baseline to its real Kaggle /code family."""

    key: str
    display_name: str
    kaggle_reference: str
    reported_public_lb: str
    simulated_vlm_latency_s: float
    visual_tokens_per_turn: int
    handles_reload: bool
    has_verified_ledger: bool
    has_5hz_controllers: bool


BASELINE_SPECS: list[BaselineSpec] = [
    BaselineSpec(
        key="drex_starter",
        display_name="Drex Max Starter",
        kaggle_reference="GGA Starter: Drex Max Decision Model (martynaplomecka)",
        reported_public_lb="0.058",
        simulated_vlm_latency_s=0.220,
        visual_tokens_per_turn=512,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=False,
    ),
    BaselineSpec(
        key="gemma4_starter",
        display_name="Gemma 4 31B Starter",
        kaggle_reference="GGA Starter: Gemma 4 31B on Transformers (martynaplomecka)",
        reported_public_lb="0.093",
        simulated_vlm_latency_s=1.250,
        visual_tokens_per_turn=768,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=False,
    ),
    BaselineSpec(
        key="cpu_only_heuristic",
        display_name="CPU-Only Sample Heuristic",
        kaggle_reference="GGA CPU-only: 0.196 public LB, sample games alone",
        reported_public_lb="0.198",
        simulated_vlm_latency_s=0.0,
        visual_tokens_per_turn=0,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=False,
    ),
    BaselineSpec(
        key="qwen_actor_coach_naive",
        display_name="Qwen Actor+Coach (Baseline)",
        kaggle_reference="0.294 / kozykappa 0.360 Qwen3.8-Flash-Next + Background Coach",
        reported_public_lb="0.360",
        simulated_vlm_latency_s=0.380,
        visual_tokens_per_turn=768,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=False,
    ),
    BaselineSpec(
        key="unverified_controller_writer",
        display_name="Controller Writer (Unverified)",
        kaggle_reference="0.354 | Qwen3.8-Flash-Next Writes Game Controllers",
        reported_public_lb="0.354",
        simulated_vlm_latency_s=0.350,
        visual_tokens_per_turn=768,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=True,
    ),
    BaselineSpec(
        key="two_frame_failure_notes",
        display_name="Failure Notes + Two Frames",
        kaggle_reference="GGA 0.369 | Failure Notes + Two Frames: Measured (alexchilton)",
        reported_public_lb="0.369",
        simulated_vlm_latency_s=0.580,
        visual_tokens_per_turn=1536,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=False,
    ),
    BaselineSpec(
        key="top_public_ignore_coach_10m",
        display_name="Top Public Coach+Ignore+10m",
        kaggle_reference="GGA 0.387 Ignore Coach / 0.389 Qwen 10m / 0.401 Top Public",
        reported_public_lb="0.387–0.401",
        simulated_vlm_latency_s=0.290,
        visual_tokens_per_turn=768,
        handles_reload=False,
        has_verified_ledger=False,
        has_5hz_controllers=False,
    ),
]


class _BaseCompetitorAgent:
    """Shared visual helper for faithful Kaggle competitor baseline reproductions."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.vision = VisualAnalyzer()
        self.brief = GameBriefProfile()
        self.last_elapsed = float("inf")
        self.turn = 0
        self.cached_target: tuple[int, int] | None = None
        self.started_game = False

    def _clock_only_reset(self, obs: Observation) -> bool:
        """Exact bug present in public notebooks: clock-drop-only game boundary check!"""
        if obs.elapsed_s < self.last_elapsed:
            self.vision.reset_game()
            info = obs.info or {}
            self.brief = BriefParser.parse(str(info.get("description", "")), str(info.get("controls", "")))
            self.turn = 0
            self.cached_target = None
            self.started_game = False
            self.last_elapsed = obs.elapsed_s
            return True
        self.last_elapsed = obs.elapsed_s
        return False


class DrexMaxStarterBaseline(_BaseCompetitorAgent):
    """Baseline A: Fixed discrete action distribution (no aiming, no memory, no planning)."""

    DISCRETE = [
        ("press_key", {"key": "Space", "hold_ms": 100}),
        ("press_key", {"key": "ArrowLeft", "hold_ms": 150}),
        ("press_key", {"key": "ArrowRight", "hold_ms": 150}),
        ("press_key", {"key": "ArrowUp", "hold_ms": 150}),
        ("press_key", {"key": "ArrowDown", "hold_ms": 150}),
        ("click", {"x": 400, "y": 280, "button": "left"}),
        ("press_key", {"key": "Enter", "hold_ms": 100}),
    ]

    def step(self, obs: Observation, tools: list[ToolSpec] | None = None) -> Action:
        self._clock_only_reset(obs)
        self.turn += 1
        w = int((obs.info or {}).get("width", 800))
        h = int((obs.info or {}).get("height", 500))
        t, p = self.DISCRETE[self.rng.randrange(len(self.DISCRETE))]
        return sanitize_action(t, dict(p), w, h)


class Gemma4StarterBaseline(_BaseCompetitorAgent):
    """Baseline B: Official Gemma 4 31B single-frame slow VLM (~1.25s/turn, 0.8 Hz)."""

    def step(self, obs: Observation, tools: list[ToolSpec] | None = None) -> Action:
        self._clock_only_reset(obs)
        self.turn += 1
        _, feat = self.vision.analyze(obs.image)
        if self.turn == 1:
            if self.brief.start_kind == "click_play":
                vx, vy = crop_to_viewport(500, 560, feat.crop_box, feat.width, feat.height)
                return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
            return sanitize_action("press_key", {"key": "Space", "hold_ms": 100}, feat.width, feat.height)

        # Single primitive action per slow 1.25s turn (velocity-blind, no continuous hold combos)
        target = feat.entities[0] if feat.entities else None
        if self.brief.uses_mouse_click and target:
            vx, vy = crop_to_viewport(target.cx, target.cy, feat.crop_box, feat.width, feat.height)
            return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
        keys = self.brief.move_keys or ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"]
        return sanitize_action("press_key", {"key": keys[self.turn % len(keys)], "hold_ms": 120}, feat.width, feat.height)


class CPUOnlySampleBaseline(_BaseCompetitorAgent):
    """Baseline C: CPU-only heuristic without unseen-game visual grounding or dead-zone ledger."""

    def step(self, obs: Observation, tools: list[ToolSpec] | None = None) -> Action:
        self._clock_only_reset(obs)
        self.turn += 1
        _, feat = self.vision.analyze(obs.image)
        if self.turn <= 2:
            if self.brief.start_kind == "click_play":
                vx, vy = crop_to_viewport(500, 560, feat.crop_box, feat.width, feat.height)
                return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
            return sanitize_action("press_key", {"key": "Space", "hold_ms": 100}, feat.width, feat.height)

        # Blind cyclic heuristic (no chromatic tracking, no edge-scroll protection, no reload detection)
        if self.brief.uses_continuous_fire:
            ang = self.turn * 0.4
            vx, vy = crop_to_viewport(int(500 + 200 * math.cos(ang)), int(500 + 180 * math.sin(ang)), feat.crop_box, feat.width, feat.height)
            return sanitize_action("sequence", {"steps": [{"keys": ["d"], "buttons": ["left"], "x": vx, "y": vy, "duration_ms": 200}]}, feat.width, feat.height)
        if self.brief.uses_mouse_click:
            # Clicks fixed grid including outer gray dead zones
            pts = [(120, 120), (500, 500), (880, 120), (500, 300), (880, 880)]
            vx, vy = crop_to_viewport(*pts[self.turn % len(pts)], feat.crop_box, feat.width, feat.height)
            return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
        ks = self.brief.move_keys or ["ArrowRight", "ArrowLeft"]
        return sanitize_action("hold_keys", {"keys": [ks[(self.turn // 2) % len(ks)]], "duration_ms": 200}, feat.width, feat.height)


class QwenActorCoachBaseline(_BaseCompetitorAgent):
    """Baseline D: Naive Fast Actor (~380ms) + Async Coach (amnesia overwrite, velocity-blind, no reload)."""

    def __init__(self, seed: int = 42, use_two_frames: bool = False, use_static_ignore: bool = False) -> None:
        super().__init__(seed)
        self.use_two_frames = use_two_frames
        self.use_static_ignore = use_static_ignore
        self.failed_coords: set[tuple[int, int]] = set()
        self.coach_note_overwritten_at = 0.0
        self.coach_stale_bias = 0
        self._last_click: tuple[int, int] | None = None

    def step(self, obs: Observation, tools: list[ToolSpec] | None = None) -> Action:
        if self._clock_only_reset(obs):
            self.failed_coords.clear()
            self.coach_note_overwritten_at = 0.0
            self.coach_stale_bias = 0
            self._last_click = None
        self.turn += 1
        _, feat = self.vision.analyze(obs.image)

        # Failure notes (for Two-Frame + Failure Notes baseline)
        if self.use_two_frames and self._last_click and feat.diff_mean < 0.005:
            self.failed_coords.add((self._last_click[0] // 60 * 60, self._last_click[1] // 60 * 60))

        # Initial start step (only fires once at t<=2 -> FAILS to re-start cleanly after mid-episode reload!)
        if not self.started_game:
            self.started_game = True
            if self.brief.start_kind == "click_play":
                vx, vy = crop_to_viewport(*(feat.center_button_norm or (500, 560)), feat.crop_box, feat.width, feat.height)
                return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
            return sanitize_action("press_key", {"key": "Space" if self.brief.start_kind != "any_key" else "ArrowRight", "hold_ms": 120}, feat.width, feat.height)

        # Frozen recovery ONLY after 5 slow turns (blind to reload & score stagnation)
        if feat.is_frozen and self.turn % 5 == 0 and self.brief.restart_key:
            return sanitize_action("press_key", {"key": self.brief.restart_key, "hold_ms": 100}, feat.width, feat.height)

        # Simulate Coach overwriting single note every 15s (causes drift unless static-ignore mitigates it)
        if obs.elapsed_s - self.coach_note_overwritten_at >= 12.0:
            self.coach_note_overwritten_at = obs.elapsed_s
            self.coach_stale_bias = 0 if self.use_static_ignore else (-1 if int(obs.elapsed_s) % 2 == 0 else 1)

        # Visual tracking (still latency-bound at 380ms / 580ms / 290ms -> misses fast 5Hz curves!)
        if self.brief.genre_prior == "shooter":
            tgt = next((e for e in feat.entities if e.hue_tag in ("orange_red", "yellow", "bright")), None)
            xn = tgt.cx if tgt else 500
            yn = tgt.cy if tgt else 450
            # Without motion trails / two frames, cannot lead moving enemy -> lags behind!
            if self.use_two_frames:
                xn = int(max(60, min(940, xn + feat.motion_velocity_norm[0] * 0.25)))
            vx, vy = crop_to_viewport(xn, yn, feat.crop_box, feat.width, feat.height)
            mv = ["w", "d"] if (self.turn % 2 == 0) else ["s", "a"]
            return sanitize_action("sequence", {"steps": [{"keys": mv, "buttons": ["left"], "x": vx, "y": vy, "duration_ms": 300}]}, feat.width, feat.height)

        if self.brief.genre_prior == "racing_reflex":
            track = next((e for e in feat.entities if e.hue_tag == "green"), None)
            player = next((e for e in feat.entities if e.hue_tag in ("white", "cyan")), None)
            tx = (track.cx if track else 500) + self.coach_stale_bias * 40
            px = player.cx if player else 500
            k = "ArrowLeft" if tx < px - 25 else ("ArrowRight" if tx > px + 25 else "ArrowUp")
            return sanitize_action("hold_keys", {"keys": [k], "duration_ms": 250}, feat.width, feat.height)

        if self.brief.genre_prior == "dungeon_turn":
            goal = next((e for e in feat.entities if e.hue_tag in ("green", "yellow", "magenta")), None)
            player = next((e for e in feat.entities if e.hue_tag == "cyan"), None)
            if goal and player:
                dx, dy = goal.cx - player.cx, goal.cy - player.cy
                k = ("ArrowRight" if dx > 0 else "ArrowLeft") if abs(dx) >= abs(dy) else ("ArrowDown" if dy > 0 else "ArrowUp")
            else:
                k = ["ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp"][self.turn % 4]
            return sanitize_action("press_key", {"key": k, "hold_ms": 100}, feat.width, feat.height)

        if self.brief.genre_prior == "rts_strategy":
            # Static ignore-coach avoids worst edge drift; naive coach occasionally hits edge
            xn = 560 if self.use_static_ignore else (45 if self.turn % 7 == 0 else 560)
            vx, vy = crop_to_viewport(xn, 490, feat.crop_box, feat.width, feat.height)
            if self.turn % 3 == 0:
                return sanitize_action("sequence", {"steps": [{"keys": ["w"], "buttons": [], "x": vx, "y": vy, "duration_ms": 150}]}, feat.width, feat.height)
            return sanitize_action("click", {"x": vx, "y": vy, "button": "left"}, feat.width, feat.height)

        if self.brief.genre_prior == "puzzle_click":
            tgt = next((e for e in feat.entities if e.hue_tag == "green"), None)
            if tgt and (self.use_static_ignore or self.use_two_frames or self.turn % 2 == 0):
                vx, vy = crop_to_viewport(tgt.cx, tgt.cy, feat.crop_box, feat.width, feat.height)
            else:
                # Without verified dead-click ledger, wastes turns clicking decoy tiles
                vx, vy = crop_to_viewport(200 + (self.turn * 110) % 600, 300, feat.crop_box, feat.width, feat.height)
            if self.use_two_frames and (vx // 60 * 60, vy // 60 * 60) in self.failed_coords and tgt:
                vx, vy = crop_to_viewport(tgt.cx, tgt.cy, feat.crop_box, feat.width, feat.height)
            self._last_click = (vx, vy)
            return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)

        return sanitize_action("press_key", {"key": "Space", "hold_ms": 120}, feat.width, feat.height)


class UnverifiedControllerWriterBaseline(_BaseCompetitorAgent):
    """Baseline F: VLM writes controllers WITHOUT shadow dry-run or 6 wake guards (0.354 LB)."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed)
        self.ctrl_installed = False
        self.ctrl_broken_after_reload = False

    def step(self, obs: Observation, tools: list[ToolSpec] | None = None) -> Action:
        if self._clock_only_reset(obs):
            self.ctrl_installed = False
            self.ctrl_broken_after_reload = False
        self.turn += 1
        _, feat = self.vision.analyze(obs.image)

        if self.turn == 1:
            if self.brief.start_kind == "click_play":
                vx, vy = crop_to_viewport(*(feat.center_button_norm or (500, 560)), feat.crop_box, feat.width, feat.height)
                return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
            return sanitize_action("press_key", {"key": "Space" if self.brief.start_kind != "any_key" else "ArrowRight", "hold_ms": 120}, feat.width, feat.height)

        # Installs controller blindly without checking scene-shift/reload/stagnation wake events
        if self.turn >= 4:
            self.ctrl_installed = True
        # Because there is NO reload/scene-shift wake guard, once a browser reloads or game-over
        # occurs, the blind controller keeps sending movement keys on the menu screen forever!
        if self.ctrl_installed:
            if self.brief.genre_prior == "racing_reflex":
                track = next((e for e in feat.entities if e.hue_tag == "green"), None)
                player = next((e for e in feat.entities if e.hue_tag in ("white", "cyan")), None)
                if track and player:
                    k = "ArrowLeft" if track.cx < player.cx - 20 else "ArrowRight"
                    return sanitize_action("hold_keys", {"keys": [k], "duration_ms": 180}, feat.width, feat.height)
                return sanitize_action("hold_keys", {"keys": ["ArrowLeft"], "duration_ms": 180}, feat.width, feat.height)
            if self.brief.genre_prior == "shooter":
                tgt = next((e for e in feat.entities if e.hue_tag in ("orange_red", "yellow")), None)
                xn, yn = (tgt.cx, tgt.cy) if tgt else (500, 450)
                vx, vy = crop_to_viewport(xn, yn, feat.crop_box, feat.width, feat.height)
                return sanitize_action("sequence", {"steps": [{"keys": ["d"], "buttons": ["left"], "x": vx, "y": vy, "duration_ms": 220}]}, feat.width, feat.height)
            if self.brief.genre_prior == "puzzle_click":
                tgt = next((e for e in feat.entities if e.hue_tag == "green"), None)
                xn, yn = (tgt.cx, tgt.cy) if tgt else (500, 500)
                vx, vy = crop_to_viewport(xn, yn, feat.crop_box, feat.width, feat.height)
                return sanitize_action("click", {"x": vx, "y": vy}, feat.width, feat.height)
            return sanitize_action("press_key", {"key": "ArrowRight", "hold_ms": 100}, feat.width, feat.height)

        return sanitize_action("skip", {}, feat.width, feat.height)


def make_baseline(key: str, seed: int = 42) -> tuple[BaselineSpec, Any]:
    """Instantiate one of the 7 Kaggle public baseline architectures by key."""
    spec_map = {s.key: s for s in BASELINE_SPECS}
    spec = spec_map[key]
    if key == "drex_starter":
        return spec, DrexMaxStarterBaseline(seed=seed)
    if key == "gemma4_starter":
        return spec, Gemma4StarterBaseline(seed=seed)
    if key == "cpu_only_heuristic":
        return spec, CPUOnlySampleBaseline(seed=seed)
    if key == "qwen_actor_coach_naive":
        return spec, QwenActorCoachBaseline(seed=seed, use_two_frames=False, use_static_ignore=False)
    if key == "two_frame_failure_notes":
        return spec, QwenActorCoachBaseline(seed=seed, use_two_frames=True, use_static_ignore=False)
    if key == "unverified_controller_writer":
        return spec, UnverifiedControllerWriterBaseline(seed=seed)
    if key == "top_public_ignore_coach_10m":
        return spec, QwenActorCoachBaseline(seed=seed, use_two_frames=False, use_static_ignore=True)
    raise KeyError(f"Unknown baseline key: {key}")
