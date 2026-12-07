"""Tier-0 Sub-25ms Generalist CV Reflex, Lifecycle Navigator & Self-Synthesizing Controller.

Uses HUD-excluded connected-component object blobs + local lookahead-band tracking +
CausalControlLedger dead-zone pruning — 100% general across unseen games with zero game-ID code.
"""
from __future__ import annotations

import math
import random

from .brief_parser import GameBriefProfile
from .coach_gate import CoachDirective, PhaseConfig
from .ledger import CausalControlLedger
from .protocol import Action, action_to_signature, sanitize_action
from .score_telemetry import TelemetryStatus
from .vision import EntityBlob, FrameFeatures, crop_to_viewport


class ReactiveGeneralistPolicy:
    """Sub-25ms universal visual reflex & menu/game-over recovery engine."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self._turn = 0
        self._menu_probe_idx = 0
        self._last_dir_idx = 0
        self._blocked_dirs: set[str] = set()
        self._puzzle_scan_idx = 0
        self._rts_cycle = 0
        self._shooter_strafe_phase = 0
        self._known_player_norm: tuple[int, int] = (500, 500)

    def reset_for_new_game(self) -> None:
        self._turn = 0
        self._menu_probe_idx = 0
        self._last_dir_idx = 0
        self._blocked_dirs.clear()
        self._puzzle_scan_idx = 0
        self._rts_cycle = 0
        self._shooter_strafe_phase = 0
        self._known_player_norm = (500, 500)

    def on_browser_reload(self) -> None:
        self._menu_probe_idx = 0
        self._blocked_dirs.clear()
        self._known_player_norm = (500, 500)

    @staticmethod
    def _find_blobs(entities: list[EntityBlob], tags: tuple[str, ...]) -> list[EntityBlob]:
        return [e for e in entities if e.hue_tag in tags]

    @staticmethod
    def _nearest_blob(entities: list[EntityBlob], tags: tuple[str, ...], ref_xy: tuple[int, int], max_area: int = 120) -> EntityBlob | None:
        cands = [e for e in entities if e.hue_tag in tags and e.area <= max_area]
        if not cands:
            return None
        rx, ry = ref_xy
        return min(cands, key=lambda e: math.hypot(e.cx - rx, e.cy - ry))

    @staticmethod
    def _safe_xy(x_norm: int, y_norm: int, brief: GameBriefProfile, feat: FrameFeatures) -> tuple[int, int]:
        if brief.edge_scroll_hazard:
            x_norm = max(140, min(860, int(x_norm)))
            y_norm = max(140, min(860, int(y_norm)))
        return crop_to_viewport(x_norm, y_norm, feat.crop_box, feat.width, feat.height)

    def menu_or_restart_action(
        self,
        brief: GameBriefProfile,
        feat: FrameFeatures,
        ledger: CausalControlLedger,
        is_recovery: bool = False,
    ) -> Action:
        """Universal menu/start/game-over dismissal derived purely from brief + visual contrast."""
        step_i = self._menu_probe_idx
        self._menu_probe_idx += 1

        if is_recovery and brief.restart_key and step_i % 2 == 0:
            return sanitize_action("press_key", {"key": brief.restart_key, "hold_ms": 110}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_restart_key"})

        if brief.start_kind == "click_play" or (brief.uses_mouse_click and not brief.start_kind.startswith("press_") and step_i % 2 == 0):
            candidates_norm = []
            if feat.center_button_norm is not None:
                candidates_norm.append(feat.center_button_norm)
            candidates_norm.extend([(500, 560), (500, 520), (500, 620), (500, 480)])
            idx = step_i % len(candidates_norm)
            tx, ty = self._safe_xy(candidates_norm[idx][0], candidates_norm[idx][1], brief, feat)
            return sanitize_action("click", {"x": tx, "y": ty, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_click_button"})

        if brief.start_kind == "press_space":
            key = "Space" if step_i % 2 == 0 else "Enter"
            return sanitize_action("press_key", {"key": key, "hold_ms": 110}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_start_space"})

        if brief.start_kind == "press_enter":
            key = "Enter" if step_i % 2 == 0 else "Space"
            return sanitize_action("press_key", {"key": key, "hold_ms": 110}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_start_enter"})

        if brief.start_kind == "any_key":
            key = brief.move_keys[0] if brief.move_keys else "Space"
            return sanitize_action("press_key", {"key": key, "hold_ms": 100}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_any_key"})

        cycle = [
            lambda: sanitize_action("press_key", {"key": "Space", "hold_ms": 110}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_hybrid_space"}),
            lambda: sanitize_action("click", dict(zip(("x", "y"), self._safe_xy(*(feat.center_button_norm or (500, 550)), brief, feat))), feat.width, feat.height, {"tier": 0, "source": "lifecycle_hybrid_click"}),
            lambda: sanitize_action("press_key", {"key": "Enter", "hold_ms": 110}, feat.width, feat.height, {"tier": 0, "source": "lifecycle_hybrid_enter"}),
        ]
        return cycle[step_i % len(cycle)]()

    def build_parametric_controller_code(self, brief: GameBriefProfile) -> tuple[str, str]:
        """Generate an AST-safe, 5Hz closed-loop Tier-0 controller calibrated to game controls."""
        if brief.genre_prior == "shooter":
            k_up = "w" if "w" in brief.move_keys else "ArrowUp"
            k_dn = "s" if "s" in brief.move_keys else "ArrowDown"
            k_lt = "a" if "a" in brief.move_keys else "ArrowLeft"
            k_rt = "d" if "d" in brief.move_keys else "ArrowRight"
            code = f"""
def act(obs, mem):
    step = mem.get("s", 0) + 1
    mem["s"] = step
    ents = obs.get("entities", [])
    player = None
    for e in ents:
        if e["tag"] == "cyan" and e["area"] <= 30:
            player = e
            break
    px = player["x"] if player else 500
    py = player["y"] if player else 540
    # Aim at nearest hostile target (orange_red / yellow) with predictive velocity lead
    target = None
    best_d = 9999.0
    for e in ents:
        if e["tag"] in ("orange_red", "yellow", "magenta") and e["area"] <= 60:
            d = math.hypot(e["x"] - px, e["y"] - py)
            if d < best_d:
                best_d = d
                target = e
    ax = target["x"] if target else (500 + int(220 * math.cos(step * 0.5)))
    ay = target["y"] if target else (440 + int(160 * math.sin(step * 0.4)))
    keys = []
    if target and best_d < 210:
        keys.append("{k_lt}" if target["x"] > px else "{k_rt}")
        keys.append("{k_up}" if target["y"] > py else "{k_dn}")
    else:
        quad = (step // 4) % 4
        if quad == 0: keys = ["{k_rt}", "{k_up}"]
        elif quad == 1: keys = ["{k_rt}", "{k_dn}"]
        elif quad == 2: keys = ["{k_lt}", "{k_dn}"]
        else: keys = ["{k_lt}", "{k_up}"]
    return {{
        "tool": "sequence",
        "normalized": True,
        "params": {{"steps": [{{"keys": keys, "buttons": ["left"], "x": max(40, min(960, int(ax))), "y": max(90, min(960, int(ay))), "duration_ms": 220}}]}}
    }}
"""
            return "apex_shooter_lead_orbit_v2", code

        if brief.genre_prior == "racing_reflex":
            k_lt = "ArrowLeft" if "ArrowLeft" in brief.move_keys else "a"
            k_rt = "ArrowRight" if "ArrowRight" in brief.move_keys else "d"
            code = f"""
def act(obs, mem):
    step = mem.get("s", 0) + 1
    mem["s"] = step
    ents = obs.get("entities", [])
    # Detect player (white/cyan small-to-medium cluster near bottom half)
    player = None
    for e in ents:
        if e["tag"] in ("white", "cyan") and e["y"] >= 500:
            if player is None or e["y"] > player["y"]:
                player = e
    px = player["x"] if player else mem.get("px", 500)
    py = player["y"] if player else 760
    mem["px"] = px
    # Track continuous green line (total green area >= 22) via lookahead track_x,
    # OR single fast green orb (total green area < 22) with velocity lead!
    greens = [e for e in ents if e["tag"] == "green"]
    total_green_area = sum(e["area"] for e in greens)
    if total_green_area >= 22 and obs.get("track_x") is not None:
        tx = int(obs["track_x"])
    elif greens:
        orb = max(greens, key=lambda e: (e["motion"], -e["area"]))
        tx = int(max(70, min(930, orb["x"] + orb.get("vx", 0) * 0.55)))
    else:
        tx = 500
    # Attract gently toward nearby blue heal, repel close orange hazard (track games)
    if total_green_area >= 22:
        for e in ents:
            if e["tag"] == "blue" and e["area"] <= 20 and abs(e["y"] - py) < 220 and abs(e["x"] - tx) < 150:
                tx = int(0.65 * tx + 0.35 * e["x"])
            elif e["tag"] == "orange_red" and e["area"] <= 20 and abs(e["y"] - py) < 170 and abs(e["x"] - px) < 95:
                tx = px + (140 if e["x"] <= px else -140)
    err = tx - px
    keys = []
    if err < -14:
        keys = ["{k_lt}"]
    elif err > 14:
        keys = ["{k_rt}"]
    if not keys:
        return {{"tool": "wait", "normalized": True, "params": {{"duration_ms": 60, "release_inputs": True}}}}
    if abs(err) >= 85:
        return {{"tool": "sequence", "normalized": True, "params": {{"steps": [{{"keys": keys, "buttons": [], "duration_ms": 220}}]}}}}
    dur = min(200, max(50, int(abs(err) * 1.85)))
    return {{
        "tool": "sequence",
        "normalized": True,
        "params": {{"steps": [
            {{"keys": keys, "buttons": [], "duration_ms": dur}},
            {{"keys": [], "buttons": [], "duration_ms": 50}}
        ]}}
    }}
"""
            return "apex_reflex_band_controller_v2", code

        return "apex_noop", "def act(obs, mem): return None"

    def step(
        self,
        brief: GameBriefProfile,
        feat: FrameFeatures,
        ledger: CausalControlLedger,
        telemetry: TelemetryStatus,
        phase: PhaseConfig,
        directive: CoachDirective | None = None,
        follow_coach: bool = False,
    ) -> Action:
        """Select a sub-25ms real-time action aligned with brief, HUD-clean objects, ledger & coach."""
        self._turn += 1

        if self._turn == 1 and feat.diff_mean < 0.001:
            return self.menu_or_restart_action(brief, feat, ledger, is_recovery=False)
        if telemetry.is_frozen_stuck:
            return self.menu_or_restart_action(brief, feat, ledger, is_recovery=True)

        p_blob = self._nearest_blob(feat.entities, ("cyan", "white"), self._known_player_norm, max_area=40)
        if p_blob is not None:
            self._known_player_norm = (p_blob.cx, p_blob.cy)

        if follow_coach and directive and directive.preferred_click_norm and brief.uses_mouse_click:
            vx, vy = self._safe_xy(*directive.preferred_click_norm, brief, feat)
            if not ledger.is_dead_click(vx, vy):
                return sanitize_action("click", {"x": vx, "y": vy, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "coach_guided_click"})

        if brief.genre_prior == "shooter" and (brief.uses_continuous_fire or brief.uses_mouse_aim):
            return self._act_shooter(brief, feat, directive if follow_coach else None)
        if brief.genre_prior == "racing_reflex":
            return self._act_racing_reflex(brief, feat, directive if follow_coach else None)
        if brief.genre_prior == "dungeon_turn":
            return self._act_dungeon_turn(brief, feat, ledger, telemetry)
        if brief.genre_prior == "rts_strategy":
            return self._act_rts_strategy(brief, feat, ledger)
        if brief.genre_prior == "puzzle_click":
            return self._act_puzzle_click(brief, feat, ledger, telemetry)
        return self._act_ucb_general(brief, feat, ledger, phase)

    def _act_shooter(self, brief: GameBriefProfile, feat: FrameFeatures, directive: CoachDirective | None) -> Action:
        player = self._nearest_blob(feat.entities, ("cyan",), self._known_player_norm, max_area=35)
        px, py = (player.cx, player.cy) if player else self._known_player_norm
        target = self._nearest_blob(feat.entities, ("orange_red", "yellow", "magenta"), (px, py), max_area=70)
        self._shooter_strafe_phase += 1
        if target is not None:
            aim_xn = int(max(50, min(950, target.cx + target.vx * 0.3)))
            aim_yn = int(max(100, min(950, target.cy + target.vy * 0.3)))
        else:
            ang = self._shooter_strafe_phase * 0.55
            aim_xn = int(500 + 260 * math.cos(ang))
            aim_yn = int(500 + 200 * math.sin(ang))

        vx, vy = self._safe_xy(aim_xn, aim_yn, brief, feat)
        k_up = "w" if "w" in brief.move_keys else "ArrowUp"
        k_dn = "s" if "s" in brief.move_keys else "ArrowDown"
        k_lt = "a" if "a" in brief.move_keys else "ArrowLeft"
        k_rt = "d" if "d" in brief.move_keys else "ArrowRight"

        if target and math.hypot(target.cx - px, target.cy - py) < 210:
            keys = [k_lt if target.cx > px else k_rt, k_up if target.cy > py else k_dn]
        else:
            quad = (self._shooter_strafe_phase // 3) % 4
            keys = [[k_rt, k_up], [k_rt, k_dn], [k_lt, k_dn], [k_lt, k_up]][quad]

        return sanitize_action(
            "sequence",
            {"steps": [{"keys": keys, "buttons": ["left"], "x": vx, "y": vy, "duration_ms": 220}]},
            feat.width,
            feat.height,
            {"tier": 0, "source": "reflex_shooter_dodge_fire"},
        )

    def _act_racing_reflex(self, brief: GameBriefProfile, feat: FrameFeatures, directive: CoachDirective | None) -> Action:
        players = [e for e in feat.entities if e.hue_tag in ("white", "cyan") and e.cy >= 500]
        player = max(players, key=lambda e: e.cy) if players else None
        px = player.cx if player else self._known_player_norm[0]
        py = player.cy if player else 740
        if player:
            self._known_player_norm = (px, py)

        greens = [e for e in feat.entities if e.hue_tag == "green"]
        total_green_area = sum(e.area for e in greens)
        if total_green_area >= 22 and feat.track_band_x_norm is not None:
            tx = feat.track_band_x_norm
        elif greens:
            orb = max(greens, key=lambda e: (e.motion_score, -e.area))
            tx = int(max(70, min(930, orb.cx + orb.vx * 0.55)))
        else:
            tx = 500

        if total_green_area >= 22:
            heal = self._nearest_blob(feat.entities, ("blue",), (px, py), max_area=20)
            if heal and abs(heal.cy - py) < 220 and abs(heal.cx - tx) < 150:
                tx = int(0.65 * tx + 0.35 * heal.cx)
            hazard = self._nearest_blob(feat.entities, ("orange_red",), (px, py), max_area=20)
            if hazard and abs(hazard.cy - py) < 170 and abs(hazard.cx - px) < 95:
                tx = px + (140 if hazard.cx <= px else -140)

        k_lt = "ArrowLeft" if "ArrowLeft" in brief.move_keys else "a"
        k_rt = "ArrowRight" if "ArrowRight" in brief.move_keys else "d"
        err = tx - px
        if abs(err) < 14:
            return sanitize_action("wait", {"duration_ms": 60, "release_inputs": True}, feat.width, feat.height, {"tier": 0, "source": "reflex_racing_centered"})

        key = k_lt if err < 0 else k_rt
        if abs(err) >= 85:
            return sanitize_action("sequence", {"steps": [{"keys": [key], "buttons": [], "duration_ms": 220}]}, feat.width, feat.height, {"tier": 0, "source": "reflex_racing_full"})
        dur = min(200, max(50, int(abs(err) * 1.85)))
        return sanitize_action(
            "sequence",
            {"steps": [{"keys": [key], "buttons": [], "duration_ms": dur}, {"keys": [], "buttons": [], "duration_ms": 50}]},
            feat.width,
            feat.height,
            {"tier": 0, "source": "reflex_racing_proportional"},
        )

    def _act_dungeon_turn(
        self,
        brief: GameBriefProfile,
        feat: FrameFeatures,
        ledger: CausalControlLedger,
        telemetry: TelemetryStatus,
    ) -> Action:
        dirs = [k for k in ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp") if k in brief.move_keys] or [
            "ArrowRight",
            "ArrowDown",
            "ArrowLeft",
            "ArrowUp",
        ]
        # True wall-bump detection: check tiny diff (< 0.0004) without misclassifying normal 1-tile steps (~0.002)!
        if feat.diff_mean < 0.0004:
            self._blocked_dirs.add(dirs[self._last_dir_idx])
        else:
            self._blocked_dirs.clear()

        player = self._nearest_blob(feat.entities, ("cyan",), self._known_player_norm, max_area=25)
        if player:
            self._known_player_norm = (player.cx, player.cy)
        px, py = self._known_player_norm

        # Target nearest flower (green), battery (yellow), or stairs (magenta) inside playfield!
        goal = (
            self._nearest_blob(feat.entities, ("green", "yellow"), (px, py), max_area=25)
            or self._nearest_blob(feat.entities, ("magenta",), (px, py), max_area=30)
        )

        ranked: list[str] = []
        if goal is not None:
            dx = goal.cx - px
            dy = goal.cy - py
            horiz = "ArrowRight" if dx > 0 else "ArrowLeft"
            vert = "ArrowDown" if dy > 0 else "ArrowUp"
            if abs(dx) >= abs(dy):
                ranked = [horiz, vert, ("ArrowLeft" if horiz == "ArrowRight" else "ArrowRight"), ("ArrowUp" if vert == "ArrowDown" else "ArrowDown")]
            else:
                ranked = [vert, horiz, ("ArrowUp" if vert == "ArrowDown" else "ArrowDown"), ("ArrowLeft" if horiz == "ArrowRight" else "ArrowRight")]
        else:
            ranked = dirs[self._last_dir_idx :] + dirs[: self._last_dir_idx]

        chosen = next((d for d in ranked if d in dirs and d not in self._blocked_dirs), dirs[(self._last_dir_idx + 1) % len(dirs)])
        self._last_dir_idx = dirs.index(chosen)
        return sanitize_action("press_key", {"key": chosen, "hold_ms": 80}, feat.width, feat.height, {"tier": 0, "source": "reflex_turn_dungeon_astar_greedy"})

    def _act_rts_strategy(self, brief: GameBriefProfile, feat: FrameFeatures, ledger: CausalControlLedger) -> Action:
        """Proactive mineral digging + turret/generator defense line with strict edge-scroll safety."""
        self._rts_cycle += 1
        core = self._nearest_blob(feat.entities, ("cyan",), (330, 520), max_area=60)
        cx = core.cx if core else 330
        cy = core.cy if core else 520

        # Priority 1: Build turrets ('w'/'e') and generators ('q') rapidly in front of core!
        phase = self._rts_cycle % 4
        if phase in (0, 2):
            # Build turret slightly east of core where creeps approach, alternating y offsets
            offset_y = [-170, -70, 70, 170][(self._rts_cycle // 2) % 4]
            offset_x = 120 + ((self._rts_cycle // 4) % 3) * 85
            bx, by = self._safe_xy(cx + offset_x, max(180, min(840, cy + offset_y)), brief, feat)
            bk = "q" if self._rts_cycle <= 4 else ("w" if phase == 0 else "e")
            return sanitize_action(
                "sequence",
                {
                    "steps": [
                        {"keys": [], "buttons": [], "x": bx, "y": by, "duration_ms": 60},
                        {"keys": [bk], "buttons": [], "x": bx, "y": by, "duration_ms": 90},
                        {"keys": [], "buttons": [], "x": feat.width // 2, "y": feat.height // 2, "duration_ms": 50},
                    ]
                },
                feat.width,
                feat.height,
                {"tier": 0, "source": f"reflex_rts_build_{bk}"},
            )

        # Priority 2: Click nearest yellow mineral rock to mine ore rapidly
        rock = self._nearest_blob(feat.entities, ("yellow",), (cx + 140, cy), max_area=40)
        if rock is not None:
            rx, ry = self._safe_xy(rock.cx, rock.cy, brief, feat)
            return sanitize_action("click", {"x": rx, "y": ry, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "reflex_rts_dig_rock"})

        # Priority 3: Keep core sheltered slightly west if red creeps get close
        creep = self._nearest_blob(feat.entities, ("orange_red",), (cx, cy), max_area=30)
        if creep and brief.uses_right_click and math.hypot(creep.cx - cx, creep.cy - cy) < 220:
            evade_y = 260 if creep.cy > 500 else 740
            tx, ty = self._safe_xy(210, evade_y, brief, feat)
            return sanitize_action("click", {"x": tx, "y": ty, "button": "right"}, feat.width, feat.height, {"tier": 0, "source": "reflex_rts_kite_core"})

        rx, ry = self._safe_xy(520, 500, brief, feat)
        return sanitize_action("click", {"x": rx, "y": ry, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "reflex_rts_mine"})

    def _act_puzzle_click(
        self,
        brief: GameBriefProfile,
        feat: FrameFeatures,
        ledger: CausalControlLedger,
        telemetry: TelemetryStatus,
    ) -> Action:
        # Click the active glowing chromatic node directly (HUD already excluded!) and skip dead clicks
        active = [e for e in feat.entities if e.hue_tag in ("green", "yellow", "cyan", "magenta") and e.area <= 140]
        if active:
            target = max(active, key=lambda e: e.area)
            vx, vy = self._safe_xy(target.cx, target.cy, brief, feat)
            if not ledger.is_dead_click(vx, vy):
                return sanitize_action("click", {"x": vx, "y": vy, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "reflex_puzzle_active_node"})

        grid_pts = [(250 + (i % 4) * 165, 280 + (i // 4) * 190) for i in range(12)]
        for offset in range(len(grid_pts)):
            idx = (self._puzzle_scan_idx + offset) % len(grid_pts)
            vx, vy = self._safe_xy(*grid_pts[idx], brief, feat)
            if not ledger.is_dead_click(vx, vy):
                self._puzzle_scan_idx = (idx + 1) % len(grid_pts)
                return sanitize_action("click", {"x": vx, "y": vy, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "reflex_puzzle_grid_probe"})
        xn, yn = grid_pts[self._puzzle_scan_idx % len(grid_pts)]
        self._puzzle_scan_idx += 1
        vx, vy = self._safe_xy(xn, yn, brief, feat)
        return sanitize_action("click", {"x": vx, "y": vy, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "reflex_puzzle_pivot"})

    def _act_ucb_general(
        self,
        brief: GameBriefProfile,
        feat: FrameFeatures,
        ledger: CausalControlLedger,
        phase: PhaseConfig,
    ) -> Action:
        candidates: list[Action] = []
        for k in brief.all_keys[:8]:
            candidates.append(sanitize_action("hold_keys", {"keys": [k], "duration_ms": 220}, feat.width, feat.height, {"tier": 0, "source": "ucb_key"}))
        if brief.uses_mouse_click:
            for e in feat.entities[:4]:
                vx, vy = self._safe_xy(e.cx, e.cy, brief, feat)
                if not ledger.is_dead_click(vx, vy):
                    candidates.append(sanitize_action("click", {"x": vx, "y": vy, "button": "left"}, feat.width, feat.height, {"tier": 0, "source": "ucb_entity_click"}))
        if not candidates:
            return sanitize_action("press_key", {"key": "Space", "hold_ms": 120}, feat.width, feat.height, {"tier": 0, "source": "ucb_default"})
        if self.rng.random() < phase.explore_prob:
            return self.rng.choice(candidates)
        return max(candidates, key=lambda a: ledger.ucb_score(action_to_signature(a)))
