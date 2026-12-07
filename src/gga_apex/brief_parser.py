"""Zero-LLM structured brief and control parser for unseen real-time games.

Parses ``obs.info['description']`` and ``obs.info['controls']`` in <0.5 ms
without ever reading ``game_id`` (which is absent on the 28 hidden games).
Restricts exploration to legal inputs and extracts explicit start/restart cues.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class GameBriefProfile:
    """Structured capabilities & priors extracted solely from text brief + controls."""

    description: str = ""
    controls: str = ""
    start_kind: str = "hybrid"          # click_play | press_space | press_enter | any_key | hybrid
    restart_kind: str = "hybrid"        # click_play | press_space | press_key | any_key | hybrid
    restart_key: str | None = None
    move_keys: list[str] = field(default_factory=list)
    action_keys: list[str] = field(default_factory=list)
    all_keys: list[str] = field(default_factory=list)
    uses_mouse_click: bool = False
    uses_right_click: bool = False
    uses_mouse_aim: bool = False
    uses_continuous_fire: bool = False
    uses_drag: bool = False
    edge_scroll_hazard: bool = False
    turn_based: bool = False
    single_battle_survival: bool = False
    genre_prior: str = "arcade_general"  # shooter | racing_reflex | dungeon_turn | rts_strategy | puzzle_click | arcade_general
    recommended_commit_s: float = 0.45

    def compact_summary(self) -> str:
        """Compact <60-token summary for Actor/Coach prompts."""
        parts = [
            f"genre~{self.genre_prior}",
            f"start={self.start_kind}",
            f"restart={self.restart_kind}" + (f"({self.restart_key})" if self.restart_key else ""),
            f"move={','.join(self.move_keys) or 'none'}",
            f"keys={','.join(self.action_keys) or 'none'}",
            f"mouse={'aim+fire' if self.uses_continuous_fire else ('L+R' if self.uses_right_click else ('click' if self.uses_mouse_click else 'no'))}",
        ]
        if self.turn_based:
            parts.append("TURN_BASED(1_step_per_tap)")
        if self.edge_scroll_hazard:
            parts.append("AVOID_EDGE_POINTER")
        if self.single_battle_survival:
            parts.append("BEST_SINGLE_RUN_SURVIVAL")
        return " | ".join(parts)


class BriefParser:
    """Deterministic regex/lexicon extractor for GGA game briefs."""

    @staticmethod
    def parse(description: str, controls: str) -> GameBriefProfile:
        desc = (description or "").strip()
        ctrl = (controls or "").strip()
        full = f"{desc} {ctrl}"
        low_ctrl = ctrl.lower()
        low_full = full.lower()

        prof = GameBriefProfile(description=desc, controls=ctrl)

        # 1. Start trigger detection
        if re.search(r"click\s+['\"]?(play|start|begin|go)['\"]?", low_ctrl):
            prof.start_kind = "click_play"
            prof.uses_mouse_click = True
        elif re.search(r"(press|hit)\s+(the\s+)?space(\s+bar)?\s+to\s+(start|begin|play)", low_ctrl):
            prof.start_kind = "press_space"
        elif re.search(r"(press|hit)\s+(the\s+)?enter\s+to\s+(start|begin|play)", low_ctrl):
            prof.start_kind = "press_enter"
        elif re.search(r"press\s+any\s+key\s+to\s+(start|begin|play)", low_ctrl):
            prof.start_kind = "any_key"
        elif "click" in low_ctrl and ("start" in low_ctrl or "play" in low_ctrl):
            prof.start_kind = "click_play"
            prof.uses_mouse_click = True
        elif "space" in low_ctrl:
            prof.start_kind = "press_space"

        # 2. Restart trigger detection
        m_restart = re.search(r"press\s+['\"]?([a-z0-9]|space|enter)['\"]?\s+to\s+(restart|play\s+again|retry)", low_ctrl)
        if m_restart:
            rk = m_restart.group(1)
            if rk == "space":
                prof.restart_kind = "press_space"
                prof.restart_key = "Space"
            elif rk == "enter":
                prof.restart_kind = "press_key"
                prof.restart_key = "Enter"
            else:
                prof.restart_kind = "press_key"
                prof.restart_key = rk.lower()
        elif re.search(r"space\s+to\s+start.*again\s+after\s+dying", low_ctrl):
            prof.restart_kind = "press_space"
            prof.restart_key = "Space"
        elif re.search(r"click\s+(ok|play|retry|restart)", low_ctrl):
            prof.restart_kind = "click_play"
            prof.uses_mouse_click = True
        else:
            prof.restart_kind = prof.start_kind

        # 3. Movement keys
        if re.search(r"\bwasd\b", low_ctrl):
            prof.move_keys.extend(["w", "a", "s", "d"])
        if re.search(r"arrow\s*keys?|arrows|up/down|left/right|left\s+and\s+right", low_ctrl):
            if "left" in low_ctrl and "right" in low_ctrl and "up" not in low_ctrl and "arrow" not in low_ctrl:
                prof.move_keys.extend(["ArrowLeft", "ArrowRight"])
            else:
                prof.move_keys.extend(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"])
        prof.move_keys = list(dict.fromkeys(prof.move_keys))

        # 4. Special action keys
        if "space" in low_ctrl:
            prof.action_keys.append("Space")
        if "enter" in low_ctrl:
            prof.action_keys.append("Enter")
        # Detect key groups like "Q, W, E or R" or "press Z/X"
        for m in re.finditer(r"(?:press|keys?|use|hold)\s+([A-Z](?:\s*[,/]\s*[A-Z])*(?:\s*(?:or|and)\s*[A-Z])?)", ctrl):
            for ch in re.findall(r"[A-Z]", m.group(1)):
                k = ch.lower()
                if k not in prof.move_keys:
                    prof.action_keys.append(k)
        # Detect digit hotkeys 1-4 / 1-9
        if re.search(r"\b1\s*[-–]\s*[3-9]\b", low_ctrl):
            prof.action_keys.extend(["1", "2", "3", "4"])
        if prof.restart_key and prof.restart_key not in prof.action_keys:
            prof.action_keys.append(prof.restart_key)
        prof.action_keys = list(dict.fromkeys(prof.action_keys))

        # 5. Mouse capabilities & hazards
        if any(w in low_ctrl for w in ("click", "mouse", "pointer", "cursor", "hover")):
            prof.uses_mouse_click = True
        if "right-click" in low_ctrl or "right click" in low_ctrl:
            prof.uses_right_click = True
        if any(w in low_ctrl for w in ("aim", "move the mouse", "follow mouse", "follow the cursor")):
            prof.uses_mouse_aim = True
        if any(w in low_ctrl for w in ("hold the left mouse", "fire continuously", "hold left", "shoot")):
            prof.uses_continuous_fire = True
            prof.uses_mouse_click = True
        if "drag" in low_ctrl:
            prof.uses_drag = True
        if any(w in low_ctrl for w in ("edge scrolls", "edge-scroll", "scrolls the camera")):
            prof.edge_scroll_hazard = True

        # 6. Game dynamics & tempo
        if any(w in low_full for w in ("turn-based", "one grid step", "while a step is still animating", "tile by tile")):
            prof.turn_based = True
        if any(w in low_full for w in ("best single battle", "survive", "survival", "counts from 0 again")):
            prof.single_battle_survival = True

        # 7. Genre & optimal commit horizon prior (strictly from brief text)
        if prof.turn_based or any(w in low_full for w in ("dungeon", "roguelike", "stairs", "battery")):
            prof.genre_prior = "dungeon_turn"
            prof.recommended_commit_s = 0.25
        elif any(w in low_full for w in ("turret", "factory", "generator", "dig out", "dig it", "mutant", "mineral", "tower defense", "construct")):
            prof.genre_prior = "rts_strategy"
            prof.recommended_commit_s = 0.50
        elif prof.uses_continuous_fire or any(w in low_full for w in ("rival ships", "shoot", "laser", "asteroids", "bullet", "destroy")):
            prof.genre_prior = "shooter"
            prof.recommended_commit_s = 0.60
        elif any(w in low_full for w in ("green line", "steer", "race", "racing", "dodge", "paddle", "deflect", "orb", "ball", "brick")):
            prof.genre_prior = "racing_reflex"
            prof.recommended_commit_s = 0.20
        elif any(w in low_full for w in ("puzzle", "match", "swap", "tile", "grid", "lock", "pattern", "color")) and not prof.move_keys:
            prof.genre_prior = "puzzle_click"
            prof.recommended_commit_s = 0.30
        else:
            prof.genre_prior = "arcade_general"
            prof.recommended_commit_s = 0.40

        all_k = list(dict.fromkeys(prof.move_keys + prof.action_keys))
        if not all_k and not prof.uses_mouse_click:
            all_k = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter"]
        prof.all_keys = all_k
        return prof
