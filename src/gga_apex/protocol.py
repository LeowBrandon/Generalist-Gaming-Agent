"""GGA API 1.3 protocol bridge, action validation, and key normalization.

Automatically reuses the official ``gga.protocol`` module when running inside
the Kaggle Generalist Gaming Agent evaluation container or local official
harness, and falls back to an exact API-1.3-compatible standalone specification
when running offline tests without the competition dataset mounted.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

API_VERSION = "1.3"
MAX_HOLD_MS = 10_000
MAX_STEPS = 200
MAX_KEYS = 8
HISTORY_FRAMES = 8
DEFAULT_FPS = 20
DEFAULT_GRID_FRAMES = 4
DEFAULT_WATCHDOG_FRAMES = 200
BUTTONS = ("left", "middle", "right")
RELOAD_CODES = frozenset({"reload", "relaunch"})

NAMED_KEYS = frozenset(
    """
    Alt AltGraph AltLeft AltRight ArrowDown ArrowLeft ArrowRight ArrowUp
    AudioVolumeDown AudioVolumeMute AudioVolumeUp Backquote Backslash
    Backspace BracketLeft BracketRight CapsLock Comma ContextMenu Control
    ControlLeft ControlRight Delete Digit0 Digit1 Digit2 Digit3 Digit4
    Digit5 Digit6 Digit7 Digit8 Digit9 End Enter Equal Escape F1 F10 F11 F12
    F2 F3 F4 F5 F6 F7 F8 F9 Home Insert KeyA KeyB KeyC KeyD KeyE KeyF KeyG
    KeyH KeyI KeyJ KeyK KeyL KeyM KeyN KeyO KeyP KeyQ KeyR KeyS KeyT KeyU
    KeyV KeyW KeyX KeyY KeyZ Meta MetaLeft MetaRight Minus PageDown PageUp
    Pause Period PrintScreen Quote ScrollLock Semicolon Shift ShiftLeft
    ShiftRight Slash Space Tab
    """.split()
)

KEY_ALIASES: dict[str, str] = {
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "arrowup": "ArrowUp",
    "arrowdown": "ArrowDown",
    "arrowleft": "ArrowLeft",
    "arrowright": "ArrowRight",
    "space": "Space",
    "spacebar": "Space",
    " ": "Space",
    "enter": "Enter",
    "return": "Enter",
    "\n": "Enter",
    "\r": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "\t": "Tab",
    "shift": "Shift",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "backspace": "Backspace",
    "delete": "Delete",
}

VALID_TOOLS = frozenset(
    {
        "click",
        "move",
        "drag",
        "scroll",
        "press_key",
        "hold_keys",
        "key_down",
        "key_up",
        "wait",
        "sequence",
        "skip",
    }
)

try:
    from gga.protocol import (  # type: ignore[import-not-found]
        Action as OfficialAction,
        Observation as OfficialObservation,
        ToolSpec as OfficialToolSpec,
    )

    Action = OfficialAction
    Observation = OfficialObservation
    ToolSpec = OfficialToolSpec
    USING_OFFICIAL_PROTOCOL = True
except Exception:
    USING_OFFICIAL_PROTOCOL = False

    @dataclass(slots=True)
    class Observation:
        """Exact GGA API 1.3 Observation dataclass."""

        image: bytes
        elapsed_s: float
        info: dict[str, Any] = field(default_factory=dict)
        frames: list[tuple[float, bytes]] = field(default_factory=list)
        held: dict[str, Any] = field(default_factory=dict)
        program_left_s: float = 0.0
        last_action: dict[str, Any] = field(default_factory=dict)
        frame: int | None = None
        program: list[dict[str, Any]] = field(default_factory=list)
        history: list[tuple[float, bytes]] = field(default_factory=list)

    @dataclass(slots=True)
    class Action:
        """Exact GGA API 1.3 Action dataclass."""

        tool: str
        params: dict[str, Any] = field(default_factory=dict)
        meta: dict[str, Any] = field(default_factory=dict)

    @dataclass(slots=True)
    class ToolSpec:
        """Exact GGA API 1.3 ToolSpec dataclass."""

        name: str
        description: str
        parameters: dict[str, Any]


def default_tools(width: int = 1600, height: int = 1000) -> list[ToolSpec]:
    """Return GGA API 1.3 universal ToolSpec definitions for local evaluation."""
    xy = {
        "x": {"type": "integer", "minimum": 0, "maximum": max(0, width - 1)},
        "y": {"type": "integer", "minimum": 0, "maximum": max(0, height - 1)},
    }
    return [
        ToolSpec("click", "Click mouse button at (x, y).", {"type": "object", "properties": {**xy, "button": {"type": "string", "enum": list(BUTTONS)}}, "required": ["x", "y"]}),
        ToolSpec("move", "Move pointer to (x, y).", {"type": "object", "properties": xy, "required": ["x", "y"]}),
        ToolSpec("drag", "Drag mouse from (x, y) to (x2, y2).", {"type": "object", "properties": {**xy, "x2": xy["x"], "y2": xy["y"], "duration_ms": {"type": "integer", "minimum": 0, "maximum": MAX_HOLD_MS}}, "required": ["x", "y", "x2", "y2"]}),
        ToolSpec("scroll", "Scroll mouse wheel at (x, y).", {"type": "object", "properties": {**xy, "dx": {"type": "integer"}, "dy": {"type": "integer"}}, "required": ["x", "y", "dy"]}),
        ToolSpec("press_key", "Press a key for hold_ms.", {"type": "object", "properties": {"key": {"type": "string"}, "hold_ms": {"type": "integer", "minimum": 0, "maximum": MAX_HOLD_MS}}, "required": ["key"]}),
        ToolSpec("hold_keys", "Hold multiple keys simultaneously.", {"type": "object", "properties": {"keys": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_KEYS}, "duration_ms": {"type": "integer", "minimum": 0, "maximum": MAX_HOLD_MS}}, "required": ["keys", "duration_ms"]}),
        ToolSpec("key_down", "Hold key until released.", {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}),
        ToolSpec("key_up", "Release key.", {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}),
        ToolSpec("wait", "Replace running program and wait.", {"type": "object", "properties": {"duration_ms": {"type": "integer", "minimum": 0, "maximum": MAX_HOLD_MS}, "release_inputs": {"type": "boolean"}}, "required": ["duration_ms"]}),
        ToolSpec("sequence", "Execute timed multi-step input program.", {"type": "object", "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": MAX_STEPS}}, "required": ["steps"]}),
        ToolSpec("skip", "Keep current running program unchanged.", {"type": "object", "properties": {}, "required": []}),
    ]


def normalize_key(key: Any) -> str | None:
    """Normalize a key name to a valid GGA API 1.3 KeyboardEvent key."""
    if not isinstance(key, str):
        return None
    raw = key.strip() if key != " " else " "
    if not raw:
        return None
    if raw in NAMED_KEYS:
        return raw
    low = raw.lower()
    if low in KEY_ALIASES:
        return KEY_ALIASES[low]
    if len(raw) == 1 and 32 <= ord(raw) <= 126:
        if "A" <= raw <= "Z":
            return raw.lower()
        return raw
    # Accept KeyX / DigitN case-insensitively
    for candidate in NAMED_KEYS:
        if candidate.lower() == low:
            return candidate
    return None


def _clamp_int(val: Any, lo: int, hi: int) -> int:
    try:
        v = float(val)
        if not math.isfinite(v):
            return lo
        return max(lo, min(hi, int(round(v))))
    except (TypeError, ValueError):
        return lo


def sanitize_json_value(obj: Any) -> Any:
    """Guarantee strict JSON compatibility with string-only dict keys (Hearth relay rule)."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items() if v is not None}
    return str(obj)


def sanitize_action(
    tool: str,
    params: dict[str, Any] | None,
    width: int,
    height: int,
    meta: dict[str, Any] | None = None,
) -> Action:
    """Validate and sanitize any candidate action against GGA API 1.3 constraints.

    Guarantees:
    - Never raises on malformed model or controller output (degrades to ``skip``)
    - Enforces viewport coordinate bounds ``[0, width-1] x [0, height-1]``
    - Enforces ``x, y`` paired presence in ``sequence`` steps
    - Enforces ``MAX_KEYS = 8``, ``MAX_STEPS = 200``, ``0 <= duration_ms <= 10_000``
    - Enforces strict JSON-serializable string-key dicts for ``params`` and ``meta``
    """
    w = max(1, int(width or 1600))
    h = max(1, int(height or 1000))
    clean_meta = sanitize_json_value(meta or {})
    if not isinstance(clean_meta, dict):
        clean_meta = {}
    if not isinstance(tool, str) or tool not in VALID_TOOLS:
        return Action("skip", {}, {**clean_meta, "sanitized_from": str(tool)})

    raw = params if isinstance(params, dict) else {}

    if tool == "skip":
        return Action("skip", {}, clean_meta)

    if tool == "click":
        x = _clamp_int(raw.get("x", w // 2), 0, w - 1)
        y = _clamp_int(raw.get("y", h // 2), 0, h - 1)
        out: dict[str, Any] = {"x": x, "y": y}
        btn = raw.get("button")
        if isinstance(btn, str) and btn in BUTTONS:
            out["button"] = btn
        return Action("click", out, clean_meta)

    if tool == "move":
        return Action(
            "move",
            {"x": _clamp_int(raw.get("x", w // 2), 0, w - 1), "y": _clamp_int(raw.get("y", h // 2), 0, h - 1)},
            clean_meta,
        )

    if tool == "drag":
        out = {
            "x": _clamp_int(raw.get("x", w // 2), 0, w - 1),
            "y": _clamp_int(raw.get("y", h // 2), 0, h - 1),
            "x2": _clamp_int(raw.get("x2", w // 2), 0, w - 1),
            "y2": _clamp_int(raw.get("y2", h // 2), 0, h - 1),
        }
        if "duration_ms" in raw:
            out["duration_ms"] = _clamp_int(raw["duration_ms"], 50, MAX_HOLD_MS)
        return Action("drag", out, clean_meta)

    if tool == "scroll":
        dx = _clamp_int(raw.get("dx", 0), -2000, 2000)
        dy = _clamp_int(raw.get("dy", 100), -2000, 2000)
        if dx == 0 and dy == 0:
            dy = 100
        return Action(
            "scroll",
            {"x": _clamp_int(raw.get("x", w // 2), 0, w - 1), "y": _clamp_int(raw.get("y", h // 2), 0, h - 1), "dx": dx, "dy": dy},
            clean_meta,
        )

    if tool == "press_key":
        k = normalize_key(raw.get("key"))
        if not k:
            return Action("skip", {}, {**clean_meta, "invalid_key": str(raw.get("key"))})
        hold = _clamp_int(raw.get("hold_ms", 100), 50, MAX_HOLD_MS)
        return Action("press_key", {"key": k, "hold_ms": hold}, clean_meta)

    if tool == "hold_keys":
        raw_keys = raw.get("keys") or []
        norm_keys: list[str] = []
        for rk in raw_keys:
            nk = normalize_key(rk)
            if nk and nk not in norm_keys:
                norm_keys.append(nk)
            if len(norm_keys) >= MAX_KEYS:
                break
        if not norm_keys:
            return Action("skip", {}, clean_meta)
        dur = _clamp_int(raw.get("duration_ms", 200), 50, MAX_HOLD_MS)
        return Action("hold_keys", {"keys": norm_keys, "duration_ms": dur}, clean_meta)

    if tool in ("key_down", "key_up"):
        k = normalize_key(raw.get("key"))
        if not k:
            return Action("skip", {}, clean_meta)
        return Action(tool, {"key": k}, clean_meta)

    if tool == "wait":
        dur = _clamp_int(raw.get("duration_ms", 200), 50, MAX_HOLD_MS)
        out = {"duration_ms": dur}
        if "release_inputs" in raw:
            out["release_inputs"] = bool(raw["release_inputs"])
        return Action("wait", out, clean_meta)

    if tool == "sequence":
        raw_steps = raw.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return Action("skip", {}, clean_meta)
        clean_steps: list[dict[str, Any]] = []
        for st in raw_steps[:MAX_STEPS]:
            if not isinstance(st, dict):
                continue
            step_out: dict[str, Any] = {}
            s_keys: list[str] = []
            for rk in st.get("keys") or []:
                nk = normalize_key(rk)
                if nk and nk not in s_keys:
                    s_keys.append(nk)
                if len(s_keys) >= MAX_KEYS:
                    break
            step_out["keys"] = s_keys
            s_btns = [b for b in (st.get("buttons") or []) if isinstance(b, str) and b in BUTTONS]
            step_out["buttons"] = list(dict.fromkeys(s_btns))
            # API 1.3 dependentRequired: x and y MUST appear together or neither
            if st.get("x") is not None and st.get("y") is not None:
                step_out["x"] = _clamp_int(st["x"], 0, w - 1)
                step_out["y"] = _clamp_int(st["y"], 0, h - 1)
            if st.get("duration_frames") is not None:
                step_out["duration_frames"] = _clamp_int(st["duration_frames"], 0, MAX_STEPS)
            else:
                step_out["duration_ms"] = _clamp_int(st.get("duration_ms", 200), 0, MAX_HOLD_MS)
            clean_steps.append(step_out)
        if not clean_steps:
            return Action("skip", {}, clean_meta)
        return Action("sequence", {"steps": clean_steps}, clean_meta)

    return Action("skip", {}, clean_meta)


def action_to_signature(action: Action) -> str:
    """Compact deterministic signature of an Action for CausalControlLedger tracking."""
    t = action.tool
    p = action.params or {}
    if t == "skip":
        return "skip"
    if t in ("press_key", "key_down", "key_up"):
        return f"{t}:{p.get('key', '')}"
    if t == "hold_keys":
        return f"hold:{'+'.join(sorted(p.get('keys', [])))}"
    if t in ("click", "move"):
        # Quantize spatial bucket on 50px grid so nearby clicks share causal evidence
        bx = int(p.get("x", 0)) // 50 * 50
        by = int(p.get("y", 0)) // 50 * 50
        btn = p.get("button", "left")
        return f"{t}:{btn}@({bx},{by})"
    if t == "sequence":
        steps = p.get("steps") or []
        if not steps:
            return "seq:empty"
        s0 = steps[0]
        ks = "+".join(sorted(s0.get("keys", []))) or "nokey"
        bs = "+".join(sorted(s0.get("buttons", []))) or "nobtn"
        if "x" in s0 and "y" in s0:
            bx = int(s0["x"]) // 80 * 80
            by = int(s0["y"]) // 80 * 80
            return f"seq:{ks}|{bs}@({bx},{by})x{len(steps)}"
        return f"seq:{ks}|{bs}x{len(steps)}"
    return f"{t}:{json.dumps(p, sort_keys=True)[:48]}"
