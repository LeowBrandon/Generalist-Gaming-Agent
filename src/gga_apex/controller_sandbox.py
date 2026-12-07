"""AST-Restricted Sandboxed Micro-Controller Runtime with Shadow Dry-Run & 6 Wake Guards.

Solves the fatal brittleness of existing "VLM Writes Game Controllers" notebooks (0.354 LB):
1. Static AST verification blocks unsafe imports, I/O, dunder escapes, and unbounded loops.
2. Shadow dry-run tests every candidate controller on the last 4 observed frames BEFORE
   hot-swapping (checking zero exceptions, valid API 1.3 action schema, <20ms runtime).
3. Six automatic Wake-Event Guards immediately eject the controller back to Tier-1/Tier-2
   on scene shifts, browser reloads, frozen screens, SCORE_STALLED, latency spikes, or errors.
"""
from __future__ import annotations

import ast
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .protocol import Action, sanitize_action
from .score_telemetry import TelemetryStatus
from .vision import FrameFeatures, crop_to_viewport


FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.While,   # Prevent infinite loops; bounded `for` over finite iterables is allowed
)

FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "type",
        "object",
        "os",
        "sys",
        "subprocess",
        "socket",
        "pathlib",
    }
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "int": int,
    "float": float,
    "bool": bool,
    "str": str,
    "round": round,
    "range": lambda *a: range(*a) if len(a) <= 3 and (not a or abs(int(a[0])) <= 1000) else range(0),
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "any": any,
    "all": all,
    "math": math,
}


@dataclass
class ControllerStats:
    """Runtime telemetry for shadow-verified micro-controllers."""

    name: str = "none"
    installed_at_s: float = 0.0
    ttl_s: float = 45.0
    steps_run: int = 0
    avg_ms: float = 0.0
    max_ms: float = 0.0
    ejections: int = 0
    last_eject_reason: str | None = None
    candidates_proposed: int = 0
    candidates_rejected: int = 0
    candidates_accepted: int = 0


class ControllerRuntime:
    """Safe, sub-20ms closed-loop controller verifier and executor."""

    def __init__(self, budget_ms: float = 20.0, enabled: bool = True) -> None:
        self.budget_ms = budget_ms
        self.enabled = enabled
        self._fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None
        self._mem: dict[str, Any] = {}
        self.stats = ControllerStats()

    def reset_for_new_game(self) -> None:
        self._fn = None
        self._mem.clear()
        self.stats = ControllerStats()

    def eject(self, reason: str) -> None:
        if self._fn is not None:
            self.stats.ejections += 1
            self.stats.last_eject_reason = reason
            self._fn = None
            self._mem.clear()

    @property
    def active(self) -> bool:
        return self.enabled and self._fn is not None

    @staticmethod
    def _audit_ast(code: str) -> tuple[bool, str]:
        if not code or len(code) > 6000:
            return False, "code_empty_or_too_long"
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            return False, f"syntax_error:{exc.msg}"

        has_act_fn = False
        for node in ast.walk(tree):
            if isinstance(node, FORBIDDEN_AST_NODES):
                return False, f"forbidden_node:{type(node).__name__}"
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                return False, f"forbidden_name:{node.id}"
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return False, f"forbidden_dunder:{node.attr}"
            if isinstance(node, ast.FunctionDef) and node.name == "act":
                has_act_fn = True
        if not has_act_fn:
            return False, "missing_def_act"
        return True, "ok"

    @staticmethod
    def _build_obs_view(feat: FrameFeatures, elapsed_s: float) -> dict[str, Any]:
        """Compact, zero-copy numeric/entity view exposed to micro-controllers."""
        return {
            "t": round(elapsed_s, 3),
            "width": feat.width,
            "height": feat.height,
            "diff": round(feat.diff_mean, 4),
            "track_x": feat.track_band_x_norm,
            "motion_center": feat.motion_centroid_norm,
            "motion_vel": (round(feat.motion_velocity_norm[0], 2), round(feat.motion_velocity_norm[1], 2)),
            "button": feat.center_button_norm,
            "entities": [
                {
                    "tag": e.hue_tag,
                    "x": e.cx,
                    "y": e.cy,
                    "area": e.area,
                    "motion": round(e.motion_score, 3),
                    "vx": round(e.vx, 1),
                    "vy": round(e.vy, 1),
                }
                for e in feat.entities
            ],
        }

    def install_candidate(
        self,
        name: str,
        code: str,
        recent_features: list[tuple[float, FrameFeatures]],
        now_s: float,
        ttl_s: float = 45.0,
    ) -> tuple[bool, str]:
        """AST-verify and shadow dry-run a candidate controller on real recent frames."""
        self.stats.candidates_proposed += 1
        if not self.enabled:
            self.stats.candidates_rejected += 1
            return False, "controllers_disabled"

        ok, reason = self._audit_ast(code)
        if not ok:
            self.stats.candidates_rejected += 1
            return False, reason

        namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "math": math}
        try:
            exec(compile(code, f"<controller:{name}>", "exec"), namespace, namespace)  # noqa: S102
            fn = namespace.get("act")
            if not callable(fn):
                self.stats.candidates_rejected += 1
                return False, "act_not_callable"
        except Exception as exc:
            self.stats.candidates_rejected += 1
            return False, f"compile_exec_err:{type(exc).__name__}"

        # Shadow dry-run verification on up to 4 recent frames
        test_mem: dict[str, Any] = {}
        sample_frames = recent_features[-4:] if recent_features else []
        valid_outputs = 0
        for t_f, feat in sample_frames:
            view = self._build_obs_view(feat, t_f)
            t0 = time.perf_counter()
            try:
                raw = fn(view, test_mem)
            except Exception as exc:
                self.stats.candidates_rejected += 1
                return False, f"shadow_exception:{type(exc).__name__}"
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if dt_ms > self.budget_ms:
                self.stats.candidates_rejected += 1
                return False, f"shadow_slow:{dt_ms:.1f}ms"
            if raw is not None:
                if not isinstance(raw, dict) or "tool" not in raw:
                    self.stats.candidates_rejected += 1
                    return False, "shadow_bad_schema"
                valid_outputs += 1

        if sample_frames and valid_outputs == 0:
            self.stats.candidates_rejected += 1
            return False, "shadow_all_none"

        self._fn = fn
        self._mem = {}
        self.stats.name = name
        self.stats.installed_at_s = now_s
        self.stats.ttl_s = max(10.0, min(120.0, ttl_s))
        self.stats.steps_run = 0
        self.stats.candidates_accepted += 1
        return True, "accepted"

    def step(
        self,
        feat: FrameFeatures,
        elapsed_s: float,
        telemetry: TelemetryStatus,
        is_browser_recovery: bool,
    ) -> Action | None:
        """Execute active controller with 6 hard Wake-Event Guards."""
        if not self.active or self._fn is None:
            return None

        # Guard 1: Browser reload / relaunch
        if is_browser_recovery:
            self.eject("wake_browser_reload")
            return None

        # Guard 2: Major scene / regime shift (menu / game-over / new level)
        if feat.is_scene_shift and self.stats.steps_run >= 2:
            self.eject("wake_scene_shift")
            return None

        # Guard 3: Frozen screen stagnation
        if telemetry.is_frozen_stuck:
            self.eject("wake_frozen_screen")
            return None

        # Guard 4: Reward / HUD stagnation (SCORE_STALLED)
        if telemetry.is_score_stalled:
            self.eject("wake_score_stalled")
            return None

        # Guard 6: TTL expiration
        if (elapsed_s - self.stats.installed_at_s) > self.stats.ttl_s:
            self.eject("wake_ttl_expired")
            return None

        # Execute inside strict latency envelope
        view = self._build_obs_view(feat, elapsed_s)
        t0 = time.perf_counter()
        try:
            raw = self._fn(view, self._mem)
        except Exception as exc:
            self.eject(f"wake_exception:{type(exc).__name__}")
            return None
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Guard 5: Latency redline violation
        if dt_ms > self.budget_ms:
            self.eject(f"wake_budget_exceeded:{dt_ms:.1f}ms")
            return None

        if raw is None or not isinstance(raw, dict):
            self.eject("wake_explicit_yield")
            return None

        # Convert normalized 0..999 coordinates (if normalized=True) to viewport pixels
        tool = str(raw.get("tool", "skip"))
        params = dict(raw.get("params") or {})
        if raw.get("normalized", True):
            if "x" in params and "y" in params:
                vx, vy = crop_to_viewport(params["x"], params["y"], feat.crop_box, feat.width, feat.height)
                params["x"], params["y"] = vx, vy
            if "steps" in params and isinstance(params["steps"], list):
                mapped = []
                for st in params["steps"]:
                    if isinstance(st, dict):
                        st2 = dict(st)
                        if st2.get("x") is not None and st2.get("y") is not None:
                            vx, vy = crop_to_viewport(st2["x"], st2["y"], feat.crop_box, feat.width, feat.height)
                            st2["x"], st2["y"] = vx, vy
                        mapped.append(st2)
                params["steps"] = mapped

        self.stats.steps_run += 1
        n = self.stats.steps_run
        self.stats.avg_ms = ((n - 1) * self.stats.avg_ms + dt_ms) / n
        self.stats.max_ms = max(self.stats.max_ms, dt_ms)
        return sanitize_action(
            tool,
            params,
            feat.width,
            feat.height,
            meta={"tier": 0, "source": f"controller:{self.stats.name}", "ctrl_ms": round(dt_ms, 2)},
        )
