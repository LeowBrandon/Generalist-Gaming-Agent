"""Offline VLM Backend Client for SGLang (Pennyroyal / Qwen3.8-Flash-Next) & Pluggable Runners.

Uses Python standard library ``urllib.request`` (zero extra dependencies) to communicate
with a local offline SGLang / vLLM OpenAI-compatible server on ``127.0.0.1:8001`` when
running on Kaggle RTX Pro 6000 (96 GB), while degrading cleanly and instantaneously in
CPU-only environments without any network calls or startup hangs.
"""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

from .brief_parser import GameBriefProfile
from .coach_gate import CoachDirective, GateDecision, PhaseConfig
from .ledger import CausalControlLedger
from .protocol import Action, sanitize_action
from .vision import FrameFeatures, crop_to_viewport


ACTOR_SYSTEM_PROMPT = """You are APEX-GGA Fast Actor playing a live real-time browser game.
The game NEVER pauses while you decide. The image shows the cropped NOW frame with:
- Cyan ghosts = object position ~150 ms ago; Amber ghosts = position ~50 ms ago (shows velocity & direction!)
- Magenta coordinate grid on 0-999 scale (x: 0 left..999 right, y: 0 top..999 bottom).
Reply with ONLY ONE compact JSON object:
{"tool":"click","params":{"x":500,"y":500,"button":"left"}}
{"tool":"press_key","params":{"key":"Space","hold_ms":100}}
{"tool":"hold_keys","params":{"keys":["ArrowRight"],"duration_ms":250}}
{"tool":"sequence","params":{"steps":[{"keys":["w","d"],"buttons":["left"],"x":620,"y":410,"duration_ms":350}]}}
{"tool":"skip","params":{}}
Rules: obey VERIFIED_CONTROLS, avoid AVOID_NOOP_OR_REFUSED, use simultaneous movement+aim+fire in shooters, and avoid window edges if AVOID_EDGE_POINTER is set."""

COACH_SYSTEM_PROMPT = """You are APEX-GGA Asynchronous Thinking Coach analyzing a 4-frame gameplay strip (t-10s, t-4s, t-1s, NOW) and a code-verified Causal Control Ledger.
Think deeply about game mechanics, failure modes, and how to maximize score within the 10-minute episode.
Output a JSON object (optionally followed by a fenced ```python``` block defining `def act(obs, mem):` ONLY if a fast closed-loop 5Hz visual controller will clearly outperform slow VLM turns):
{
  "tactic_summary": "concise actionable strategy (<180 chars)",
  "priority_keys": ["ArrowLeft", "ArrowRight"],
  "target_hue": "green|blue|orange_red|yellow|cyan|magenta|bright|null",
  "avoid_hue": "orange_red|null",
  "preferred_click_norm": [500, 520],
  "suggested_mode": "aggressive|defensive|explore|menu_recover|balanced"
}
If supplying `def act(obs, mem):`, use ONLY basic Python + `math` (no imports, no while loops) reading `obs["entities"]` (`tag, x, y, area, motion`), returning `{"tool": ..., "normalized": True, "params": ...}` or `None` to yield."""


class LocalVLMClient:
    """Zero-dependency OpenAI-compatible local inference client (SGLang / vLLM)."""

    def __init__(self, base_url: str, model_name: str, actor_timeout_s: float = 12.0, coach_timeout_s: float = 28.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.actor_timeout_s = actor_timeout_s
        self.coach_timeout_s = coach_timeout_s
        self._available: bool | None = None
        self._last_probe_s: float = 0.0
        self.actor_calls: int = 0
        self.coach_calls: int = 0
        self.actor_tokens_saved_est: int = 0

    def is_available(self, force_recheck: bool = False) -> bool:
        """Fast localhost health probe (<150 ms) — never touches external hosts."""
        now = time.monotonic()
        if not force_recheck and self._available is not None and (now - self._last_probe_s) < 30.0:
            return self._available
        self._last_probe_s = now
        health_url = self.base_url.replace("/v1", "") + "/health"
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=0.25) as resp:
                self._available = resp.status == 200
        except Exception:
            self._available = False
        return bool(self._available)

    def _post_chat(self, payload: dict[str, Any], timeout_s: float) -> str:
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = body.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")

    @staticmethod
    def _extract_json_obj(text: str) -> dict[str, Any] | None:
        if not text:
            return None
        dec = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(text, idx)
                    if isinstance(obj, dict):
                        return obj
                except ValueError:
                    continue
        return None

    @staticmethod
    def _extract_python_code(text: str) -> str | None:
        m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if m and "def act(" in m.group(1):
            return m.group(1).strip()
        return None

    def query_actor(
        self,
        actor_jpeg: bytes,
        brief: GameBriefProfile,
        feat: FrameFeatures,
        ledger: CausalControlLedger,
        phase: PhaseConfig,
        directive: CoachDirective | None,
        gate: GateDecision,
        elapsed_s: float,
    ) -> tuple[Action | None, float]:
        """Fast non-thinking Actor call on 1 motion-trail image (50% fewer visual tokens)."""
        if not self.is_available():
            return None, 0.0

        b64 = base64.b64encode(actor_jpeg).decode("ascii")
        coach_line = (
            f"COACH (TRUST={gate.trust_score:.2f}): {directive.tactic_summary}"
            if (gate.follow_coach and directive)
            else f"COACH: IGNORED ({gate.reason}) — rely on live screen & motion trails!"
        )
        user_text = (
            f"t={elapsed_s:.1f}s/600s | PHASE={phase.name} | {brief.compact_summary()}\n"
            f"GOAL: {brief.description[:220]}\n"
            f"CONTROLS: {brief.controls[:220]}\n"
            f"{ledger.render_prompt_table(5)}\n"
            f"{coach_line}\n"
            f"Output one JSON action:"
        )
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            "max_tokens": 96,
            "temperature": 0.15,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        try:
            content = self._post_chat(payload, timeout_s=self.actor_timeout_s)
        except Exception:
            self._available = False
            return None, time.perf_counter() - t0
        dt = time.perf_counter() - t0
        self.actor_calls += 1
        # 1 single motion-trail frame instead of 2 raw frames saves ~768 visual tokens/turn
        self.actor_tokens_saved_est += 768

        obj = self._extract_json_obj(content)
        if not obj or "tool" not in obj:
            return None, dt

        tool = str(obj["tool"])
        params = dict(obj.get("params") or {})
        # Map 0-999 cropped grid coordinates back to exact viewport pixels
        targets = [params]
        if isinstance(params.get("steps"), list):
            targets.extend(st for st in params["steps"] if isinstance(st, dict))
        for tgt in targets:
            if tgt.get("x") is not None and tgt.get("y") is not None:
                vx, vy = crop_to_viewport(tgt["x"], tgt["y"], feat.crop_box, feat.width, feat.height)
                tgt["x"], tgt["y"] = vx, vy
            if tgt.get("x2") is not None and tgt.get("y2") is not None:
                vx2, vy2 = crop_to_viewport(tgt["x2"], tgt["y2"], feat.crop_box, feat.width, feat.height)
                tgt["x2"], tgt["y2"] = vx2, vy2

        return sanitize_action(
            tool,
            params,
            feat.width,
            feat.height,
            meta={"tier": 1, "source": "vlm_actor", "vlm_ms": round(dt * 1000.0, 1)},
        ), dt

    def query_coach(
        self,
        strip_jpeg: bytes,
        brief: GameBriefProfile,
        ledger_text: str,
        elapsed_s: float,
        phase: PhaseConfig,
        stalled: bool,
        frozen: bool,
    ) -> CoachDirective | None:
        """Async Thinking Coach call producing grounded tactics + optional micro-controller."""
        if not self.is_available() or not strip_jpeg:
            return None

        b64 = base64.b64encode(strip_jpeg).decode("ascii")
        flags = []
        if stalled:
            flags.append("ALERT: SCORE_STALLED — current tactic is NOT increasing score! Switch strategy!")
        if frozen:
            flags.append("ALERT: SCREEN_FROZEN — stuck on menu/game-over or dead zone!")
        if phase.allow_controller_synthesis:
            flags.append("If this is a fast reflex/continuous game, write a clean `def act(obs, mem):` controller.")

        user_text = (
            f"t={elapsed_s:.1f}s/600s | PHASE={phase.name} | {brief.compact_summary()}\n"
            f"DESCRIPTION: {brief.description}\n"
            f"CONTROLS: {brief.controls}\n"
            f"{ledger_text}\n"
            + "\n".join(flags)
        )
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": COACH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            "max_tokens": 1400,
            "temperature": 0.4,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        try:
            content = self._post_chat(payload, timeout_s=self.coach_timeout_s)
        except Exception:
            return None
        self.coach_calls += 1

        obj = self._extract_json_obj(content)
        code = self._extract_python_code(content)
        if not obj and not code:
            return None

        click_norm = None
        raw_click = obj.get("preferred_click_norm") if obj else None
        if isinstance(raw_click, list) and len(raw_click) == 2:
            try:
                click_norm = (int(raw_click[0]), int(raw_click[1]))
            except (TypeError, ValueError):
                click_norm = None

        return CoachDirective(
            created_at_s=elapsed_s,
            tactic_summary=str((obj or {}).get("tactic_summary", "Follow verified controls and pursue dynamic targets"))[:220],
            priority_keys=[str(k) for k in ((obj or {}).get("priority_keys") or [])[:6]],
            target_hue=(obj or {}).get("target_hue"),
            avoid_hue=(obj or {}).get("avoid_hue"),
            preferred_click_norm=click_norm,
            suggested_mode=str((obj or {}).get("suggested_mode", "balanced")),
            controller_code=code,
            controller_name=f"vlm_ctrl_{int(elapsed_s)}s",
        )
