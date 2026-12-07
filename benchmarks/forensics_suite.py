"""12-Case GGA API 1.3 Protocol State, Lifecycle & Safety Forensics Suite.

Reproduces and extends the competition forensics test cases (clock drop, equal-timestamp
new game, mid-episode browser reload/relaunch, refused-action cache survival, notice skip,
coordinate clamping, sequence x/y pairing, key/step caps, and AST sandbox security).
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

from PIL import Image

from gga_apex.controller_sandbox import ControllerRuntime
from gga_apex.ledger import CausalControlLedger
from gga_apex.lifecycle import ProtocolStateGuard
from gga_apex.protocol import MAX_KEYS, MAX_STEPS, Observation, sanitize_action


def _blank_jpeg(rgb: tuple[int, int, int] = (20, 30, 50)) -> bytes:
    im = Image.new("RGB", (320, 200), rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


@dataclass
class ForensicsCaseResult:
    case_id: str
    description: str
    passed: bool
    detail: str


def run_forensics_suite(enable_reload_forensics: bool = True) -> dict[str, Any]:
    """Run all 12 API 1.3 forensics & safety checks and return structured scorecard."""
    img = _blank_jpeg()
    info = {"description": "Test game", "controls": "Click Play", "width": 800, "height": 500}
    results: list[ForensicsCaseResult] = []

    def _obs(elapsed: float, last_action: dict[str, Any], frame: int = 10, info_override: dict[str, Any] | None = None) -> Observation:
        return Observation(image=img, elapsed_s=elapsed, info=info_override or info, last_action=last_action, frame=frame)

    # Case 1: Normal consecutive turn preserves state
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(1.0, {}, frame=20))
    ev = g.inspect(_obs(1.2, {"tool": "click", "ok": True}, frame=24))
    results.append(ForensicsCaseResult("C01_normal_turn", "Normal turn preserves cached screen state", (not ev.is_new_game and not ev.is_browser_recovery), f"new={ev.is_new_game}, rec={ev.is_browser_recovery}"))

    # Case 2: Clock drop triggers new game
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(18.4, {"tool": "click", "ok": True}, frame=368))
    ev = g.inspect(_obs(0.0, {}, frame=0))
    results.append(ForensicsCaseResult("C02_clock_drop", "Clock decrease triggers new-game reset", ev.is_new_game, f"reasons={ev.reasons}"))

    # Case 3: Equal timestamp + empty last_action triggers new game (1-obs previous game)
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(0.0, {}, frame=0))
    ev = g.inspect(_obs(0.0, {}, frame=0))
    results.append(ForensicsCaseResult("C03_equal_ts_empty", "Equal timestamp with empty last_action triggers new game", ev.is_new_game, f"reasons={ev.reasons}"))

    # Case 4: Equal timestamp + non-empty last_action does NOT falsely reset
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(2.0, {"tool": "click", "ok": True}, frame=40))
    ev = g.inspect(_obs(2.0, {"tool": "skip", "ok": True}, frame=40))
    results.append(ForensicsCaseResult("C04_equal_ts_nonempty", "Equal timestamp with non-empty feedback preserves state", (not ev.is_new_game and not ev.is_browser_recovery), f"reasons={ev.reasons}"))

    # Case 5: Mid-episode browser reload (clock keeps advancing!)
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(18.4, {"tool": "click", "ok": True}, frame=368))
    ev = g.inspect(_obs(23.6, {"tool": "click", "ok": True, "dropped": [{"tool": "click", "code": "reload", "reason": "reloaded"}]}, frame=472))
    results.append(ForensicsCaseResult("C05_browser_reload", "Mid-episode reload with advancing clock resets screen cache", ev.is_browser_recovery and ev.recovery_code == "reload", f"rec={ev.is_browser_recovery}, code={ev.recovery_code}"))

    # Case 6: Mid-episode browser relaunch (clock keeps advancing!)
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(40.0, {"tool": "hold_keys", "ok": True}, frame=800))
    ev = g.inspect(_obs(45.2, {"tool": "hold_keys", "ok": True, "dropped": [{"tool": "hold_keys", "code": "relaunch", "reason": "relaunched"}]}, frame=904))
    results.append(ForensicsCaseResult("C06_browser_relaunch", "Mid-episode relaunch with advancing clock resets screen cache", ev.is_browser_recovery and ev.recovery_code == "relaunch", f"rec={ev.is_browser_recovery}, code={ev.recovery_code}"))

    # Case 7: Refused action (ok=False) MUST preserve state (prior program continues running!)
    g = ProtocolStateGuard(enable_reload_forensics=enable_reload_forensics)
    g.inspect(_obs(10.0, {"tool": "click", "ok": True}, frame=200))
    ev = g.inspect(_obs(10.2, {"tool": "scroll", "ok": False, "error": "refused"}, frame=204))
    results.append(ForensicsCaseResult("C07_refusal_survives", "Refused action (ok=False) does NOT falsely wipe state", (not ev.is_new_game and not ev.is_browser_recovery and ev.previous_action_refused), f"refused={ev.previous_action_refused}, rec={ev.is_browser_recovery}"))

    # Case 8: Local notice-skipped turn does NOT poison CausalControlLedger
    ledger = CausalControlLedger()
    ledger.record_sent(sanitize_action("click", {"x": 400, "y": 250}, 800, 500))
    ledger.attribute_outcome(elapsed_s=5.0, ok=True, skipped_by_notice=True, diff_mean=0.0, is_scene_shift=False, progress_delta=0.0, change_bbox=None)
    results.append(ForensicsCaseResult("C08_notice_no_credit", "Harness notice-skip is not falsely attributed in CausalLedger", ledger.total_updates == 0, f"updates={ledger.total_updates}"))

    # Case 9: Out-of-bounds coordinate clamping
    act9 = sanitize_action("click", {"x": 9999, "y": -42}, 800, 500)
    results.append(ForensicsCaseResult("C09_coord_clamp", "Out-of-bounds coordinates clamped strictly inside viewport", act9.params["x"] == 799 and act9.params["y"] == 0, f"params={act9.params}"))

    # Case 10: Sequence dependentRequired (x without y omitted cleanly)
    act10 = sanitize_action("sequence", {"steps": [{"keys": ["Space"], "buttons": [], "x": 120, "duration_ms": 200}]}, 800, 500)
    s0 = act10.params["steps"][0]
    results.append(ForensicsCaseResult("C10_seq_xy_pair", "Sequence step omits unpaired x when y is missing (API 1.3)", ("x" not in s0 and "y" not in s0), f"step0={s0}"))

    # Case 11: MAX_KEYS=8 and MAX_STEPS=200 hard enforcement
    many_keys = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
    many_steps = [{"keys": many_keys, "buttons": [], "duration_ms": 50} for _ in range(250)]
    act11 = sanitize_action("sequence", {"steps": many_steps}, 800, 500)
    ok11 = len(act11.params["steps"]) == MAX_STEPS and len(act11.params["steps"][0]["keys"]) == MAX_KEYS
    results.append(ForensicsCaseResult("C11_caps_enforced", "Sequence enforces MAX_KEYS=8 and MAX_STEPS=200 limits", ok11, f"steps={len(act11.params['steps'])}, keys={len(act11.params['steps'][0]['keys'])}"))

    # Case 12: AST sandbox blocks malicious & infinite-loop controller proposals
    rt = ControllerRuntime(budget_ms=20.0, enabled=True)
    bad1, r1 = rt.install_candidate("bad_import", "import os\ndef act(obs, mem): return None", [], 1.0)
    bad2, r2 = rt.install_candidate("bad_loop", "def act(obs, mem):\n    while True: pass", [], 1.0)
    bad3, r3 = rt.install_candidate("bad_dunder", "def act(obs, mem):\n    return ().__class__.__bases__", [], 1.0)
    ok12 = (not bad1) and (not bad2) and (not bad3)
    results.append(ForensicsCaseResult("C12_sandbox_safety", "AST sandbox rejects imports, while-loops, and dunder escapes", ok12, f"reasons={[r1, r2, r3]}"))

    passed = sum(1 for r in results if r.passed)
    return {
        "total": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4),
        "cases": [{"case_id": r.case_id, "description": r.description, "passed": r.passed, "detail": r.detail} for r in results],
    }
