"""Comprehensive unittest suite for APEX-GGA (protocol, forensics, vision, ledger, sandbox, Chrome E2E)."""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.forensics_suite import run_forensics_suite
from eval.harness import BENCHMARK_GAMES, LocalGGAHarness
from gga_apex import ApexAgent, ApexConfig
from gga_apex.brief_parser import BriefParser
from gga_apex.coach_gate import CoachDirective, CoachTrustGate, PhaseScheduler
from gga_apex.controller_sandbox import ControllerRuntime
from gga_apex.ledger import CausalControlLedger
from gga_apex.meta_memory import CrossGameMemory
from gga_apex.protocol import MAX_KEYS, MAX_STEPS, Observation, normalize_key, sanitize_action
from gga_apex.score_telemetry import ScoreTelemetry
from gga_apex.vision import MotionTrailEncoder, VisualAnalyzer


def _make_scene(rect_x: int, bg: tuple[int, int, int] = (12, 16, 26)) -> bytes:
    im = Image.new("RGB", (640, 400), bg)
    d = ImageDraw.Draw(im)
    # HUD bar at top
    d.rectangle([(0, 0), (640, 36)], fill=(18, 22, 34))
    d.text((12, 10), "SCORE: 100", fill=(50, 250, 120))
    # Playfield moving object
    d.ellipse([(rect_x - 16, 200), (rect_x + 16, 232)], fill=(245, 110, 25))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class TestApexGGA(unittest.TestCase):
    def test_protocol_forensics_12_of_12(self) -> None:
        report = run_forensics_suite(enable_reload_forensics=True)
        self.assertEqual(report["passed"], report["total"], f"Failed forensics cases: {report['cases']}")
        self.assertEqual(report["total"], 12)

    def test_key_normalization_and_sanitization(self) -> None:
        self.assertEqual(normalize_key("space"), "Space")
        self.assertEqual(normalize_key("up"), "ArrowUp")
        self.assertEqual(normalize_key("W"), "w")
        self.assertEqual(normalize_key("ArrowLeft"), "ArrowLeft")
        act = sanitize_action("click", {"x": -10, "y": 9999, "button": "left"}, 800, 500)
        self.assertEqual(act.params, {"x": 0, "y": 499, "button": "left"})
        bad_tool = sanitize_action("teleport", {}, 800, 500)
        self.assertEqual(bad_tool.tool, "skip")
        seq = sanitize_action(
            "sequence",
            {"steps": [{"keys": list("abcdefghijk"), "buttons": ["left"], "x": 100, "duration_ms": 50} for _ in range(230)]},
            800,
            500,
        )
        self.assertEqual(len(seq.params["steps"]), MAX_STEPS)
        self.assertEqual(len(seq.params["steps"][0]["keys"]), MAX_KEYS)
        self.assertNotIn("x", seq.params["steps"][0])  # unpaired x stripped

    def test_brief_parser_across_genres(self) -> None:
        p1 = BriefParser.parse("Destroy rival ships.", "Click Play to start. Use WASD to fly, aim with mouse, hold left mouse button to fire continuously.")
        self.assertEqual(p1.start_kind, "click_play")
        self.assertEqual(p1.genre_prior, "shooter")
        self.assertTrue(p1.uses_continuous_fire)

        p2 = BriefParser.parse("Turn-based dungeon.", "Press any key to begin; arrow keys one grid step per press. Press R to restart.")
        self.assertEqual(p2.start_kind, "any_key")
        self.assertEqual(p2.restart_key, "r")
        self.assertTrue(p2.turn_based)

        p3 = BriefParser.parse("Hold off mutant attacks.", "Click PLAY. Hover and press Q, W, E or R to build. A pointer resting at a window edge scrolls the camera.")
        self.assertEqual(p3.genre_prior, "rts_strategy")
        self.assertTrue(p3.edge_scroll_hazard)

    def test_motion_trail_encoder_and_hud_exclusion(self) -> None:
        va = VisualAnalyzer()
        f1 = _make_scene(200)
        f2 = _make_scene(260)
        f3 = _make_scene(320)
        va.analyze(f1)
        img, feat = va.analyze(f3, subframes=[(0.0, f1), (0.05, f2), (0.10, f3)])
        # Top HUD green text must NOT show up as a playfield entity
        self.assertTrue(all(e.cy >= 110 for e in feat.entities))
        self.assertTrue(any(e.hue_tag == "orange_red" for e in feat.entities))
        enc = MotionTrailEncoder(enable_trails=True)
        jpeg, rendered = enc.encode_actor_frame(img, feat.crop_box, [f1, f2], telemetry_banner="TEST")
        self.assertGreater(len(jpeg), 2000)
        self.assertLessEqual(max(rendered.size), 768)

    def test_causal_ledger_dead_clicks_and_reload(self) -> None:
        ledger = CausalControlLedger()
        for t in (1.0, 1.2, 1.4):
            ledger.record_sent(sanitize_action("click", {"x": 110, "y": 110}, 800, 500))
            ledger.attribute_outcome(t, True, False, 0.001, False, 0.0, None)
        self.assertTrue(ledger.is_dead_click(115, 118))
        # Mid-episode reload preserves verified control knowledge
        ledger.on_browser_reload()
        self.assertTrue(ledger.is_dead_click(115, 118))
        # New game resets cleanly
        ledger.reset_for_new_game()
        self.assertFalse(ledger.is_dead_click(115, 118))

    def test_coach_trust_gate_and_phase_scheduler(self) -> None:
        gate = CoachTrustGate(max_age_s=20.0, high_motion_threshold=0.08)
        d = CoachDirective(created_at_s=10.0, tactic_summary="Go right")
        self.assertTrue(gate.evaluate(d, elapsed_s=12.0, motion_energy_ema=0.02, is_score_stalled=False, is_frozen_stuck=False).follow_coach)
        # Stale directive ignored
        self.assertFalse(gate.evaluate(d, elapsed_s=35.0, motion_energy_ema=0.02, is_score_stalled=False, is_frozen_stuck=False).follow_coach)
        # High-velocity arcade motion ignores slow coach
        self.assertFalse(gate.evaluate(d, elapsed_s=18.0, motion_energy_ema=0.14, is_score_stalled=False, is_frozen_stuck=False).follow_coach)

        ps = PhaseScheduler(600.0)
        self.assertEqual(ps.current_phase(20.0).name, "DISCOVERY")
        self.assertEqual(ps.current_phase(100.0).name, "SYNTHESIS")
        self.assertEqual(ps.current_phase(300.0).name, "EXPLOIT")
        self.assertEqual(ps.current_phase(580.0).name, "ENDGAME")

    def test_score_stagnation_and_sandbox_eject(self) -> None:
        va = VisualAnalyzer()
        st = ScoreTelemetry(stagnation_window_s=10.0, enable_stagnation=True)
        # Simulate screen moving in middle without HUD progress for 12s -> SCORE_STALLED
        stalled = False
        for i in range(25):
            raw = _make_scene(200 + (i % 4) * 30)
            _, feat = va.analyze(raw)
            status = st.update(elapsed_s=i * 0.6, feat=feat)
            if status.is_score_stalled:
                stalled = True
                break
        self.assertTrue(stalled)

        rt = ControllerRuntime(budget_ms=20.0)
        ok, _ = rt.install_candidate("valid", "def act(obs, mem): return {'tool': 'press_key', 'params': {'key': 'Space'}}", [], 0.0)
        self.assertTrue(ok)
        # Browser reload guard must eject immediately
        res = rt.step(feat, elapsed_s=5.0, telemetry=status, is_browser_recovery=True)
        self.assertIsNone(res)
        self.assertFalse(rt.active)

    def test_cross_game_memory_separation(self) -> None:
        cm = CrossGameMemory(enabled=True)
        cm.record_vlm_latency(0.28)
        cm.finalize_episode("shooter", 2.5, controller_steps=45, controller_ejections=0, commit_used_s=0.5)
        self.assertEqual(cm.games_completed, 1)
        self.assertGreaterEqual(cm.commit_horizon_for("shooter", 0.5), 0.2)

    def test_real_headless_chrome_e2e(self) -> None:
        harness = LocalGGAHarness()
        agent = ApexAgent(ApexConfig(enable_vlm_actor=False, enable_async_coach=False))
        res = harness.run_episode(agent, BENCHMARK_GAMES[5], agent_name="APEX-GGA-Test", duration_s=8.0)
        self.assertGreater(res.normalized_score, 0.25)
        self.assertLess(res.p95_step_ms, 100.0)
        self.assertEqual(res.refused_actions, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
