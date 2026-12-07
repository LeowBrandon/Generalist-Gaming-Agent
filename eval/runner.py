"""CLI runner for evaluating APEX-GGA or any custom agent on local HTML5 browser games."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.harness import BENCHMARK_GAMES, LocalGGAHarness
from gga_apex import ApexAgent, ApexConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run APEX-GGA on local GGA API 1.3 Headless-Chrome games.")
    parser.add_argument("--game", default="all", help="Game ID or 'all'")
    parser.add_argument("--seconds", type=float, default=25.0, help="Virtual game seconds per episode")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8001/v1", help="Optional local offline SGLang/vLLM URL")
    parser.add_argument("--cpu-only", action="store_true", help="Disable VLM polling and run pure 5 Hz Tier-0 engine")
    parser.add_argument("--out", default="", help="Optional JSON telemetry output path")
    args = parser.parse_args()

    selected = BENCHMARK_GAMES if args.game == "all" else [g for g in BENCHMARK_GAMES if g.game_id == args.game]
    if not selected:
        raise SystemExit(f"Unknown game: {args.game}. Available: {[g.game_id for g in BENCHMARK_GAMES]}")

    cfg = ApexConfig(
        vlm_base_url=args.vlm_url,
        enable_vlm_actor=not args.cpu_only,
        enable_async_coach=not args.cpu_only,
    )
    agent = ApexAgent(cfg)
    harness = LocalGGAHarness()

    rows = []
    for spec in selected:
        res = harness.run_episode(agent, spec, agent_name="APEX-GGA", duration_s=args.seconds)
        print(
            f"[{spec.split:24s}] {spec.game_id:16s} | norm={res.normalized_score:.4f} "
            f"(raw={res.raw_score:6.1f}/{spec.reference_score:6.1f}) | {res.effective_hz:4.1f} Hz | "
            f"p95={res.p95_step_ms:5.2f} ms | refused={res.refused_actions}"
        )
        rows.append(
            {
                "game_id": res.game_id,
                "genre": res.genre,
                "split": res.split,
                "raw_score": res.raw_score,
                "normalized_score": res.normalized_score,
                "turns": res.turns,
                "effective_hz": res.effective_hz,
                "mean_step_ms": res.mean_step_ms,
                "p95_step_ms": res.p95_step_ms,
                "p99_step_ms": res.p99_step_ms,
                "refused_actions": res.refused_actions,
            }
        )

    mean_norm = sum(r["normalized_score"] for r in rows) / max(1, len(rows))
    print(f"\nMean Normalized Score ({len(rows)} games): {mean_norm:.4f}")
    print("Agent Diagnostics:", json.dumps(agent.get_diagnostics(), indent=2))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"mean_normalized_score": round(mean_norm, 4), "games": rows, "diagnostics": agent.get_diagnostics()}, indent=2))


if __name__ == "__main__":
    main()
