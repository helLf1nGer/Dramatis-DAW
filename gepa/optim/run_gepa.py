"""Run GEPA over the Timeline Surgeon policy, using Claude Code as the LM.

Reflection + task models are both Opus 4.8 via `ClaudeCodeLM` (`claude -p`) —
no Anthropic API key. Long-horizon monitoring: every Opus call's cost / tokens
/ latency is logged to JSONL and summarized; GEPA's per-candidate scores and
the optimized instruction are written to a report.

    # wiring smoke (no Claude calls):
    uv run --extra optim python -m optim.run_gepa --dummy

    # real optimization (uses Claude Code / Opus 4.8 — costs subscription usage):
    uv run --extra optim python -m optim.run_gepa --real --max-metric-calls 24
    # then write the winning policy into the sub-agent prompt:
    uv run --extra optim python -m optim.run_gepa --real --max-metric-calls 24 --write-md
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import dspy

from optim.claude_code_lm import CallTelemetry, ClaudeCodeLM
from optim.dataset import build_scenarios
from optim.program import (
    SEED_INSTRUCTION,
    WEAK_SEED_INSTRUCTION,
    SurgeonPolicy,
    make_metric,
    to_examples,
)

_REPO = Path(__file__).resolve().parent.parent
_SURGEON_MD = _REPO / "dramatis" / "agents" / "builtin" / "timeline_surgeon.md"
_MD_BEGIN = "<!-- GEPA-OPTIMIZED-POLICY:BEGIN -->"
_MD_END = "<!-- GEPA-OPTIMIZED-POLICY:END -->"


def _split(scenarios):
    # Validate on the discriminating scenario: the laugh that must be ALIGNED
    # to a line_energy_peak (no suggested_patch hint). A weak policy fails it;
    # an optimized one lands the peak — so the val score actually moves.
    val = [s for s in scenarios if s.scenario_id == "laugh_unaligned"]
    train = [s for s in scenarios if s.scenario_id != "laugh_unaligned"]
    return train, val


def _optimized_instruction(program) -> str:
    for _name, predictor in program.named_predictors():
        sig = getattr(predictor, "signature", None)
        if sig is not None and getattr(sig, "instructions", None):
            return sig.instructions
    return SEED_INSTRUCTION


def _write_md(instruction: str) -> None:
    text = _SURGEON_MD.read_text(encoding="utf-8")
    block = (f"{_MD_BEGIN}\n## Learned policy (GEPA-optimized)\n\n"
             f"{instruction.strip()}\n{_MD_END}")
    if _MD_BEGIN in text and _MD_END in text:
        text = re.sub(re.escape(_MD_BEGIN) + r".*?" + re.escape(_MD_END), block,
                      text, flags=re.DOTALL)
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    _SURGEON_MD.write_text(text, encoding="utf-8")
    print(f"  wrote optimized policy into {_SURGEON_MD.relative_to(_REPO)}")


# ---------------------------------------------------------------------------
# Dummy wiring smoke (no Claude calls)
# ---------------------------------------------------------------------------


def run_dummy(out_dir: Path) -> None:
    from dspy.utils import DummyLM

    scns = build_scenarios(out_dir / "workspaces")
    by_id = {s.scenario_id: s for s in scns}
    metric = make_metric(by_id)
    examples = to_examples(scns)

    # Canned LM: ChainOfThought outputs are {reasoning, patches_json}.
    answers = [{"reasoning": "stub", "patches_json": "[]"} for _ in examples]
    dspy.configure(lm=DummyLM(answers))
    program = SurgeonPolicy()

    print("DUMMY wiring smoke (empty-patch policy):")
    for ex in examples:
        pred = program(scenario_brief=ex.scenario_brief,
                       issues_json=ex.issues_json, items_json=ex.items_json)
        result = metric(ex, pred)
        print(f"  {ex.scenario_id:16s} score={result.score}")
    print("Wiring OK — program → metric → Prediction(score, feedback) works.")


# ---------------------------------------------------------------------------
# Real GEPA run (Claude Code / Opus 4.8)
# ---------------------------------------------------------------------------


def run_real(out_dir: Path, *, auto: str | None, max_metric_calls: int,
             effort: str, write_md: bool, weak_seed: bool = False) -> None:
    tele = CallTelemetry(log_path=out_dir / "claude_calls.jsonl")
    task_lm = ClaudeCodeLM(telemetry=tele, label="task")
    reflection_lm = ClaudeCodeLM(telemetry=tele, label="reflection", effort=effort)
    dspy.configure(lm=task_lm)

    scns = build_scenarios(out_dir / "workspaces")
    by_id = {s.scenario_id: s for s in scns}
    train, val = _split(scns)
    metric = make_metric(by_id)

    print(f"Scenarios: train={[s.scenario_id for s in train]} "
          f"val={[s.scenario_id for s in val]}")
    budget = {"auto": auto} if auto else {"max_metric_calls": max_metric_calls}
    print(f"Starting GEPA (budget={budget}, reflection effort={effort}). "
          f"Each Opus call ~3-5s via claude -p...\n")

    gepa = dspy.GEPA(
        metric=metric,
        reflection_lm=reflection_lm,
        num_threads=1,            # serialize: scenarios share on-disk workspaces
        track_stats=True,
        log_dir=str(out_dir / "gepa_log"),
        seed=0,
        **budget,
    )
    student = SurgeonPolicy()
    seed_text = SEED_INSTRUCTION
    if weak_seed:
        seed_text = WEAK_SEED_INSTRUCTION
        for _name, predictor in student.named_predictors():
            predictor.signature = predictor.signature.with_instructions(seed_text)
        print("Using WEAK seed instruction (GEPA must recover the policy).\n")

    start = time.monotonic()
    optimized = gepa.compile(
        student, trainset=to_examples(train), valset=to_examples(val),
    )
    elapsed = time.monotonic() - start

    instruction = _optimized_instruction(optimized)
    (out_dir / "optimized_policy.txt").write_text(instruction, encoding="utf-8")

    # GEPA stats (best score, per-candidate val scores) if available.
    stats: dict = {}
    seed_val = best_val = None
    dr = getattr(optimized, "detailed_results", None)
    if dr is not None:
        for attr in ("best_idx", "val_aggregate_scores", "total_metric_calls"):
            if hasattr(dr, attr):
                stats[attr] = getattr(dr, attr)
        scores = stats.get("val_aggregate_scores") or []
        if scores:
            seed_val = scores[0]          # candidate 0 == the seed program
            best_val = max(scores)

    report = {
        "elapsed_seconds": round(elapsed, 1),
        "weak_seed": weak_seed,
        "seed_val_score": seed_val,
        "best_val_score": best_val,
        "score_improvement": (round(best_val - seed_val, 4)
                              if seed_val is not None and best_val is not None else None),
        "telemetry": tele.summary(),
        "gepa_stats": stats,
        "seed_instruction_chars": len(seed_text),
        "optimized_instruction_chars": len(instruction),
        "instruction_changed": instruction.strip() != seed_text.strip(),
    }
    (out_dir / "gepa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== GEPA DONE ===")
    print(json.dumps(report, indent=2))
    print(f"\noptimized policy -> {out_dir / 'optimized_policy.txt'}")
    print(f"call log         -> {out_dir / 'claude_calls.jsonl'}")
    if write_md:
        _write_md(instruction)
    else:
        print("  (re-run with --write-md to insert the optimized policy into "
              "timeline_surgeon.md)")


def main() -> None:
    ap = argparse.ArgumentParser(description="GEPA-optimize the Timeline Surgeon policy.")
    ap.add_argument("--real", action="store_true", help="Run real GEPA via Claude Code.")
    ap.add_argument("--dummy", action="store_true", help="Wiring smoke, no Claude calls.")
    ap.add_argument("--auto", choices=["light", "medium", "heavy"], default=None)
    ap.add_argument("--max-metric-calls", type=int, default=24)
    ap.add_argument("--effort", default="high", help="Reflection LM effort.")
    ap.add_argument("--write-md", action="store_true",
                    help="Insert the optimized policy into timeline_surgeon.md.")
    ap.add_argument("--weak-seed", action="store_true",
                    help="Start from a deliberately weak policy so GEPA must recover it.")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (
        _REPO / "optim" / "_runs" / time.strftime("run-%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"out dir: {out_dir}\n")

    if args.real:
        run_real(out_dir, auto=args.auto, max_metric_calls=args.max_metric_calls,
                 effort=args.effort, write_md=args.write_md, weak_seed=args.weak_seed)
    else:
        run_dummy(out_dir)


if __name__ == "__main__":
    main()
