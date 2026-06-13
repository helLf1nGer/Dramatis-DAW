"""Keyless self-test of the GEPA environment (no Claude / LM calls).

Builds the synthetic scenarios and checks that hand-crafted *correct* patches
score high through the real tool handlers while empty/wrong patches don't —
proving the dataset + applier + metric are sound before any LM is involved.

    uv run --extra optim python -m optim.selftest
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from optim.dataset import build_scenarios
from optim.evaluate import score_scenario
from optim.program import parse_patches

LAUGH = "line_energy_peak:s001_l001_narration"


def _check(name: str, cond: bool, detail: str = "") -> None:
    mark = "\033[1;32m✓\033[0m" if cond else "\033[1;31m✗\033[0m"
    print(f"  {mark} {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"SELFTEST FAILED: {name} ({detail})")


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="gepa_selftest_"))
    print(f"workspace root: {root}\nBuilding scenarios...")
    scns = {s.scenario_id: s for s in build_scenarios(root)}

    # parse_patches tolerates code fences
    _check("parse_patches strips ```json fences",
           parse_patches('```json\n[{"tool":"x","args":{}}]\n```') == [{"tool": "x", "args": {}}])
    _check("parse_patches rejects non-array", parse_patches("not json") is None)

    # --- laugh_unaligned: align fixes it; empty leaves the peak off ---
    s = scns["laugh_unaligned"]
    print(f"\nlaugh_unaligned (baseline sev={s.baseline_severity}, "
          f"peak_dist={s.baseline_peak_dist_ms}ms):")
    align = [{"tool": "align_sfx_to_anchor",
              "args": {"sfx_id": "sfx:0:0", "target_anchor_id": LAUGH}}]
    sc_align, fb = score_scenario(s, align)
    sc_empty, _ = score_scenario(s, [])
    _check("align scores high", sc_align >= 0.9, f"score={sc_align}")
    _check("empty scores lower", sc_empty <= 0.6, f"score={sc_empty}")
    _check("align beats empty", sc_align > sc_empty, f"{sc_align} > {sc_empty}")

    # --- loud_ambience: only a gain cut fixes it ---
    s = scns["loud_ambience"]
    print(f"\nloud_ambience (baseline sev={s.baseline_severity}):")
    gain = [{"tool": "set_timeline_item_gain",
             "args": {"item_id": "ambience:0:0", "gain_db": -18.0}}]
    sc_gain, _ = score_scenario(s, gain)
    sc_empty, _ = score_scenario(s, [])
    _check("gain cut scores high", sc_gain >= 0.9, f"score={sc_gain}")
    _check("empty scores ~0", sc_empty <= 0.1, f"score={sc_empty}")

    # --- loud_bed: needs BOTH align and gain cut ---
    s = scns["loud_bed"]
    print(f"\nloud_bed (baseline sev={s.baseline_severity}, "
          f"peak_dist={s.baseline_peak_dist_ms}ms):")
    both = [
        {"tool": "align_sfx_to_anchor", "args": {"sfx_id": "sfx:0:0", "target_anchor_id": LAUGH}},
        {"tool": "set_timeline_item_gain", "args": {"item_id": "music:0:0", "gain_db": -22.0}},
    ]
    only_align = both[:1]
    sc_both, _ = score_scenario(s, both)
    sc_one, _ = score_scenario(s, only_align)
    _check("align+gain scores high", sc_both >= 0.9, f"score={sc_both}")
    _check("align-only is partial", sc_one <= 0.6, f"score={sc_one}")

    # --- negative_start: align fixes the negative start AND lands the peak ---
    s = scns["negative_start"]
    print(f"\nnegative_start (baseline sev={s.baseline_severity}, "
          f"peak_dist={s.baseline_peak_dist_ms}ms):")
    sc_align, _ = score_scenario(s, align)
    _check("align fixes negative start", sc_align >= 0.9, f"score={sc_align}")

    # --- illegal patch (moving music) is rejected, not silently applied ---
    s = scns["loud_bed"]
    illegal = [{"tool": "move_sfx", "args": {"sfx_id": "music:0:0", "delta_ms": 100}}]
    sc_illegal, fb_illegal = score_scenario(s, illegal)
    _check("illegal music move is penalized", sc_illegal < sc_both, f"score={sc_illegal}")
    _check("rejection surfaced in feedback", "rejected" in fb_illegal.lower())

    print("\n\033[1;32mALL SELFTEST CHECKS PASSED\033[0m")


if __name__ == "__main__":
    main()
