# GEPA optimization of the Timeline Surgeon policy

GEPA-optimizes the `timeline_surgeon` patch policy, using **Claude Code itself
as the LM** (`claude -p`, Opus 4.8) — **no Anthropic API key required**, it
uses your existing Claude Code auth.

This package is **isolated from the Dramatis runtime** — nothing under
`dramatis/` imports `dspy`. The only thing that flows back into the repo is the
optimized prompt text written into `dramatis/agents/builtin/timeline_surgeon.md`.

## What it does

1. **Dataset** (`dataset.py`) — builds synthetic *mistimed soundscape*
   scenarios (laugh starting on the line boundary instead of the stressed word,
   a too-loud music/ambience bed, an SFX with a negative derived start) as real,
   keyless Dramatis workspaces.
2. **Program** (`program.py`) — a `dspy.Signature` whose docstring is the
   surgeon's patch *policy*. Given the QA issues + derived timeline, it emits a
   JSON list of patches. GEPA evolves that docstring.
3. **Environment** (`evaluate.py`) — applies the proposed patches through the
   **real** Timeline Surgeon tools (`align_sfx_to_anchor`, `move_sfx`,
   `set_timeline_item_gain`, `set_sfx_fade_out`, …), re-derives the index, and
   scores via `review_index` severity reduction + peak-on-anchor accuracy.
   Illegal patches (moving music/ambience/dialogue) are rejected and penalized,
   exactly as in production. The score + textual feedback are GEPA's reflective
   signal.
4. **LM** (`claude_code_lm.py`) — `ClaudeCodeLM(dspy.BaseLM)` shells out to
   `claude -p --system-prompt … --allowedTools "" --model claude-opus-4-8
   --output-format json`. Per-call cost/tokens/latency (reported by the CLI at
   Opus 4.8 rates) are logged for long-horizon monitoring.
5. **Runner** (`run_gepa.py`) — wires it together, writes the optimized policy,
   a telemetry/Pareto report, and (optionally) the policy back into the
   sub-agent prompt.

## Install

```bash
uv sync --extra optim     # adds dspy (3.2.x); never a runtime dep of Dramatis
```

## Run

```bash
# Keyless environment self-test (no LM calls) — proves the metric is sound:
uv run --extra optim python -m optim.selftest

# Wiring smoke (no Claude calls):
uv run --extra optim python -m optim.run_gepa --dummy

# Real optimization via Claude Code / Opus 4.8 (uses subscription usage, no API key):
uv run --extra optim python -m optim.run_gepa --real --max-metric-calls 24 --effort high

# Same, and write the winning policy into timeline_surgeon.md:
uv run --extra optim python -m optim.run_gepa --real --max-metric-calls 24 --write-md
```

Each `--real` run writes to `optim/_runs/<timestamp>/`:
`optimized_policy.txt`, `gepa_report.json` (cost/tokens/score trajectory),
`claude_calls.jsonl` (every Opus call), and `gepa_log/` (GEPA's candidates +
reflective rationale).

## Notes

- **Cost / speed:** every LM call spawns a headless `claude -p` process
  (~3–5 s each, ~$0.03–0.05 of subscription usage from the carried Claude Code
  context). Keep `--max-metric-calls` modest for quick runs; scale up with
  `--auto light|medium|heavy` for a real optimization.
- **Bridge:** v1 optimizes the *decision policy* (issues+index → patches) rather
  than running the full agent tool-loop under DSPy — tractable with a
  subprocess LM. The real tools apply the patches and score them.
- Runs are single-threaded (`num_threads=1`) because scenarios share on-disk
  workspaces.
