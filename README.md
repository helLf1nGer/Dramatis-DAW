# Dramatis DAW — Timeline Surgeon

**Timeline Surgeon** is an *agent-facing* DAW (digital audio workstation) control surface for
AI-produced narrative audio — part of **Dramatis**, an agentic full-cast audiobook studio. Instead
of a human GUI, it gives the Director and sub-agents typed tools to **Observe** an audio timeline,
**Act** on it (align / move / trim / gain sound-effect cues), and **Verify** the result — all
deterministically.

**Headline capability:** align a sound effect's acoustic *peak* to the narration's stressed
syllable — e.g. land the apex of a giant's laugh exactly on the word *"laughed,"* instead of guessing
a timestamp.

## Live demo

`docs/` is a self-contained static page (visual-led): the **before/after timeline** of *"The Cave of
Polyphemus,"* showing the laugh cue slide into alignment, plus a 0:40–0:55 audio comparison. Enable
GitHub Pages (Settings → Pages → deploy from `main`, `/docs`) to serve it as a live URL.

## Two implementations

Built during a hackathon as two independent takes on the same spec:

- **`hellfinger/`** — helLf1nGer's implementation (spec-driven, adversarially reviewed).
- **`gepa/`** — tanny2109's implementation, evolved with a **GEPA** prompt-optimization loop
  (`gepa/optim/`).

Each carries the Timeline Surgeon DAW modules + tests:

| File | Role |
|------|------|
| `dramatis/audio/asset_timing.py` | asset peak / attack / tail analysis (incl. band-limited high-peak) |
| `dramatis/audio/timeline_index.py` | read-model timeline index (clips, anchors incl. energy-peak, regions) |
| `dramatis/audio/timeline_visual.py` | dependency-light SVG timeline |
| `dramatis/tools/timeline_ops.py` | typed tools: build index, analyze asset, render visual, align/move/trim/gain clip, review timing |
| `dramatis/agents/builtin/timeline_surgeon.md` | the surgeon sub-agent |

## Note

This is the **DAW portion** extracted from the Dramatis monorepo for showcase — the modules import
from the broader Dramatis runtime, so they are not standalone-runnable here. The `docs/` page is
fully self-contained.

## Credits

helLf1nGer · tanny2109
