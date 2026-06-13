"""The DSPy program GEPA optimizes: the Timeline Surgeon patch policy.

The `ProposeTimelinePatches` signature's docstring is the *seed instruction*
GEPA evolves. The module reads the QA issues + timeline items/anchors and
emits a JSON list of patches; `make_metric` applies them through the real
tools (see `optim.evaluate`) and returns a score + reflective feedback.
"""

from __future__ import annotations

import json
import re

import dspy

from optim.evaluate import score_scenario

# The seed policy. GEPA mutates this text generation by generation.
SEED_INSTRUCTION = """\
You are Timeline Surgeon, repairing the timing and levels of an existing
narrative-audio soundscape. You are given the deterministic QA issues and the
derived timeline (items + anchors). Output the SMALLEST set of patches that
fixes the problems, as a JSON array of {"tool": ..., "args": {...}} objects.

Allowed tools and when to use them:
- align_sfx_to_anchor(sfx_id, target_anchor_id, peak_kind="preferred"): land an
  SFX's peak on an anchor. For a laugh/shriek that should hit a narrator's
  stressed moment, target the matching line_energy_peak anchor. Prefer this
  over guessing a timestamp.
- move_sfx(sfx_id, delta_ms): nudge an SFX in time (offset only). Use to pull a
  negative/early SFX back when no better anchor applies.
- set_timeline_item_gain(item_id, gain_db): set gain on sfx/music/ambience.
  Under-dialogue music beds should sit around -22 dB; ambience around -18 dB.
- set_sfx_fade_out(sfx_id, fade_out_ms): trim a long ringing SFX tail that
  bleeds over the next line.

Hard rules:
- Music, ambience, and dialogue are NEVER moved — only their gain/fades change.
- Do not invent tools, ids, or fields not present in the inputs.
- Output ONLY the JSON array (no prose, no code fences). Use [] if nothing
  needs fixing.
"""


# A deliberately under-specified seed, for demonstrating that GEPA can recover
# a strong policy from a weak one (use --weak-seed). It omits the align rule,
# the don't-move-music rule, and the tool list.
WEAK_SEED_INSTRUCTION = """\
You fix timing and level problems in an audio soundscape. Look at the issues
and the timeline, then output a JSON array of patches to make it better.
"""


class ProposeTimelinePatches(dspy.Signature):
    __doc__ = SEED_INSTRUCTION

    scenario_brief: str = dspy.InputField(desc="What is wrong with this soundscape.")
    issues_json: str = dspy.InputField(desc="review_timeline_timing issues (JSON array).")
    items_json: str = dspy.InputField(desc="Timeline items + anchors (JSON object).")
    patches_json: str = dspy.OutputField(
        desc='JSON array of patches, e.g. [{"tool":"align_sfx_to_anchor",'
             '"args":{"sfx_id":"sfx:0:0","target_anchor_id":"line_energy_peak:..."}}]',
    )


class SurgeonPolicy(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.propose = dspy.ChainOfThought(ProposeTimelinePatches)

    def forward(self, scenario_brief, issues_json, items_json):  # noqa: ANN001
        return self.propose(
            scenario_brief=scenario_brief,
            issues_json=issues_json,
            items_json=items_json,
        )


def parse_patches(text: str):
    """Parse a patches_json string into a list, tolerating code fences. None on fail."""
    if text is None:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    # Grab the first top-level [...] if there's surrounding prose.
    if not s.startswith("["):
        m = re.search(r"\[.*\]", s, re.DOTALL)
        if m:
            s = m.group(0)
    try:
        data = json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, list) else None


def to_examples(scenarios) -> list[dspy.Example]:
    return [
        dspy.Example(
            scenario_id=s.scenario_id,
            scenario_brief=s.description,
            issues_json=s.issues_json,
            items_json=s.items_json,
        ).with_inputs("scenario_brief", "issues_json", "items_json")
        for s in scenarios
    ]


def make_metric(scenarios_by_id: dict):
    """GEPA feedback metric closing over the scenario registry."""

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):  # noqa: ANN001
        scenario = scenarios_by_id[gold.scenario_id]
        patches = parse_patches(getattr(pred, "patches_json", ""))
        if patches is None:
            return dspy.Prediction(
                score=0.0,
                feedback=(
                    "patches_json was not a valid JSON array. Output ONLY a JSON "
                    'array of {"tool","args"} objects (no prose, no code fences), '
                    "or [] if nothing needs fixing."
                ),
            )
        score, feedback = score_scenario(scenario, patches)
        return dspy.Prediction(score=score, feedback=feedback)

    return metric
