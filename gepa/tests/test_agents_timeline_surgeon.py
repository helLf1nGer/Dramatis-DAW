"""The Timeline Surgeon builtin sub-agent: loads, and its restricted tool
whitelist resolves against the real registry (no dangling/typo'd tools,
no default Gemini proof-listening)."""

from __future__ import annotations

from pathlib import Path

import dramatis.agents.loader as loader_mod
from dramatis.agents.loader import load_agent_definition
from dramatis.runtime.registry import ToolRegistry
from dramatis.tools import register_all_tools
from dramatis.workspace.manager import ProductionWorkspace

_BUILTIN = Path(loader_mod.__file__).parent / "builtin"


def test_loads_with_expected_frontmatter():
    d = load_agent_definition(_BUILTIN, "timeline_surgeon")
    assert d.name == "timeline_surgeon"
    assert d.role_name == "timeline_surgeon"
    assert d.system_prompt  # non-empty body
    # Headline capabilities are whitelisted.
    for tool in ("build_timeline_index", "align_sfx_to_anchor",
                 "review_timeline_timing", "move_sfx"):
        assert tool in d.tools
    # Uses the standard QA-note tool, like the other QA sub-agents.
    assert "save_qa_note" in d.tools
    # Gemini proof-listening is NOT in the default inner loop.
    assert "review_chapter_mix" not in d.tools


def test_whitelist_resolves_against_registry(tmp_path: Path):
    ws = ProductionWorkspace.create(tmp_path, "novel")
    registry = ToolRegistry()
    register_all_tools(registry, ws)
    d = load_agent_definition(_BUILTIN, "timeline_surgeon")

    missing = [t for t in d.tools if t not in registry.tool_names]
    assert missing == [], f"surgeon references unregistered tools: {missing}"

    # subset() must yield exactly the whitelist (nothing silently dropped).
    restricted = registry.subset(d.tools)
    assert set(restricted.tool_names) == set(d.tools)


def test_register_all_tools_includes_timeline_layer(tmp_path: Path):
    ws = ProductionWorkspace.create(tmp_path, "novel")
    registry = ToolRegistry()
    register_all_tools(registry, ws)
    for tool in ("build_timeline_index", "align_sfx_to_anchor",
                 "review_timeline_timing", "set_timeline_item_gain"):
        assert tool in registry.tool_names
