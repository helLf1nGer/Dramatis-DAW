"""GEPA prompt-optimization harness for the Timeline Surgeon policy.

Isolated from the Dramatis runtime — nothing under ``dramatis/`` imports this
package. Install with the ``optim`` extra (``uv sync --extra optim``). The LM
backend is Claude Code itself (``claude -p``), so no Anthropic API key is
required — it uses your existing Claude Code auth.
"""
