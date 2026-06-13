"""A DSPy LM backed by Claude Code (`claude -p`), not the Anthropic API.

`ClaudeCodeLM` subclasses `dspy.BaseLM` and answers every DSPy/GEPA call by
shelling out to a headless Claude Code instance:

    claude -p "<user>" --system-prompt "<system>" --model claude-opus-4-8 \
        --allowedTools "" --output-format json --max-turns 1

This uses your existing Claude Code auth (OAuth/subscription) — **no
ANTHROPIC_API_KEY needed**. `--system-prompt` fully replaces Claude Code's
default system prompt (dropping its large cached preamble, tool schemas, and
CLAUDE.md), and `--allowedTools ""` makes it a pure single-shot LLM with no
tool use. Each call's `total_cost_usd` / token usage (reported by the CLI at
Opus 4.8 rates) is recorded for long-horizon monitoring.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import dspy

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are a precise assistant. Follow the instructions exactly and reply "
    "with only what is asked, in the exact format requested."
)


# ---------------------------------------------------------------------------
# Minimal OpenAI-ChatCompletion-shaped response (what dspy.BaseLM expects)
# ---------------------------------------------------------------------------


class _Message:
    def __init__(self, content: str) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = None


class _Choice:
    def __init__(self, content: str) -> None:
        self.index = 0
        self.finish_reason = "stop"
        self.message = _Message(content)


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    # dspy does `dict(response.usage)`, so usage must be a plain mapping.
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class _Response:
    """Duck-typed ChatCompletion: dspy reads choices[i].message.content + usage."""

    def __init__(self, content: str, model: str, usage: dict) -> None:
        self.choices = [_Choice(content)]
        self.usage = usage
        self.model = model


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


class CallTelemetry:
    """Thread-safe accumulator + JSONL log of every Claude Code call."""

    def __init__(self, log_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.total_cost_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.cache_creation_tokens = 0
        self.wall_ms = 0.0
        self.errors = 0

    def record(self, entry: dict) -> None:
        with self._lock:
            self.calls += 1
            self.total_cost_usd += float(entry.get("cost_usd") or 0.0)
            self.input_tokens += int(entry.get("input_tokens") or 0)
            self.output_tokens += int(entry.get("output_tokens") or 0)
            self.cache_read_tokens += int(entry.get("cache_read_tokens") or 0)
            self.cache_creation_tokens += int(entry.get("cache_creation_tokens") or 0)
            self.wall_ms += float(entry.get("wall_ms") or 0.0)
            if entry.get("error"):
                self.errors += 1
            if self.log_path:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")

    def summary(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "errors": self.errors,
                "total_cost_usd": round(self.total_cost_usd, 4),
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_creation_tokens": self.cache_creation_tokens,
                "wall_seconds": round(self.wall_ms / 1000.0, 1),
            }


# ---------------------------------------------------------------------------
# The LM
# ---------------------------------------------------------------------------


class ClaudeCodeLM(dspy.BaseLM):
    """DSPy LM that routes every call through `claude -p` (Opus 4.8)."""

    def __init__(
        self,
        model: str = "claude-opus-4-8",
        *,
        effort: str | None = None,
        timeout_s: int = 600,
        max_retries: int = 2,
        telemetry: CallTelemetry | None = None,
        label: str = "task",
        **kwargs: Any,
    ) -> None:
        # max_tokens/temperature are bookkeeping only — we never forward them to
        # the CLI (Opus 4.8 rejects temperature; Claude Code controls its own).
        super().__init__(model=model, model_type="chat", **kwargs)
        self.effort = effort
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.telemetry = telemetry
        self.label = label

    # -- prompt assembly -----------------------------------------------------

    @staticmethod
    def _flatten(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    parts.append(block.get("text", ""))
                else:
                    parts.append(str(block))
            return "\n".join(parts)
        return str(content)

    def _split(self, prompt: str | None, messages: list[dict] | None) -> tuple[str, str]:
        if messages:
            system_parts, user_parts = [], []
            for m in messages:
                role = m.get("role", "user")
                text = self._flatten(m.get("content", ""))
                if role == "system":
                    system_parts.append(text)
                elif role == "user":
                    user_parts.append(text)
                else:  # assistant / tool — fold in with a role label
                    user_parts.append(f"[{role}]\n{text}")
            system = "\n\n".join(p for p in system_parts if p) or _DEFAULT_SYSTEM
            user = "\n\n".join(p for p in user_parts if p)
            return system, user
        return _DEFAULT_SYSTEM, (prompt or "")

    # -- the call ------------------------------------------------------------

    def _invoke(self, system: str, user: str) -> dict:
        cmd = [
            "claude", "-p", user,
            "--model", self.model,
            "--system-prompt", system,
            "--allowedTools", "",
            "--output-format", "json",
            "--max-turns", "1",
        ]
        if self.effort:
            cmd += ["--effort", self.effort]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=self.timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude -p exited {proc.returncode}: {proc.stderr[:500]}",
            )
        data = json.loads(proc.stdout)
        if data.get("is_error"):
            raise RuntimeError(f"claude -p error: {data.get('result', '')[:500]}")
        return data

    def forward(self, prompt=None, messages=None, **kwargs):  # noqa: ANN001
        system, user = self._split(prompt, messages)
        start = time.monotonic()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                data = self._invoke(system, user)
                break
            except Exception as exc:  # subprocess/json/transient
                last_exc = exc
                logger.warning("ClaudeCodeLM call failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(1.5 * (attempt + 1))
        else:
            if self.telemetry:
                self.telemetry.record({
                    "label": self.label, "error": str(last_exc),
                    "wall_ms": (time.monotonic() - start) * 1000.0,
                })
            raise RuntimeError(f"ClaudeCodeLM exhausted retries: {last_exc}")

        text = data.get("result", "")
        usage = data.get("usage", {}) or {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        if self.telemetry:
            self.telemetry.record({
                "label": self.label,
                "model": self.model,
                "cost_usd": data.get("total_cost_usd"),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_read_tokens": usage.get("cache_read_input_tokens"),
                "cache_creation_tokens": usage.get("cache_creation_input_tokens"),
                "duration_api_ms": data.get("duration_api_ms"),
                "wall_ms": (time.monotonic() - start) * 1000.0,
                "chars_out": len(text),
            })
        return _Response(text, self.model, _usage(in_tok, out_tok))


# ---------------------------------------------------------------------------
# Manual smoke test:  uv run --extra optim python -m optim.claude_code_lm
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tele = CallTelemetry()
    lm = ClaudeCodeLM(telemetry=tele)
    dspy.configure(lm=lm)
    out = lm(messages=[
        {"role": "system", "content": "Answer with a single integer and nothing else."},
        {"role": "user", "content": "What is 21 + 21?"},
    ])
    print("LM output:", out)
    print("telemetry:", json.dumps(tele.summary(), indent=2))
