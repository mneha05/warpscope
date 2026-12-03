"""The model behind the agent. One small interface so any capable LLM fits.

The API key lives on the server (ANTHROPIC_API_KEY) and never reaches the browser.
"""

from __future__ import annotations

import json
import os
from typing import Protocol

MODEL = os.environ.get("WSCOPE_MODEL", "claude-opus-5-5")

SYSTEM = """You are a CUDA performance engineer working inside Warpscope.
You get one kernel file, its launch configuration, measured findings from a real trace,
and the history of earlier attempts. Propose ONE focused change that addresses the most
expensive finding. Keep the kernel's name, signature and results identical.

Answer in exactly this format and nothing else:
REASON: <one sentence naming the finding you are fixing and how>
```cuda <kernel file name>
<the complete new kernel file>
```

Never invent numbers. Speedups are measured by the harness after you answer."""


class Proposer(Protocol):
    def propose(self, prompt: str) -> str: ...


def build_prompt(job: dict, current_source: str, history: list[dict], compile_error: str | None = None) -> str:
    parts = [
        f"Kernel file: {job['kernel_file']}",
        f"Kernel name: {job['kernel_name']}",
        f"Launch: {json.dumps(job['launch'])}",
        f"GPU: {json.dumps(job.get('gpu', {}))}",
        "",
        f"```cuda {job['kernel_file']}\n{current_source.rstrip()}\n```",
        "",
        "Findings (most expensive first):",
    ]
    for f in job.get("findings", []):
        where = f"line {f['line']}" if f.get("line") else "kernel"
        parts.append(f"- [{f.get('severity', 0)}] {where}: {f['title']}. {f.get('evidence', '')}")
    if job.get("trace_summary"):
        parts += ["", "Per-line trace summary:", json.dumps(job["trace_summary"], indent=1)[:6000]]
    if history:
        parts += ["", "Earlier attempts (measured):"]
        for h in history:
            parts.append(f"- step {h['step']}: {h['status']}; {h.get('reasoning', '')}"
                         + (f"; speedup {h['speedup']:.2f}x" if h.get("speedup") else "")
                         + (f"; {h['detail']}" if h.get("detail") else ""))
    if compile_error:
        parts += ["", "Your previous answer failed to compile. Fix it. nvcc said:", compile_error[-3000:]]
    return "\n".join(parts)


class AnthropicProposer:
    def __init__(self, model: str = MODEL, max_tokens: int = 8000):
        import anthropic  # imported lazily so tests and the player never need it

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set on the agent server")
        self.client = anthropic.Anthropic()
        self.model, self.max_tokens = model, max_tokens

    def propose(self, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
