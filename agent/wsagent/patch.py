"""Parse model replies into a patch, and enforce what a patch may touch.

The model must answer in exactly this shape:

    REASON: <one sentence tied to a finding>
    ```cuda <kernel file name>
    <the complete new kernel file>
    ```

Guardrails: exactly one file block, it must be the kernel file, the kernel
entry point must survive, and no host-side escape hatches are allowed.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

MAX_SOURCE_BYTES = 64_000

_BLOCK = re.compile(r"```(?:cuda|cu|c\+\+|cpp)?[ \t]*([^\n`]*)\n(.*?)```", re.S)
_REASON = re.compile(r"^\s*REASON:\s*(.+)$", re.M)

# things a kernel file has no business doing inside the sandbox
_FORBIDDEN = [
    (re.compile(r"\bsystem\s*\("), "calls system()"),
    (re.compile(r"\bpopen\s*\("), "calls popen()"),
    (re.compile(r"\bfopen\s*\("), "opens files"),
    (re.compile(r"#\s*include\s*[<\"](?:unistd|sys/|fstream|cstdio|stdio)"), "includes host I/O headers"),
    (re.compile(r"\basm\s*\(|\basm\s+volatile"), "uses inline assembly"),
]


class PatchRejected(ValueError):
    """The reply was parsed but violates a guardrail. Recorded, never applied."""


@dataclass(frozen=True)
class Patch:
    reasoning: str
    source: str
    file: str


def parse_reply(text: str, kernel_file: str, kernel_name: str) -> Patch:
    m = _REASON.search(text)
    reasoning = m.group(1).strip() if m else ""
    blocks = _BLOCK.findall(text)
    if not blocks:
        raise PatchRejected("reply contains no code block")
    if len(blocks) > 1:
        names = {b[0].strip() or "<unnamed>" for b in blocks}
        raise PatchRejected(f"reply edits {len(blocks)} blocks ({', '.join(sorted(names))}); only {kernel_file} may change")
    label, source = blocks[0]
    label = label.strip()
    if label and label != kernel_file:
        raise PatchRejected(f"patch targets {label!r}; only {kernel_file} may change")
    return check_source(Patch(reasoning, source.rstrip() + "\n", kernel_file), kernel_name)


def check_source(patch: Patch, kernel_name: str) -> Patch:
    src = patch.source
    if len(src.encode()) > MAX_SOURCE_BYTES:
        raise PatchRejected("patched file is too large")
    if not re.search(rf"__global__\s+void\s+{re.escape(kernel_name)}\s*\(", src):
        raise PatchRejected(f"patched file no longer defines __global__ void {kernel_name}(...)")
    if re.search(r"\bint\s+main\s*\(", src):
        raise PatchRejected("patched file defines main(); only the kernel may change")
    for rx, why in _FORBIDDEN:
        if rx.search(src):
            raise PatchRejected(f"patched file {why}")
    if not patch.reasoning:
        raise PatchRejected("reply has no REASON line")
    return patch


def unified_diff(old: str, new: str, name: str) -> str:
    return "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"a/{name}", tofile=f"b/{name}",
    ))
