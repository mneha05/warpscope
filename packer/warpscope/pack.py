"""Turn raw events + header into a finished .wscope: derive stats, diagnose, write."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import format as fmt
from .derive import derive
from .rules import diagnose, load_config


def finalize(header: dict, events: np.ndarray, out: str | Path, rules_path: str | None = None) -> dict:
    events = events[np.argsort(events["seq"], kind="stable")]
    trace = fmt.Trace(header, events)
    d = derive(trace)
    d["findings"] = diagnose(header, d, load_config(rules_path))
    header["derived"] = d
    size = fmt.write(out, header, trace.events)
    return {"path": str(out), "bytes": size, "events": len(events), "findings": len(d["findings"])}
