"""`warpscope` command line: simulate demos, pack captures, inspect and diagnose traces."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from . import format as fmt
from .pack import finalize
from .sim import DEMOS, run_demo

app = typer.Typer(add_completion=False, help="Pack, inspect and diagnose Warpscope GPU traces.")

REPO = Path(__file__).resolve().parents[2]


@app.command()
def sim(
    name: str = typer.Argument(..., help=f"one of: {', '.join(DEMOS)}"),
    out: Path = typer.Option(None, "-o", help="output .wscope path"),
    demos: Path = typer.Option(REPO / "demos", help="directory holding the demo .cu files"),
):
    """Simulate a bundled demo kernel and write its trace."""
    header, ev = run_demo(name, demos)
    out = out or Path(f"{name}.wscope")
    r = finalize(header, ev, out)
    typer.echo(f"{r['path']}: {r['events']:,} events, {r['bytes']:,} bytes, {r['findings']} findings")


@app.command()
def demos(
    out_dir: Path = typer.Option(REPO / "player" / "public" / "traces", "-o"),
    demos_dir: Path = typer.Option(REPO / "demos"),
):
    """Simulate every demo kernel and write an index.json for the player."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name in DEMOS:
        header, ev = run_demo(name, demos_dir)
        path = out_dir / f"{name}.wscope"
        r = finalize(header, ev, path)
        t = fmt.read_header(path)[0]
        index.append({
            "id": name, "file": f"{name}.wscope", "kernel": name,
            "events": r["events"], "bytes": r["bytes"],
            "time_ms": t["measurements"]["time_ms"],
            "findings": [f["title"] for f in t["derived"]["findings"]],
            "coalescing": t["derived"]["totals"]["coalescing"],
            "avg_conflict": t["derived"]["totals"]["avg_conflict"],
        })
        typer.echo(f"  {name:22s} {r['events']:>7,} events  {r['bytes']:>8,} B  {r['findings']} findings")
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))


@app.command()
def pack(
    raw: Path = typer.Argument(..., help="raw capture from the NVBit tool (.wsraw)"),
    meta: Path = typer.Argument(..., help="JSON header written by the NVBit tool"),
    out: Path = typer.Option(None, "-o"),
    timing: Path = typer.Option(None, help="JSON with uninstrumented time_ms/bytes/flops"),
    rules: Path = typer.Option(None, help="custom rules.toml"),
):
    """Pack a raw NVBit capture into a .wscope trace."""
    import numpy as np

    header = json.loads(meta.read_text())
    ev = np.fromfile(raw, dtype=fmt.EVENT_DTYPE)
    if timing:
        header["measurements"] = json.loads(timing.read_text())
    header.setdefault("source", "nvbit")
    r = finalize(header, ev, out or raw.with_suffix(".wscope"), str(rules) if rules else None)
    typer.echo(f"{r['path']}: {r['events']:,} events, {r['findings']} findings")


@app.command()
def info(trace: Path):
    """Print a trace's header summary."""
    h, _ = fmt.read_header(trace)
    k, g, t = h["kernel"], h["gpu"], h["derived"]["totals"]
    typer.echo(f"{k['name']}  grid={k['grid']} block={k['block']}  on {g['name']}  [{h['source']}]")
    typer.echo(f"  events {h['event_count']:,}  coalescing {t['coalescing']:.0%}  "
               f"avg bank conflict {t['avg_conflict']:.2f}  divergent branches {t['divergent_branches']}")
    typer.echo(f"  time {h['measurements']['time_ms'] * 1e3:.1f} us  bytes {h['measurements']['bytes']:,.0f}")


@app.command()
def diagnose(trace: Path):
    """List findings for a trace, most expensive first."""
    h, _ = fmt.read_header(trace)
    fs = h["derived"]["findings"]
    if not fs:
        typer.echo("No findings. Clean kernel.")
    for f in fs:
        where = f"line {f['line']}" if f["line"] else "kernel"
        typer.echo(f"[{f['severity']:3d}] {where}: {f['title']}\n      {f['evidence']}\n      fix: {f['fix']}")


if __name__ == "__main__":
    app()
