# Architecture

Capture runs where the GPU is. Everything after the trace file runs anywhere,
and the player is a static site anyone can open.

```mermaid
flowchart LR
    subgraph gpu["GPU host"]
        app["your CUDA app<br/>built with -lineinfo"]
        nvbit["capture/<br/>NVBit tool<br/>warpscope_nvbit.so"]
        timing["uninstrumented run<br/>CUDA events · ncu"]
        app -- LD_PRELOAD --> nvbit
        app --> timing
    end

    subgraph py["anywhere with Python"]
        packer["packer/<br/>derive banks, sectors,<br/>divergence, warp states"]
        rules["rules.py + rules.toml<br/>diagnosis findings"]
        packer --> rules
    end

    nvbit -- ".wsraw + header" --> packer
    timing -- "time_ms" --> packer
    rules -- ".wscope" --> player

    subgraph web["browser (static site)"]
        player["player/<br/>worker decode → typed arrays<br/>one Zustand clock"]
        three["3D die · beams · banks"]
        panels["timeline · bank grid ·<br/>coalescing · source · roofline"]
        audio["Web Audio bank synth"]
        player --> three & panels & audio
    end

    subgraph loop["closed loop (GPU host)"]
        agent["agent/<br/>propose → build → verify<br/>→ time → re-trace"]
        golf["golf/<br/>check → time → trace → rank"]
    end

    player -- "Fix it" --> agent
    agent -- patched kernel --> app
    golf -- submission --> app
    agent -- "after.wscope + diff" --> player
    golf -- "leaderboard + replays" --> player
```

## The pieces

| Dir | Language | Job |
|-----|----------|-----|
| [`capture/`](../capture) | C++17 / CUDA / NVBit | Instruments global and shared loads and stores, branches and barriers. Writes 160-byte records into a device ring buffer that a host thread drains to disk. Filters: `WSCOPE_KERNEL`, `WSCOPE_BLOCKS`, `WSCOPE_SAMPLE`. |
| [`packer/`](../packer) | Python, NumPy | Turns raw records into a chunked, zstd-compressed `.wscope`. Computes every derived number (bank conflict degree with broadcast, 32 B sectors, 128 B segments, divergence, per-warp state, per-line totals) so the browser never has to. Also ships a small SIMT simulator that produces the bundled demo traces. |
| [`packer/warpscope/rules.py`](../packer/warpscope/rules.py) | Python | Six deterministic diagnosis rules. Thresholds live in [`rules.toml`](../packer/warpscope/rules.toml). |
| [`player/`](../player) | TypeScript, React, three.js | Streams chunks through a Web Worker, decodes into typed arrays, drives the 3D view, 2D panels and audio from one clock. |
| [`agent/`](../agent) | Python, FastAPI, Docker | The **Fix it** loop. The model only proposes; the runner builds, checks against the original on seeded inputs, times 20 runs, and re-traces. Sandbox has no network and only the kernel file can change. |
| [`golf/`](../golf) | Python, FastAPI, SQLite | Five fixed challenges, a checker that reuses the agent's sandbox runner, and a leaderboard where every entry carries its replay. |

## Two clocks, on purpose

Instrumentation slows a kernel by orders of magnitude, so the **order** of events
in a trace is real but their **timing** is not. Warpscope never pretends otherwise:

- Replay position is labeled **event order**.
- Run time on screen comes from a separate, uninstrumented run (`time_ms`, with spread).
- Traces made by the simulator say **modeled** next to the time; captured ones say **measured**.

## Trace format

See [`FORMAT.md`](FORMAT.md).
