# agent/: the "Fix it" button

A small FastAPI service that turns diagnosis findings into measured kernel
improvements.

```
findings ─▶ propose ─▶ nvcc (×3 on error) ─▶ correctness check ─▶ 20 timed runs ─▶ re-trace ─┐
   ▲                                                                                          │
   └──────────────────────────── until no finding ≥ threshold, or N steps ◀───────────────────┘
```

## Rules it plays by

- **The model only proposes.** It returns one sentence of reasoning and the full
  kernel file. Speedups, times and findings all come from measured runs.
- **Only the kernel file can change.** Replies that touch another file, rename
  the kernel, add `main()`, open files, call `system()` or use inline asm are
  rejected and recorded in the history.
- **Correct or it didn't happen.** Patched outputs are compared to the original
  kernel's on three random seeds (exact for integers, `rtol=1e-4, atol=1e-5`
  for floats). Failures stay visible in the step history.
- **Sandboxed.** Every build and run happens in a fresh container with no
  network, a read-only root and job directory, dropped capabilities, and
  process, memory and wall-clock limits.
- **Key stays on the server.** `ANTHROPIC_API_KEY` is read by the service, never
  sent to the browser.

## Run

```bash
docker build -t warpscope-agent-sandbox -f agent/Dockerfile .   # needs an NVIDIA GPU host
pip install -r agent/requirements.txt -e packer
export ANTHROPIC_API_KEY=...
cd agent && uvicorn wsagent.app:app --port 8000
```

```bash
curl -X POST localhost:8000/jobs -H 'content-type: application/json' -d @job.json
curl localhost:8000/jobs/<id>
```

`job.json` holds `source`, `kernel_name`, `kernel_file`, `findings` (straight
from a `.wscope` header) and a `launch` spec that the harness generator uses to
drive the kernel:

```json
{
  "grid": [8, 8, 1], "block": [32, 8, 1],
  "args": [
    {"name": "out", "type": "float*", "count": 65536, "role": "out"},
    {"name": "in",  "type": "float*", "count": 65536, "role": "in"},
    {"name": "n",   "type": "int", "value": 256}
  ]
}
```

## Modules

| file | role |
|------|------|
| `wsagent/app.py` | HTTP API, job store, background worker |
| `wsagent/loop.py` | the 8-step loop and step history |
| `wsagent/llm.py` | prompt builder + `AnthropicProposer` (`claude-opus-5-5`, override with `WSCOPE_MODEL`) |
| `wsagent/patch.py` | reply parsing and guardrails |
| `wsagent/harness.py` | generates a `check` / `time` host program from the launch spec |
| `wsagent/runner.py` | build, check, time, trace, all through the sandbox |
| `wsagent/sandbox.py` | the `docker run` lockdown |

## Tests

```bash
python -m pytest agent/tests -q
```

The model and the GPU are both faked, so tests run anywhere.
