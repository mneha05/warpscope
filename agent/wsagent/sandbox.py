"""Run build/run/trace commands inside a locked-down Docker container.

- no network
- read-only root filesystem and read-only job directory
- the only writable places are /out (artifacts) and a small /tmp tmpfs
- CPU, memory, process and wall-clock limits
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

IMAGE = os.environ.get("WSCOPE_SANDBOX_IMAGE", "warpscope-agent-sandbox:latest")


@dataclass
class Result:
    code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out


def docker_cmd(job_dir: Path, out_dir: Path, argv: list[str], *, gpu: bool = True,
               image: str = IMAGE, memory: str = "4g", cpus: str = "2",
               env: dict[str, str] | None = None) -> list[str]:
    cmd = [
        "docker", "run", "--rm",
        "--network", "none",
        "--read-only",
        "--security-opt", "no-new-privileges",
        "--cap-drop", "ALL",
        "--pids-limit", "256",
        "--memory", memory,
        "--cpus", cpus,
        "--tmpfs", "/tmp:rw,size=256m",
        "-v", f"{Path(job_dir).resolve()}:/job:ro",
        "-v", f"{Path(out_dir).resolve()}:/out:rw",
        "-w", "/job",
    ]
    if gpu:
        cmd += ["--gpus", "all"]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    return cmd + [image, *argv]


def run(job_dir: Path, out_dir: Path, argv: list[str], *, timeout: float = 120, gpu: bool = True,
        env: dict[str, str] | None = None) -> Result:
    cmd = docker_cmd(job_dir, out_dir, argv, gpu=gpu, env=env)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return Result(p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired as e:
        return Result(-1, e.stdout or "", (e.stderr or "") + f"\n[sandbox] timed out after {timeout}s", True)
