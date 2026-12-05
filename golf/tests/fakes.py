from dataclasses import dataclass, field

from wsagent.runner import Build, Check, Timing, TraceResult


@dataclass
class FakeGPU:
    """Stands in for nvcc + the GPU. Times are looked up by a marker in the source."""
    times: dict = field(default_factory=lambda: {"ref": 2.0})
    wrong: bool = False
    broken: bool = False
    trace_path: str | None = "/traces/sub.wscope"
    sources: dict = field(default_factory=dict)

    def factory(self, work, ch, launch):
        self.launch = launch
        return self

    def build(self, tag, source):
        self.sources[tag] = source
        if tag == "sub" and self.broken:
            return Build(False, "error: expected ';'")
        return Build(True)

    def check(self, ref_tag, tag):
        return Check(False, 1.0, "out differs at 7") if self.wrong else Check(True)

    def time(self, tag, runs=20):
        src = self.sources[tag]
        t = next((v for k, v in self.times.items() if f"// {k}" in src), self.times["ref"])
        return Timing(t, (t * 0.95, t * 1.05), [t] * runs)

    def trace(self, tag, timing):
        return TraceResult(self.trace_path, [])
