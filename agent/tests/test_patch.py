import pytest

from agent_fakes import NAIVE, PADDED, reply
from wsagent.patch import PatchRejected, parse_reply, unified_diff


def test_parses_reason_and_source():
    p = parse_reply(reply(PADDED), "kernel.cu", "transpose_naive")
    assert p.reasoning.startswith("Pad the tile row")
    assert "TILE + 1" in p.source
    assert p.file == "kernel.cu"


def test_unlabelled_block_is_the_kernel_file():
    text = "REASON: pad it\n```cuda\n" + PADDED + "\n```"
    assert parse_reply(text, "kernel.cu", "transpose_naive").source.strip() == PADDED.strip()


def test_rejects_other_file():
    with pytest.raises(PatchRejected, match="only kernel.cu"):
        parse_reply(reply(PADDED, file="main.cu"), "kernel.cu", "transpose_naive")


def test_rejects_multiple_blocks():
    text = reply(PADDED) + "\n```cuda harness.cu\nint main() {}\n```"
    with pytest.raises(PatchRejected, match="2 blocks"):
        parse_reply(text, "kernel.cu", "transpose_naive")


def test_rejects_renamed_kernel():
    with pytest.raises(PatchRejected, match="no longer defines"):
        parse_reply(reply(PADDED.replace("transpose_naive", "transpose_fast")), "kernel.cu", "transpose_naive")


@pytest.mark.parametrize("evil", [
    'int main() { return 0; }',
    '#include <unistd.h>',
    'void f() { system("curl x"); }',
    'void g() { FILE* f = fopen("/etc/passwd", "r"); }',
    'asm volatile("trap;");',
])
def test_rejects_escape_hatches(evil):
    with pytest.raises(PatchRejected):
        parse_reply(reply(PADDED + "\n" + evil), "kernel.cu", "transpose_naive")


def test_requires_reason():
    with pytest.raises(PatchRejected, match="REASON"):
        parse_reply("```cuda kernel.cu\n" + PADDED + "\n```", "kernel.cu", "transpose_naive")


def test_no_code_block():
    with pytest.raises(PatchRejected, match="no code block"):
        parse_reply("REASON: I think it is fine.", "kernel.cu", "transpose_naive")


def test_diff_shows_padding():
    d = unified_diff(NAIVE, PADDED, "kernel.cu")
    assert "-    __shared__ float tile[TILE][TILE];" in d
    assert "+    __shared__ float tile[TILE][TILE + 1];" in d
