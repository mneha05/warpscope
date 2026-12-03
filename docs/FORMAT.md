# The `.wscope` trace format (v1)

A `.wscope` file is a single binary blob that the browser can stream chunk by chunk.
All integers are little-endian.

```
+---------------------------+
| magic   "WSCOPE\0\1" (8B) |
| u32     header_len        |
| header  (UTF-8 JSON)      |  metadata, kernel table, measurements, derived stats, chunk index
+---------------------------+
| chunk 0 (zstd)            |  N fixed-size event records
| chunk 1 (zstd)            |
| ...                       |
+---------------------------+
```

Chunk offsets in the header index are relative to the first byte after the header,
so a reader can `fetch` the header, then issue range requests per chunk.

## Header (JSON)

| key            | contents |
|----------------|----------|
| `version`      | `1` |
| `source`       | `"nvbit"` for real captures, `"sim"` for simulator traces |
| `gpu`          | `name`, `cc` (compute capability), `sm_count`, `warps_per_sm`, `peak_gbps`, `peak_gflops` |
| `kernel`       | `name`, `file`, `source` (full text), `grid`, `block`, `smem_bytes` |
| `instrs`       | SASS table: `[{id, sass, line, kind}]` |
| `measurements` | uninstrumented `time_ms`, `bytes`, `flops`, optional `ncu` counters |
| `derived`      | per-line stats, per-warp summaries, findings (filled by the packer) |
| `chunks`       | `[{offset, csize, count, seq0}]` |
| `record_size`  | `160` |

## Event record (160 bytes)

| offset | type   | field      | notes |
|-------:|--------|------------|-------|
| 0      | u32    | `seq`      | global event order |
| 4      | u16    | `sm`       | SM id |
| 6      | u16    | `warp`     | warp id, unique within the launch |
| 8      | u32    | `instr`    | index into `instrs` |
| 12     | u8     | `type`     | see below |
| 13     | u8     | `degree`   | derived: bank-conflict degree (shared) or lanes taken (branch) |
| 14     | u8     | `sectors`  | derived: 32 B sectors touched (global) |
| 15     | u8     | `segments` | derived: 128 B segments touched (global) |
| 16     | u32    | `mask`     | active-lane mask |
| 20     | u32    | `cta`      | linear block id |
| 24     | u64    | `base`     | base address for memory events |
| 32     | i32[32]| `offsets`  | per-lane byte offset from `base` |

Event types:

| id | name            |
|---:|-----------------|
| 0  | `GLOBAL_LOAD`   |
| 1  | `GLOBAL_STORE`  |
| 2  | `SHARED_LOAD`   |
| 3  | `SHARED_STORE`  |
| 4  | `BRANCH`        |
| 5  | `BARRIER_ARRIVE`|
| 6  | `BARRIER_RELEASE`|
| 7  | `EXIT`          |

## Timing

Instrumentation perturbs timing, so **event order is real but event time is not**.
`seq` is the replay clock ("event order"). Real run time lives in
`measurements.time_ms` and comes from a separate uninstrumented run.
