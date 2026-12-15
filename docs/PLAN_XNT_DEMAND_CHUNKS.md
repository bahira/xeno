# PLAN - on-demand chunks in `.xnt` ("token mining")

Date: 2026-12-15. Status: design + CI microbench, nothing merged into the loader yet.

Goal: generate a token while touching only the chunks that token needs, under a
fixed RAM budget, bit-exactly - a 35B-A3B should mint tokens on a 16 GiB box by
paying for its 3B active path, not its 35B of weights.

## What already exists

| Piece | Where |
|---|---|
| XNT1 container: per-shard JSON header, one entry per whole tensor | `qwen4_xnt.py`, `docs/XNT_FORMAT.md` |
| mmap streaming loader (zero disk unpacking) | `qwen4_xnt.iter_xnt_tensors` |
| row-chunked decode+matmul from compressed memory | `xeno_v3_linear_fwd_rows`, `XenoInfLinear._forward_chunked` |
| out-of-core index | `XPv4Mmap` |
| attach path that swaps Linears for compressed ones | `attach_xnt_model` |
| codec granularity: 16 384-element blocks, `native.decompress_to_uint16(payload, offsets, n)` decodes a whole prefix | `core/bf16/xeno_bf16_v3.c`, `xeno_py/native.py` |

Missing for true demand paging: a **chunk directory** (random access inside a
tensor) and a **cache/prefetch layer** with a policy.

## Format: XNT2, additive only

**2026-12-15 update - measured, no format change needed for reading.** The
codec stores one 64-bit offset per block right after the payload
(`offsets` = `ceil(n/BLK)` entries, no sentinel; the last block ends at
`payload_len`), and every entry already carries `offset`, `payload_len` and
`stored_len`. So rows `[a:b)` map to blocks by arithmetic
(`b0 = a*cols // BLK`, `b1 = ceil(b*cols / BLK)`) and can be decoded today:
`qwen4_xnt.iter_xnt_rows` does exactly that, verified bit-exact against the
full decode (`tests/test_xnt_rows.py`, ranges aligned and unaligned).

One hard requirement found by experiment: the offset slice must be **copied,
rebased to 0 and aligned** before the call - passing `mmap[b0*8:]` straight to
the codec faults with an access violation (aligned 64-bit loads). The helper
does this.

A header `chunk_dir` (below) would only buy a precomputed row->block map; keep
it for a future XNT2 if per-chunk hashes or sparse layouts are ever wanted.


`docs/XNT_FORMAT.md` already allows additive header fields without a magic bump,
but a per-entry chunk table changes what a reader must understand, so bump to
`XNT2` and keep the reader accepting `XNT1` (whole-tensor entries).

Per BF16 entry add:

```json
"chunk_rows": 128,
"chunk_dir": [[0, 0, 0], [128, 7, 114688], ...]   // [row_start, block_start, byte_off]
```

Alignment rule (hard): `chunk_rows * cols` must be a multiple of 16384, the
codec block size. For Qwen `cols=896`: `gcd(16384, 896) = 128`, so
`chunk_rows` must be a multiple of **128** (128 rows = 7 blocks). The writer
asserts this; the reader rejects a misaligned chunk table.

Non-BF16 entries stay whole-tensor (`method: raw`).

## Cache: two tiers, not one LRU

The trace of a token is sequential over layers, so a single LRU thrashes
(classic cyclic-reuse failure - measured below). The design:

1. **Pinned**: `embed_tokens` and `lm_head` never evict.
2. **Stage ring**: dense per-layer tensors in a ring of `S` stages; stage `i+1`
   is decoded while stage `i` computes (double buffering, pinned memory on GPU).
3. **Expert LRU**: MoE expert tensors on their own LRU, sized in experts, fed by
   real routing. Routing is skewed, so a small cache captures most touches.
4. **Prefetch must be eviction-aware**: a speculative decode that evicts a
   still-needed chunk is a net loss (measured: prefetch without it raised bytes
   decoded by 70% on the synthetic trace).

## I/O fast paths

- mmap + `MADV_WILLNEED` on the next chunk range (Linux), `MAP_POPULATE` for
  small shards.
- Page-align chunks so a chunk decode touches whole pages.
- NVMe-direct: `O_DIRECT` + `io_uring` reads into a pinned ring (ROADMAP #32).
- GPU: pinned staging + `cudaMemcpyAsync` on a second stream (ROADMAP #1), the
  T4 notebook section 4 measures the pinned-vs-pageable ceiling.

## Metric that matters

`bytes_decoded / token` at a fixed RAM budget, plus expert hit rate and
tokens/s. Acceptance: bit-exact logits and KV vs the resident loader, and
`bytes/token` below the active-parameter size for a 35B-A3B on a 16 GiB budget.

## CI experiment (runs in seconds, CPU only)

`benchmarks/bench_xnt_demand_chunks.py --quick` builds a synthetic MoE
transformer, packs it into a real XNT1 shard with the real codec, replays 8
tokens under 5 policies, checks every tensor bit-exact and the accounting, and
prints:

Measured 2026-12-15, Haswell 2 cores, `OMP_NUM_THREADS=1` (indicative, noisy
wall times; bytes decoded and hit rates are deterministic):

```
one stage = 0.098 MB, one expert tensor = 8.2 KB
shard=0.99 MB  resident=0.46 MB  layers=4 experts=4 top_k=2 tokens=8 requests=272
resident (all)            :    95.4 ms  hit= 81.6%  decoded=  0.46 MB (0.057 MB/token)
lru 1-slot                :   480.0 ms  hit= 10.3%  decoded=  2.05 MB (0.256 MB/token)
ring 2                    :   547.0 ms  hit= 10.3%  decoded=  2.05 MB (0.256 MB/token)
ring 2 + E-half           :  1938.7 ms  hit= 26.5%  decoded=  1.69 MB (0.211 MB/token)
ring 2 + E-half + prefetch:  1486.5 ms  hit= 20.2%  decoded=  3.51 MB (0.438 MB/token)
expert LRU cap= 1/4: hit  32.8% over 4000 touches
expert LRU cap= 2/4: hit  60.2% over 4000 touches
expert LRU cap= 4/4: hit  99.9% over 4000 touches
```

Reading: when everything fits, resident wins - demand paging only pays when the
working set exceeds the budget. A plain LRU is the wrong policy for a
layer-sequential trace (4.4x the model re-decoded). The expert tier is where
the skew pays (60% at half capacity, 99.9% when all experts fit). Prefetch cuts
wall time but pollutes without eviction awareness.

## Milestones

| # | Milestone | Gate |
|---|---|---|
| M0 | plan + CI microbench + real-model validations (done) | CI green |
| M1 | `XntShardWriter` emits `chunk_dir` (XNT2), reader decodes rows `[a:b)` | round-trip bit-exact, misaligned table rejected |
| M2 | `DemandChunkCache` over real shards, integrated in `attach_xnt_model` | bit-exact logits vs `load_xnt_into_model` |
| M3 | expert tier fed by real Qwen4-35B-A3B routing | hit rate and bytes/token on a real trace |
| M4 | pinned double buffer + GPU prefetch | T4 notebook section 4 |

## Risks

- Header growth: one tuple per 128 rows; for a 35B checkpoint this is MiB-scale
  JSON - mitigate with a binary chunk table (fixed-width records) in the body.
- The codec decodes whole blocks: a chunk must be block-aligned (above), so the
  smallest useful chunk for `cols=896` is 128 rows.
- `verify=True` hashes whole tensors; per-chunk SHA-256 needs its own field.
- Prefetch on 2 cores can steal cycles from compute; gate it on `nproc`.
