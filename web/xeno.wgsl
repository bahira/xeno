// xeno.wgsl — WebGPU compute decoder for XENO v7 BF16 (mirror of xeno_v7_dec_blk).
// src: u32 words of the XV7 payload with the 20-byte container header stripped:
//      words [0, 2*nBlocks) = offset table as (lo,hi) u32 pairs, then raw block bytes.
// dst: u32 words, 2 bf16 weights each; block b at words [b*8192, (b+1)*8192).
// Dispatch: supports both 1D (nBlocks * 32, 1, 1) and 2D (32, nBlocks, 1) to stay
//           under the 65535 workgroup-per-dimension WebGPU limit when nBlocks >= 2048.
// Three kernels, barrier between each:
//   A decodeMain : 1 thread = 1 output word. 32 workgroups(256) per block. Code-15
//                  lanes get exp=0 placeholder (encoder guarantees an exception entry).
//   B excScatter : 1 thread = 1 exception pair. Writes each exception's bf16 to
//                  excVal[element] and marks hasExc[element] (bounds-checked against
//                  src byte length and BLK).
//   C excMerge   : 1 thread = 1 output word. If hasExc for e0/e1, overwrite that lane
//                  from excVal. Single writer per word -> no race anywhere.

const BLK: u32 = 16384u;
const HDR: u32 = 28u;
const SM: u32 = HDR + BLK / 2u; // 8220
const MIN_BLK_BYTES: u32 = SM + BLK; // 24604
const INVALID_OFF: u32 = 0xFFFFFFFFu;

struct Cfg { nBlocks: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read>        src    : array<u32>;
@group(0) @binding(1) var<storage, read_write>  dst    : array<u32>;
@group(0) @binding(2) var<storage, read_write>  excVal : array<u32>;     // per element, bf16 bits
@group(0) @binding(3) var<storage, read_write>  hasExc : array<u32>;     // 1 per element, written by unique threads
@group(0) @binding(4) var<uniform>              cfg    : Cfg;

fn srcBytesLen() -> u32 {
    let words = arrayLength(&src);
    if (words > 0x3FFFFFFFu) { return 0xFFFFFFFCu; }
    return words * 4u;
}

fn byte(addr: u32) -> u32 { // addr: byte offset in the stripped buffer (u32 LE view)
    let w = addr >> 2u;
    if (w >= arrayLength(&src)) { return 0u; }
    return (src[w] >> ((addr & 3u) * 8u)) & 0xFFu;
}

fn blockBase(b: u32) -> u32 { // strictly checked u32 offset (blob must fit in < 4 GiB)
    let srcWords = arrayLength(&src);
    if (b >= cfg.nBlocks || cfg.nBlocks > (0x3FFFFFFFu / 2u)) { return INVALID_OFF; }
    let tblWords = cfg.nBlocks * 2u;
    if (tblWords > srcWords || (b * 2u + 1u) >= srcWords) { return INVALID_OFF; }
    let lo = src[b * 2u];
    let hi = src[b * 2u + 1u];
    if (hi != 0u) { return INVALID_OFF; }
    let tblBytes = tblWords * 4u;
    if (lo > (0xFFFFFFFEu - tblBytes)) { return INVALID_OFF; }
    let base = tblBytes + lo;
    let srcBytes = srcBytesLen();
    if (base > srcBytes || (srcBytes - base) < MIN_BLK_BYTES) { return INVALID_OFF; }
    return base;
}

fn u32at(addr: u32) -> u32 {
    return byte(addr) | (byte(addr + 1u) << 8u) | (byte(addr + 2u) << 16u) | (byte(addr + 3u) << 24u);
}

fn bf16from(exp: u32, smByte: u32) -> u32 {
    return ((smByte & 0x80u) << 8u) | (exp << 7u) | (smByte & 0x7Fu);
}

@compute @workgroup_size(256)
fn decodeMain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.y + (gid.x / 8192u);
    if (block >= cfg.nBlocks) { return; }
    let inBlk = gid.x % 8192u;              // output word index in block
    let base = blockBase(block);
    if (base == INVALID_OFF) { return; }
    let dstIdx = block * 8192u + inBlk;
    if (dstIdx >= arrayLength(&dst)) { return; }
    var acc = 0u;
    for (var j: u32 = 0u; j < 2u; j = j + 1u) {
        let e = inBlk * 2u + j;             // element index in block
        let nb = byte(base + HDR + (e >> 5u) * 16u + (e & 15u));
        let code = select(nb & 15u, nb >> 4u, (e & 31u) >= 16u);
        let exp = select(byte(base + code), 0u, code >= 15u);
        let sm = byte(base + SM + e);
        acc = acc | (bf16from(exp, sm) << (16u * j));
    }
    dst[dstIdx] = acc;
}

@compute @workgroup_size(256)
fn excScatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.y + (gid.x / 8192u);
    if (block >= cfg.nBlocks) { return; }
    let k = gid.x % 8192u;                  // pair index candidate; 8192 >= max pairs
    let base = blockBase(block);
    if (base == INVALID_OFF) { return; }
    let srcBytes = srcBytesLen();
    let nExc = u32at(base + 16u);
    if (nExc == 0u || nExc > BLK || k * 2u >= nExc) { return; }
    let excOff = u32at(base + 20u);
    if (excOff < MIN_BLK_BYTES || excOff > (srcBytes - base)) { return; }
    let eBase = base + excOff;
    let avail = srcBytes - eBase;
    let pairOff = k * 6u;
    if (pairOff > avail || (avail - pairOff) < 3u) { return; }
    let elemBase = block * BLK;
    let excCap = min(arrayLength(&excVal), arrayLength(&hasExc));
    let a = eBase + pairOff;
    let i0 = byte(a) | (byte(a + 1u) << 8u);
    if (i0 < BLK && (elemBase + i0) < excCap) {
        excVal[elemBase + i0] = bf16from(byte(a + 2u), byte(base + SM + i0));
        hasExc[elemBase + i0] = 1u;
    }
    if (k * 2u + 1u < nExc && (avail - pairOff) >= 6u) {
        let c = a + 3u;
        let i1 = byte(c) | (byte(c + 1u) << 8u);
        if (i1 < BLK && (elemBase + i1) < excCap) {
            excVal[elemBase + i1] = bf16from(byte(c + 2u), byte(base + SM + i1));
            hasExc[elemBase + i1] = 1u;
        }
    }
}

@compute @workgroup_size(256)
fn excMerge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.y + (gid.x / 8192u);
    if (block >= cfg.nBlocks) { return; }
    let inBlk = gid.x % 8192u;
    let w = block * 8192u + inBlk;
    if (w >= arrayLength(&dst)) { return; }
    let e0 = inBlk * 2u;
    let elemBase = block * BLK;
    let excCap = min(arrayLength(&excVal), arrayLength(&hasExc));
    var acc = dst[w];
    if ((elemBase + e0) < excCap && hasExc[elemBase + e0] != 0u) {
        acc = (acc & 0xFFFF0000u) | excVal[elemBase + e0];      // e0 = low half
    }
    if ((elemBase + e0 + 1u) < excCap && hasExc[elemBase + e0 + 1u] != 0u) {
        acc = (acc & 0xFFFFu) | (excVal[elemBase + e0 + 1u] << 16u);
    }
    dst[w] = acc;
}
