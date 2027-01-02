// xeno_decode.js - dependency-free XENO v7 BF16 block decoder (mirror of xeno_v7_dec_blk).
// Progressive tiers: 'T0' exponents-only preview (skips exceptions), 'T1' skip exceptions, 'T2' bit-exact.
export const BLK = 16384;
const HDR_BYTES = 28;
const MIN_BLK_BYTES = HDR_BYTES + BLK / 2 + BLK; // 28 + 8192 + 16384 = 24604

function assertTier(tier) {
  if (tier !== 'T0' && tier !== 'T1' && tier !== 'T2') {
    throw new RangeError(`xeno_decode: invalid tier '${String(tier)}' (expected 'T0', 'T1', or 'T2')`);
  }
}

export function decodeBlock(u8, o, out, wStart, count, tier = 'T2') {
  assertTier(tier);
  if (!(u8 instanceof Uint8Array)) throw new TypeError('xeno_decode: u8 must be a Uint8Array');
  if (!(out instanceof Uint32Array)) throw new TypeError('xeno_decode: out must be a Uint32Array');
  if (!Number.isSafeInteger(o) || o < 0) throw new RangeError('xeno_decode: invalid block offset');
  if (!Number.isSafeInteger(count) || count < 0 || count > BLK) {
    throw new RangeError(`xeno_decode: invalid block count ${count}`);
  }
  if (!Number.isSafeInteger(wStart) || wStart < 0 || wStart + count > out.length) {
    throw new RangeError('xeno_decode: output buffer too small');
  }
  if (o + MIN_BLK_BYTES > u8.length) {
    throw new RangeError('xeno_decode: truncated XV7 block');
  }

  // Local per-call LUT keeps decodeBlock reentrant across interleaved calls.
  const EXP = new Uint32Array(16);
  // header: 16 lut bytes, nExc u32, excOff u32, totalBytes u32 = 28 bytes, then nibbles, then mantissas
  const nib = o + HDR_BYTES, sm = nib + BLK / 2;
  for (let c = 0; c < 16; c++) EXP[c] = c < 15 ? (u8[o + c] << 23) >>> 0 : 0; // BF16 exp -> F32 bits 30..23
  const nExc = (u8[o + 16] | (u8[o + 17] << 8) | (u8[o + 18] << 16) | (u8[o + 19] << 24)) >>> 0;
  const excOff = (u8[o + 20] | (u8[o + 21] << 8) | (u8[o + 22] << 16) | (u8[o + 23] << 24)) >>> 0;

  if (nExc > BLK) {
    throw new RangeError(`xeno_decode: invalid exception count ${nExc} (> ${BLK})`);
  }
  if (nExc > 0) {
    if (excOff < MIN_BLK_BYTES) {
      throw new RangeError(`xeno_decode: invalid exception offset ${excOff}`);
    }
    const e0 = o + excOff;
    const eEnd = e0 + nExc * 3;
    if (!Number.isSafeInteger(eEnd) || eEnd > u8.length) {
      throw new RangeError('xeno_decode: exception table out of bounds');
    }
  }

  // one 16-byte nibble byte covers 32 weights: low nibble = elem r, high = elem r+16.
  // write F32 bits straight into the u32 view: no float conversion per element.
  let i = 0, g = 0;
  for (; i + 32 <= count; i += 32, g++) {
    const nb = nib + (g << 4), mb = sm + i, w = wStart + i;
    for (let r = 0; r < 16; r++) {
      const byte = u8[nb + r];
      const ml = u8[mb + r], mh = u8[mb + r + 16];
      out[w + r] = (EXP[byte & 15] | ((ml & 0x80) << 24) | ((ml & 0x7f) << 16)) >>> 0;
      out[w + r + 16] = (EXP[byte >> 4] | ((mh & 0x80) << 24) | ((mh & 0x7f) << 16)) >>> 0;
    }
  }
  if (i < count) { // tail of the last block
    const nb = nib + (g << 4), mb = sm + i;
    const lim = count - i < 16 ? count - i : 16;
    for (let r = 0; r < lim; r++) {
      const byte = u8[nb + r];
      const ml = u8[mb + r];
      out[wStart + i + r] = (EXP[byte & 15] | ((ml & 0x80) << 24) | ((ml & 0x7f) << 16)) >>> 0;
      const j = r + 16;
      if (j < count - i) {
        const mh = u8[mb + j];
        out[wStart + i + j] = (EXP[byte >> 4] | ((mh & 0x80) << 24) | ((mh & 0x7f) << 16)) >>> 0;
      }
    }
  }
  if (nExc > 0 && tier === 'T2') {
    const e0 = o + excOff;
    for (let k = 0; k < nExc; k++) {
      const e = e0 + k * 3;
      const idx = u8[e] | (u8[e + 1] << 8);
      if (idx >= BLK) {
        throw new RangeError(`xeno_decode: exception index ${idx} out of block bounds`);
      }
      if (idx >= count) continue; // pad tail of last block
      const me = u8[sm + idx];
      out[wStart + idx] = (((me & 0x80) << 24) | (u8[e + 2] << 23) | ((me & 0x7f) << 16)) >>> 0;
    }
  }
}

// out (optional Float32Array) lets a caller reuse the buffer across decodes (no GC).
export function decodeXV7(buffer, tier = 'T2', out = null) {
  assertTier(tier);
  const isBuf = buffer instanceof ArrayBuffer ||
    (typeof SharedArrayBuffer !== 'undefined' && buffer instanceof SharedArrayBuffer);
  if (!isBuf) throw new TypeError('xeno_decode: buffer must be an ArrayBuffer');
  if (buffer.byteLength < 20) {
    throw new RangeError('xeno_decode: truncated XV7 header (< 20 bytes)');
  }
  const v = new DataView(buffer);
  if (v.getUint8(0) !== 0x58 || v.getUint8(1) !== 0x56 || v.getUint8(2) !== 0x37 || v.getUint8(3) !== 0x21)
    throw new Error('xeno_decode: not an XV7 container (magic XV7!)');
  const nWeightsBig = v.getBigUint64(8, true);
  if (nWeightsBig > 0x7FFFFFFFn) {
    throw new RangeError('xeno_decode: nWeights exceeds safe Float32Array limit');
  }
  const nWeights = Number(nWeightsBig);
  const nBlk = v.getUint32(16, true);
  const expectedBlk = Math.ceil(nWeights / BLK);
  if (nBlk !== expectedBlk) {
    throw new RangeError(`xeno_decode: nBlk mismatch (got ${nBlk}, expected ${expectedBlk})`);
  }
  const data0 = 20 + nBlk * 8;
  if (!Number.isSafeInteger(data0) || data0 > buffer.byteLength) {
    throw new RangeError('xeno_decode: truncated XV7 block offset table');
  }
  if (out !== null && (!(out instanceof Float32Array) || out.length < nWeights)) {
    throw new RangeError(`xeno_decode: out buffer too small (need >= ${nWeights} floats)`);
  }
  const u8 = new Uint8Array(buffer);
  const maxRel = BigInt(buffer.byteLength - data0);
  const f32 = out || new Float32Array(nWeights);
  const u32 = new Uint32Array(f32.buffer, f32.byteOffset, nWeights);
  for (let b = 0; b < nBlk; b++) {
    const offBig = v.getBigUint64(20 + b * 8, true);
    if (offBig > maxRel) {
      throw new RangeError(`xeno_decode: block ${b} offset ${offBig} out of bounds`);
    }
    const blkOff = data0 + Number(offBig);
    if (blkOff + MIN_BLK_BYTES > buffer.byteLength) {
      throw new RangeError(`xeno_decode: block ${b} truncated`);
    }
    const count = Math.min(BLK, nWeights - b * BLK);
    decodeBlock(u8, blkOff, u32, b * BLK, count, tier);
  }
  return f32;
}
