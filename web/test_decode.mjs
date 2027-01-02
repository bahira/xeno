// Node test: JS decoder vs committed XV7 fixtures + negative bounds/WGSL regression checks.
// Works cross-platform (no hardcoded Windows .exe requirement).
import assert from 'assert';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { BLK, decodeBlock, decodeXV7 } from './xeno_decode.js';

const here = path.dirname(fileURLToPath(import.meta.url));

function loadAB(name) {
  const b = fs.readFileSync(path.join(here, name));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

function bf16ToF32(buf) {
  const n = buf.byteLength >> 1;
  const raw = new Uint16Array(buf, 0, n);
  const u32 = new Uint32Array(n);
  for (let i = 0; i < n; i++) u32[i] = raw[i] << 16;
  return new Float32Array(u32.buffer);
}

function cos(a, b) {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / Math.sqrt(na * nb);
}

// 1. Committed points.xv7 vs points.bf16 (393216 weights, 24 blocks, 26 exceptions)
const rawPoints = loadAB('points.bf16');
const pointsAB = loadAB('points.xv7');
const conv = bf16ToF32(rawPoints);
const t2 = decodeXV7(pointsAB, 'T2');
const t1 = decodeXV7(pointsAB, 'T1');
const t0 = decodeXV7(pointsAB, 'T0');
assert.strictEqual(t2.length, conv.length);
for (let i = 0; i < conv.length; i++) {
  assert.strictEqual(t2[i], conv[i], `points.xv7 T2 mismatch at ${i}`);
}
let pointsT1Diff = 0;
for (let i = 0; i < conv.length; i++) if (t1[i] !== t2[i]) pointsT1Diff++;
assert.ok(pointsT1Diff > 0, 'T1 must differ from T2 when nExc > 0 (points.xv7)');
assert.ok(cos(t1, conv) > 0.999, `T1 cosine too low: ${cos(t1, conv)}`);
assert.ok(t0.every(Number.isFinite), 'T0 must be finite everywhere');
console.log(`points.xv7: T2 bit-exact, T1 diffs=${pointsT1Diff}, T1 cos=${cos(t1, conv).toFixed(6)}, T0 finite=true`);

// 2. Committed fixture.xv7 (32768 weights, 2 blocks, 5469 exceptions)
const fixAB = loadAB('fixture.xv7');
const fixT2 = decodeXV7(fixAB, 'T2');
const fixT1 = decodeXV7(fixAB, 'T1');
let fixDiff = 0;
for (let i = 0; i < fixT2.length; i++) if (fixT1[i] !== fixT2[i]) fixDiff++;
assert.ok(fixDiff > 0, 'fixture.xv7 T1 must differ from T2 when exceptions exist');
// Reused output buffer exact match
const reuse = new Float32Array(fixT2.length);
decodeXV7(fixAB, 'T2', reuse);
for (let i = 0; i < fixT2.length; i++) assert.strictEqual(reuse[i], fixT2[i]);
console.log(`fixture.xv7: T1 vs T2 diffs=${fixDiff}, reuse exact=true`);

// 3. Negative regression checks (IM030)
assert.throws(() => decodeXV7(new ArrayBuffer(8), 'T2'), RangeError, 'truncated header');
assert.throws(() => decodeXV7(new ArrayBuffer(20), 'T2'), Error, 'bad magic');
assert.throws(() => decodeXV7(fixAB, 'T9'), RangeError, 'invalid tier');
assert.throws(() => decodeXV7(fixAB, 'T2', new Float32Array(1)), RangeError, 'out too small');

// Forged nExc = 0x80000001 (signed overflow trap)
{
  const bad = fixAB.slice(0);
  const v = new DataView(bad);
  const off0 = 20 + v.getUint32(16, true) * 8 + Number(v.getBigUint64(20, true));
  v.setUint32(off0 + 16, 0x80000001, true);
  assert.throws(() => decodeXV7(bad, 'T2'), RangeError, 'forged nExc=0x80000001 (T2)');
  assert.throws(() => decodeXV7(bad, 'T1'), RangeError, 'forged nExc=0x80000001 (T1)');
}

// Forged exception idx = 65535
{
  const bad = fixAB.slice(0);
  const v = new DataView(bad);
  const off0 = 20 + v.getUint32(16, true) * 8 + Number(v.getBigUint64(20, true));
  const excOff = v.getUint32(off0 + 20, true);
  v.setUint16(off0 + excOff, 65535, true);
  assert.throws(() => decodeXV7(bad, 'T2'), RangeError, 'forged exception idx=65535');
}

// Forged offAt = 1e12
{
  const bad = fixAB.slice(0);
  const v = new DataView(bad);
  v.setBigUint64(20, 1000000000000n, true);
  assert.throws(() => decodeXV7(bad, 'T2'), RangeError, 'forged offAt=1e12');
}

// Forged excOff < MIN_BLK_BYTES and excOff past EOF
{
  const bad1 = fixAB.slice(0);
  const v1 = new DataView(bad1);
  const off0 = 20 + v1.getUint32(16, true) * 8 + Number(v1.getBigUint64(20, true));
  v1.setUint32(off0 + 20, 128, true);
  assert.throws(() => decodeXV7(bad1, 'T2'), RangeError, 'forged excOff < MIN_BLK_BYTES');

  const bad2 = fixAB.slice(0);
  const v2 = new DataView(bad2);
  v2.setUint32(off0 + 20, 0x01000000, true);
  assert.throws(() => decodeXV7(bad2, 'T2'), RangeError, 'forged excOff past EOF');
}

// Forged nBlk mismatch & truncated block body
{
  const bad1 = fixAB.slice(0);
  new DataView(bad1).setUint32(16, 3, true);
  assert.throws(() => decodeXV7(bad1, 'T2'), RangeError, 'forged nBlk mismatch');
  assert.throws(() => decodeXV7(fixAB.slice(0, 100), 'T2'), RangeError, 'truncated block body');
}

// Direct decodeBlock bounds checks
{
  const u8 = new Uint8Array(fixAB);
  const out = new Uint32Array(16);
  assert.throws(() => decodeBlock(u8, 36, out, 0, BLK, 'T2'), RangeError, 'decodeBlock out too small');
  assert.throws(() => decodeBlock(u8, u8.length - 10, new Uint32Array(BLK), 0, BLK, 'T2'), RangeError, 'decodeBlock truncated');
}

// 4. Static checks on WGSL shaders (IM058) — naga/tint runtime unverified if absent
const xenoWgsl = fs.readFileSync(path.join(here, 'xeno.wgsl'), 'utf8');
assert.ok(!xenoWgsl.includes('65536u * 65536u'), 'xeno.wgsl must not contain 65536u * 65536u overflow');
assert.ok(xenoWgsl.includes('if (hi != 0u)'), 'xeno.wgsl must reject hi != 0u offsets');
assert.ok(xenoWgsl.includes('if (i0 < BLK') && xenoWgsl.includes('if (i1 < BLK'), 'xeno.wgsl excScatter must guard i0/i1 < BLK');
assert.ok(xenoWgsl.includes('gid.y + (gid.x / 8192u)'), 'xeno.wgsl must support 2D dispatch');
const top7Wgsl = fs.readFileSync(path.join(here, 'xeno_top7_gemv.wgsl'), 'utf8');
assert.ok(top7Wgsl.includes('arrayLength(&codes3_u32)'), 'xeno_top7_gemv.wgsl must guard codes3_u32');
assert.ok(top7Wgsl.includes('c + k < params.K') && top7Wgsl.includes('c + 4u + k < params.K'), 'xeno_top7_gemv.wgsl must guard K tail');

console.log('XenoLoader JS decode + IM030/IM058 regression checks: PASS');
