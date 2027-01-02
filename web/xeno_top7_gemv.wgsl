// XENO-Top7-3Bit fused GEMV, WebGPU compute shader.
// Weight traffic ~71.9% of BF16, no BF16 materialization in VRAM.
// Two passes, no atomics: pass 1 GEMV + workgroup reduction, pass 2 CSR exception delta.
// The bit logic (load_24bits, decode_bf16_to_f32, delta pass) is mirrored and checked
// bit-exactly by usecases/part3/xeno_top7_gemv_check.c.

struct Params {
    M: u32,
    K: u32,      // multiple of 8
    n_exc: u32,
    _pad: u32,
};

struct ExcItem {
    row: u32,
    col: u32,
    dw_f32: f32, // host precomputed: bf16_to_f32(w_exact) - bf16_to_f32(w_approx)
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> codes3_u32: array<u32>; // 3 B / 8 weights (+1 u32 tail padding)
@group(0) @binding(2) var<storage, read> sm_u32: array<u32>;     // 1 B / weight, packed by 4
@group(0) @binding(3) var<storage, read> top7_lut: array<u32, 8>; // top7[0..6] exponents, top7[7] = 0
@group(0) @binding(4) var<storage, read> x_vec: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(6) var<storage, read> exceptions: array<ExcItem>;
@group(0) @binding(7) var<storage, read> exc_row_ptr: array<u32>; // CSR, size M + 1

var<workgroup> wg_sum: array<f32, 64>;

fn decode_bf16_to_f32(code3: u32, sm_byte: u32) -> f32 {
    let exp8: u32 = top7_lut[code3 & 7u];
    let sign16: u32 = (sm_byte & 0x80u) << 8u;
    let mant7: u32 = sm_byte & 0x7Fu;
    let bf16: u32 = sign16 | (exp8 << 7u) | mant7;
    return bitcast<f32>(bf16 << 16u);
}

// exact unaligned 24-bit read at byte offset byte_idx
fn load_24bits(byte_idx: u32) -> u32 {
    let word_idx: u32 = byte_idx >> 2u;
    if (word_idx >= arrayLength(&codes3_u32)) {
        return 0u;
    }
    let shift: u32 = (byte_idx & 3u) * 8u;
    var val: u32 = codes3_u32[word_idx] >> shift;
    if (shift > 8u && (word_idx + 1u) < arrayLength(&codes3_u32)) {
        val |= codes3_u32[word_idx + 1u] << (32u - shift);
    }
    return val & 0xFFFFFFu;
}

// PASS 1: dispatch (M, 1, 1), 64 threads cooperate over K.
@compute @workgroup_size(64)
fn gemv_top7_3bit(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let row: u32 = wg_id.x;
    if (row >= params.M) { return; }

    let tid: u32 = lid.x;
    var acc: f32 = 0.0;

    // each thread strides by 64 * 8 = 512 weights (coalesced access)
    var c: u32 = tid * 8u;
    let row_base: u32 = row * params.K;
    let sm_len: u32 = arrayLength(&sm_u32);
    let x_len: u32 = arrayLength(&x_vec);

    loop {
        if (c >= params.K) { break; }
        let elem_idx: u32 = row_base + c;
        let byte_idx: u32 = (elem_idx >> 3u) * 3u;
        let p24: u32 = load_24bits(byte_idx);

        let sm_i0: u32 = elem_idx >> 2u;
        var sm_w0: u32 = 0u;
        if (sm_i0 < sm_len) { sm_w0 = sm_u32[sm_i0]; }
        var sm_w1: u32 = 0u;
        if ((sm_i0 + 1u) < sm_len) { sm_w1 = sm_u32[sm_i0 + 1u]; }

        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            if (c + k < params.K && c + k < x_len) {
                let code3: u32 = (p24 >> (3u * k)) & 7u;
                let sm_b: u32 = (sm_w0 >> (8u * k)) & 0xFFu;
                acc = fma(decode_bf16_to_f32(code3, sm_b), x_vec[c + k], acc);
            }
        }
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            if (c + 4u + k < params.K && c + 4u + k < x_len) {
                let code3: u32 = (p24 >> (3u * (k + 4u))) & 7u;
                let sm_b: u32 = (sm_w1 >> (8u * k)) & 0xFFu;
                acc = fma(decode_bf16_to_f32(code3, sm_b), x_vec[c + 4u + k], acc);
            }
        }

        c = c + 512u; // 64 threads * 8 weights
    }

    wg_sum[tid] = acc;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        y_out[row] = wg_sum[0u];
    }
}

// PASS 2: exact exception patch, one invocation per row, CSR offsets (no atomics, no races).
@compute @workgroup_size(64)
fn patch_exceptions_csr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row: u32 = gid.x;
    if (row >= params.M) { return; }

    let start: u32 = exc_row_ptr[row];
    let end: u32 = exc_row_ptr[row + 1u];
    var corr: f32 = 0.0;
    for (var e: u32 = start; e < end; e = e + 1u) {
        let ex = exceptions[e];
        corr = fma(ex.dw_f32, x_vec[ex.col], corr);
    }
    y_out[row] = y_out[row] + corr;
}
