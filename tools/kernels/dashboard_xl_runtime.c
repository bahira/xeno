/*
 * dashboard_xl_runtime.c — Bit-for-bit C99 mirror of tools/kernels/dashboard_xl.xl.
 *
 * Build (Windows / MinGW):
 *   gcc -O3 -Wall -Wextra -Werror -shared tools/kernels/dashboard_xl_runtime.c \
 *       -o tools/kernels/dashboard_xl.dll
 *
 * Build (Linux):
 *   cc -O3 -fPIC -Wall -Wextra -Werror -shared tools/kernels/dashboard_xl_runtime.c \
 *       -o tools/kernels/libdashboard_xl.so
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define XL_API __declspec(dllexport)
#else
#define XL_API __attribute__((visibility("default")))
#endif

#define XL_HEATMAP_KB_WEIGHT 0.125f

XL_API float xl_scope_dsp(
    const float *samples,
    size_t n,
    float alpha,
    float *ema_out,
    float *vel_out
) {
    if (n == 0 || samples == NULL) {
        return 0.0f;
    }
    const float one_minus = 1.0f - alpha;
    float prev_ema = samples[0];
    float prev_s = samples[0];
    float peak_vel = 0.0f;

    if (ema_out != NULL) {
        ema_out[0] = prev_ema;
    }
    if (vel_out != NULL) {
        vel_out[0] = 0.0f;
    }

    for (size_t i = 1; i < n; ++i) {
        const float s = samples[i];
        const float term_a = alpha * s;
        const float term_b = one_minus * prev_ema;
        const float ema = term_a + term_b;
        const float dv = s - prev_s;
        const float abs_dv = (dv < 0.0f) ? -dv : dv;

        if (ema_out != NULL) {
            ema_out[i] = ema;
        }
        if (vel_out != NULL) {
            vel_out[i] = dv;
        }
        if (abs_dv > peak_vel) {
            peak_vel = abs_dv;
        }
        prev_ema = ema;
        prev_s = s;
    }
    return peak_vel;
}

XL_API uint32_t xl_heatmap_rank(
    const uint32_t *counts,
    const float *bytes_kb,
    size_t n,
    float anomaly_sigma,
    float *scores_out,
    float *weights_out,
    uint8_t *anomaly_flags_out
) {
    if (n == 0 || counts == NULL || bytes_kb == NULL || scores_out == NULL) {
        return 0u;
    }

    float max_score = 0.0f;
    float sum_score = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float kb_term = bytes_kb[i] * XL_HEATMAP_KB_WEIGHT;
        const float s = (float)counts[i] + kb_term;
        scores_out[i] = s;
        if (s > max_score) {
            max_score = s;
        }
        sum_score = sum_score + s;
    }

    const float fn = (float)n;
    const float mean = sum_score / fn;
    float var_sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float s = scores_out[i];
        if (weights_out != NULL) {
            weights_out[i] = (max_score > 0.0f) ? (s / max_score) : 0.0f;
        }
        const float diff = s - mean;
        const float sq = diff * diff;
        var_sum = var_sum + sq;
    }

    const float variance = var_sum / fn;
    const float sigma_sq = anomaly_sigma * anomaly_sigma;
    const float thresh_sq = sigma_sq * variance;
    uint32_t anomaly_count = 0u;

    for (size_t i = 0; i < n; ++i) {
        const float diff = scores_out[i] - mean;
        const float diff_sq = diff * diff;
        const uint8_t is_anom =
            (variance > 0.0f && diff > 0.0f && diff_sq > thresh_sq) ? 1u : 0u;
        if (anomaly_flags_out != NULL) {
            anomaly_flags_out[i] = is_anom;
        }
        anomaly_count += (uint32_t)is_anom;
    }
    return anomaly_count;
}

XL_API uint32_t xl_layout_cull(
    const float *item_starts,
    const float *item_ends,
    size_t n,
    float view_start,
    float view_end,
    uint8_t *visible_out,
    uint32_t *visible_indices_out
) {
    if (n == 0 || item_starts == NULL || item_ends == NULL) {
        return 0u;
    }

    float vlo = view_start;
    float vhi = view_end;
    if (vhi < vlo) {
        vlo = view_end;
        vhi = view_start;
    }

    uint32_t vis_count = 0u;
    for (size_t i = 0; i < n; ++i) {
        float lo = item_starts[i];
        float hi = item_ends[i];
        if (hi < lo) {
            const float tmp = lo;
            lo = hi;
            hi = tmp;
        }
        if (hi >= vlo && lo <= vhi) {
            if (visible_out != NULL) {
                visible_out[i] = 1u;
            }
            if (visible_indices_out != NULL) {
                visible_indices_out[vis_count] = (uint32_t)i;
            }
            vis_count += 1u;
        } else {
            if (visible_out != NULL) {
                visible_out[i] = 0u;
            }
        }
    }
    return vis_count;
}

XL_API int32_t xl_xvm_pick_victim(
    const float *ages,
    const float *raw_kb,
    const uint32_t *hits,
    const uint8_t *pinned,
    size_t n,
    float *scores_out
) {
    if (n == 0 || ages == NULL || raw_kb == NULL || hits == NULL) {
        return -1;
    }

    int32_t best_idx = -1;
    float best_score = -1.0f;

    for (size_t i = 0; i < n; ++i) {
        const float denom = (float)(hits[i] + 1u);
        const float numer = ages[i] * raw_kb[i];
        const float score = numer / denom;
        if (scores_out != NULL) {
            scores_out[i] = score;
        }
        const uint8_t is_pinned = (pinned != NULL) ? pinned[i] : 0u;
        if (is_pinned == 0u) {
            if (best_idx < 0 || score > best_score) {
                best_score = score;
                best_idx = (int32_t)i;
            }
        }
    }
    return best_idx;
}
