/*
 * Copyright 2026 Priyangshu Mukherjee
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * yolf_micro.h — Zero-allocation C99 / C++11 header-only YOLF core
 * for microcontrollers and RTOS edge targets (Arduino, ESP32-S3, STM32).
 *
 * Provides fixed-buffer tiling, targeted zoom crop placement, coordinate
 * mapping, IoU, centrality weighting, and geometry-aware fusion (GNMS)
 * without dynamic memory allocation (no malloc/free).
 */

#ifndef YOLF_MICRO_H
#define YOLF_MICRO_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t x1;
    int32_t y1;
    int32_t x2;
    int32_t y2;
} yolf_rect_t;

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t class_id;
    uint8_t is_global;
    int32_t tile_x1;
    int32_t tile_y1;
    int32_t tile_x2;
    int32_t tile_y2;
} yolf_det_t;

static inline int32_t yolf_min_i32(int32_t a, int32_t b) { return a < b ? a : b; }
static inline int32_t yolf_max_i32(int32_t a, int32_t b) { return a > b ? a : b; }
static inline float yolf_min_f(float a, float b) { return a < b ? a : b; }
static inline float yolf_max_f(float a, float b) { return a > b ? a : b; }

/*
 * Generate a coverage grid of tiles over an image of size (img_w, img_h).
 * Returns the number of tiles written to out_tiles (up to max_tiles).
 */
static inline size_t yolf_generate_grid(
    int32_t img_w,
    int32_t img_h,
    int32_t tile_size,
    float overlap,
    int edge_clipped,
    yolf_rect_t *out_tiles,
    size_t max_tiles
) {
    if (!out_tiles || max_tiles == 0 || img_w <= 0 || img_h <= 0 || tile_size <= 0) {
        return 0;
    }
    if (overlap < 0.0f) overlap = 0.0f;
    if (overlap >= 0.95f) overlap = 0.95f;

    int32_t step = (int32_t)((float)tile_size * (1.0f - overlap));
    if (step < 1) step = 1;

    size_t count = 0;
    int32_t y = 0;
    while (y < img_h && count < max_tiles) {
        int32_t y2 = y + tile_size;
        int32_t y1 = y;
        if (y2 > img_h) {
            y2 = img_h;
            if (!edge_clipped) {
                y1 = yolf_max_i32(0, img_h - tile_size);
            }
        }
        int32_t x = 0;
        while (x < img_w && count < max_tiles) {
            int32_t x2 = x + tile_size;
            int32_t x1 = x;
            if (x2 > img_w) {
                x2 = img_w;
                if (!edge_clipped) {
                    x1 = yolf_max_i32(0, img_w - tile_size);
                }
            }
            out_tiles[count].x1 = x1;
            out_tiles[count].y1 = y1;
            out_tiles[count].x2 = x2;
            out_tiles[count].y2 = y2;
            count++;
            if (x2 >= img_w) break;
            x += step;
        }
        if (y2 >= img_h) break;
        y += step;
    }
    return count;
}

/*
 * Generate targeted zoom crops centered on global-pass prior detections.
 * Returns the number of zoom crops written to out_crops (up to max_zooms).
 */
static inline size_t yolf_generate_zoom_crops(
    const yolf_det_t *priors,
    size_t n_priors,
    int32_t img_w,
    int32_t img_h,
    int32_t zoom_size,
    size_t max_zooms,
    yolf_rect_t *out_crops
) {
    if (!priors || !out_crops || max_zooms == 0 || img_w <= 0 || img_h <= 0 || zoom_size <= 0) {
        return 0;
    }
    int32_t half = zoom_size / 2;
    size_t count = 0;
    for (size_t i = 0; i < n_priors && count < max_zooms; i++) {
        float cx = 0.5f * (priors[i].x1 + priors[i].x2);
        float cy = 0.5f * (priors[i].y1 + priors[i].y2);
        int32_t x1 = (int32_t)cx - half;
        int32_t y1 = (int32_t)cy - half;
        if (x1 < 0) x1 = 0;
        if (y1 < 0) y1 = 0;
        int32_t x2 = x1 + zoom_size;
        int32_t y2 = y1 + zoom_size;
        if (x2 > img_w) {
            x2 = img_w;
            x1 = yolf_max_i32(0, img_w - zoom_size);
        }
        if (y2 > img_h) {
            y2 = img_h;
            y1 = yolf_max_i32(0, img_h - zoom_size);
        }
        out_crops[count].x1 = x1;
        out_crops[count].y1 = y1;
        out_crops[count].x2 = x2;
        out_crops[count].y2 = y2;
        count++;
    }
    return count;
}

/* Map a tile-local detection into full-image coordinates. */
static inline void yolf_map_box_to_global(
    const yolf_det_t *local_det,
    const yolf_rect_t *tile,
    yolf_det_t *out_global
) {
    if (!local_det || !tile || !out_global) return;
    *out_global = *local_det;
    out_global->x1 = local_det->x1 + (float)tile->x1;
    out_global->y1 = local_det->y1 + (float)tile->y1;
    out_global->x2 = local_det->x2 + (float)tile->x1;
    out_global->y2 = local_det->y2 + (float)tile->y1;
    out_global->is_global = 0;
    out_global->tile_x1 = tile->x1;
    out_global->tile_y1 = tile->y1;
    out_global->tile_x2 = tile->x2;
    out_global->tile_y2 = tile->y2;
}

/* Compute Intersection-over-Union (IoU) between two detections. */
static inline float yolf_iou(const yolf_det_t *a, const yolf_det_t *b) {
    float ix1 = yolf_max_f(a->x1, b->x1);
    float iy1 = yolf_max_f(a->y1, b->y1);
    float ix2 = yolf_min_f(a->x2, b->x2);
    float iy2 = yolf_min_f(a->y2, b->y2);
    float iw = yolf_max_f(0.0f, ix2 - ix1);
    float ih = yolf_max_f(0.0f, iy2 - iy1);
    float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    float area_a = yolf_max_f(0.0f, a->x2 - a->x1) * yolf_max_f(0.0f, a->y2 - a->y1);
    float area_b = yolf_max_f(0.0f, b->x2 - b->x1) * yolf_max_f(0.0f, b->y2 - b->y1);
    float uni = area_a + area_b - inter;
    return uni > 0.0f ? (inter / uni) : 0.0f;
}

/* Compute edge-distance centrality weight in [0.1, 1.0] for a tile detection. */
static inline float yolf_centrality_weight(const yolf_det_t *det) {
    if (!det || det->is_global) return 1.0f;
    float tw = (float)(det->tile_x2 - det->tile_x1);
    float th = (float)(det->tile_y2 - det->tile_y1);
    if (tw <= 0.0f || th <= 0.0f) return 1.0f;
    float cx = 0.5f * (det->x1 + det->x2) - (float)det->tile_x1;
    float cy = 0.5f * (det->y1 + det->y2) - (float)det->tile_y1;
    float dx = yolf_min_f(cx, tw - cx) / (0.5f * tw);
    float dy = yolf_min_f(cy, th - cy) / (0.5f * th);
    float w = yolf_min_f(dx, dy);
    if (w < 0.1f) w = 0.1f;
    if (w > 1.0f) w = 1.0f;
    return w;
}

/*
 * Geometry-aware global fusion (GNMS) over a fixed-size detection array.
 * Sorts in-place by weighted score (score * centrality) and writes fused
 * detections into out_dets (up to max_out). Returns fused count.
 */
static inline size_t yolf_gnms_fuse(
    yolf_det_t *dets,
    size_t n_dets,
    float iou_thresh,
    yolf_det_t *out_dets,
    size_t max_out
) {
    if (!dets || !out_dets || n_dets == 0 || max_out == 0) return 0;

    /* Simple insertion sort by weighted score descending (zero heap alloc). */
    for (size_t i = 1; i < n_dets; i++) {
        yolf_det_t key = dets[i];
        float key_w = key.score * yolf_centrality_weight(&key);
        size_t j = i;
        while (j > 0) {
            float prev_w = dets[j - 1].score * yolf_centrality_weight(&dets[j - 1]);
            if (prev_w >= key_w) break;
            dets[j] = dets[j - 1];
            j--;
        }
        dets[j] = key;
    }

    size_t kept = 0;
    for (size_t i = 0; i < n_dets && kept < max_out; i++) {
        int suppressed = 0;
        for (size_t k = 0; k < kept; k++) {
            if (dets[i].class_id == out_dets[k].class_id &&
                yolf_iou(&dets[i], &out_dets[k]) >= iou_thresh) {
                suppressed = 1;
                break;
            }
        }
        if (!suppressed) {
            out_dets[kept++] = dets[i];
        }
    }
    return kept;
}

#ifdef __cplusplus
}
#endif

#endif /* YOLF_MICRO_H */
