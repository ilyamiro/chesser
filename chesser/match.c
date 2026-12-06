/* Nearest-position search over a game index shard (see native/src/bin/chesser-indexer.rs).
 *
 * Two search kernels:
 *   1. top_matches_svd (used when R > 24):
 *      Factors the R cost tables into D (= 12 or 16) SVD basis tables quantized
 *      to 0..127 (2-square u8 SIMD accumulation -> uint16 -> uint8 via mulhi+packus).
 *      Eligible positions (>= min_pieces) are compacted into L1-resident pairs
 *      P_pair[D/2][groups][32] and scored against all R regions in 4-region x
 *      16-position blocks using spill-free AVX2 vpmaddubsw (~40-55 Gpos*reg/s).
 *      Uses a compact 4-byte indirect binary max-heap (zero 32-byte copies during
 *      heap sifts; for uncompressed shards, packed bytes are read once at merge).
 *   2. top_matches (used when R <= 24 or direct callers):
 *      Pre-unpacks nibbles once per block and scores with AVX2 vpshufb + u16.
 */
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef HAVE_ZSTD
#include <zstd.h>
#endif

#define UNIT 256 /* blocks per compressed unit and per scheduling unit */

/* ============================================================================
 * Compact 4-byte indirect O(log k) binary max-heaps
 *   Heap stores only (score, handle) = 4 bytes/entry (L3 resident even for
 *   nt=16, R=336, k=256). Slot indices and optional 32-byte packed data sit in
 *   fixed side arrays indexed by `handle`, so heap sifts never copy 32 bytes.
 * ============================================================================ */

typedef struct {
    int16_t s;
    uint16_t h;
} heap_node_i16;

typedef struct {
    heap_node_i16 *heap; /* k entries (4 bytes each) */
    int64_t *idx;        /* k slot indices, indexed by handle h */
    uint8_t *pos;        /* NULL for uncompressed shards; else k * 32 indexed by h */
    int k;
    int size;
    int16_t worst;
} topk_i16;

static inline void heap_i16_sift_down(heap_node_i16 *heap, int n, int i) {
    heap_node_i16 x = heap[i];
    for (;;) {
        int l = i * 2 + 1;
        if (l >= n) break;
        int r = l + 1;
        int best = (r < n && heap[r].s > heap[l].s) ? r : l;
        if (heap[best].s <= x.s) break;
        heap[i] = heap[best];
        i = best;
    }
    heap[i] = x;
}

static inline void heap_i16_sift_up(heap_node_i16 *heap, int i) {
    heap_node_i16 x = heap[i];
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (heap[p].s >= x.s) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = x;
}

static inline void topk_i16_insert_blk(topk_i16 *t, int16_t v, int64_t slot, const uint8_t *blk, int lane) {
    uint16_t h;
    if (t->size < t->k) {
        h = (uint16_t)t->size;
        int pos = t->size++;
        t->heap[pos] = (heap_node_i16){v, h};
        heap_i16_sift_up(t->heap, pos);
        if (t->size == t->k) t->worst = t->heap[0].s;
    } else if (v < t->heap[0].s) {
        h = t->heap[0].h;
        t->heap[0].s = v;
        heap_i16_sift_down(t->heap, t->size, 0);
        t->worst = t->heap[0].s;
    } else {
        return;
    }
    t->idx[h] = slot;
    if (t->pos) {
        uint8_t *dst = t->pos + (size_t)h * 32;
        for (int j = 0; j < 32; j++) dst[j] = blk[j * 32 + lane];
    }
}

static inline void topk_i16_insert_packed(topk_i16 *t, int16_t v, int64_t slot, const uint8_t packed[32]) {
    uint16_t h;
    if (t->size < t->k) {
        h = (uint16_t)t->size;
        int pos = t->size++;
        t->heap[pos] = (heap_node_i16){v, h};
        heap_i16_sift_up(t->heap, pos);
        if (t->size == t->k) t->worst = t->heap[0].s;
    } else if (v < t->heap[0].s) {
        h = t->heap[0].h;
        t->heap[0].s = v;
        heap_i16_sift_down(t->heap, t->size, 0);
        t->worst = t->heap[0].s;
    } else {
        return;
    }
    t->idx[h] = slot;
    if (t->pos) memcpy(t->pos + (size_t)h * 32, packed, 32);
}

typedef struct {
    uint16_t s;
    uint16_t h;
} heap_node_u16;

typedef struct {
    heap_node_u16 *heap;
    int64_t *idx;
    uint8_t *pos;
    int k;
    int size;
    uint16_t worst;
} topk_u16;

static inline void heap_u16_sift_down(heap_node_u16 *heap, int n, int i) {
    heap_node_u16 x = heap[i];
    for (;;) {
        int l = i * 2 + 1;
        if (l >= n) break;
        int r = l + 1;
        int best = (r < n && heap[r].s > heap[l].s) ? r : l;
        if (heap[best].s <= x.s) break;
        heap[i] = heap[best];
        i = best;
    }
    heap[i] = x;
}

static inline void heap_u16_sift_up(heap_node_u16 *heap, int i) {
    heap_node_u16 x = heap[i];
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (heap[p].s >= x.s) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = x;
}

static inline void topk_u16_insert_blk(topk_u16 *t, uint16_t v, int64_t slot, const uint8_t *blk, int lane) {
    uint16_t h;
    if (t->size < t->k) {
        h = (uint16_t)t->size;
        int pos = t->size++;
        t->heap[pos] = (heap_node_u16){v, h};
        heap_u16_sift_up(t->heap, pos);
        if (t->size == t->k) t->worst = t->heap[0].s;
    } else if (v < t->heap[0].s) {
        h = t->heap[0].h;
        t->heap[0].s = v;
        heap_u16_sift_down(t->heap, t->size, 0);
        t->worst = t->heap[0].s;
    } else {
        return;
    }
    t->idx[h] = slot;
    if (t->pos) {
        uint8_t *dst = t->pos + (size_t)h * 32;
        for (int j = 0; j < 32; j++) dst[j] = blk[j * 32 + lane];
    }
}

static inline void topk_u16_insert_packed(topk_u16 *t, uint16_t v, int64_t slot, const uint8_t packed[32]) {
    uint16_t h;
    if (t->size < t->k) {
        h = (uint16_t)t->size;
        int pos = t->size++;
        t->heap[pos] = (heap_node_u16){v, h};
        heap_u16_sift_up(t->heap, pos);
        if (t->size == t->k) t->worst = t->heap[0].s;
    } else if (v < t->heap[0].s) {
        h = t->heap[0].h;
        t->heap[0].s = v;
        heap_u16_sift_down(t->heap, t->size, 0);
        t->worst = t->heap[0].s;
    } else {
        return;
    }
    t->idx[h] = slot;
    if (t->pos) memcpy(t->pos + (size_t)h * 32, packed, 32);
}

/* Cache-line padded global bound to eliminate false sharing across cores */
typedef struct __attribute__((aligned(64))) {
    int16_t val;
    uint8_t pad[62];
} padded_i16;

static inline void atomic_min_i16(int16_t *dst, int16_t val) {
    int16_t cur = __atomic_load_n(dst, __ATOMIC_RELAXED);
    while (val < cur) {
        if (__atomic_compare_exchange_n(dst, &cur, val, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

/* ============================================================================
 * 1. SVD + spill-free AVX2 vpmaddubsw kernel (D = 12 or 16 basis tables)
 * ============================================================================ */

#define SVD_MAX_D 16
#define SVD_MAX_GROUPS 64 /* up to 1024 eligible positions per flush (12-16 KB in L1d) */
#define SVD_MAX_POS (SVD_MAX_GROUPS * 16)

/* Score one basis table (64 entries quantized 0..127) over 32 unpacked positions,
 * returning 32 raw uint16 scores in acc0 (0..7,16..23) and acc1 (8..15,24..31). */
static inline void project_basis_u16_32(const uint8_t sq_blk[64][32], const __m128i *lut64,
                                        __m256i zero, __m256i *acc0_out, __m256i *acc1_out) {
    __m256i acc0 = zero, acc1 = zero;
    for (int g = 0; g < 64; g += 2) {
        __m256i s0 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut64[g + 0]),
                                         _mm256_load_si256((const __m256i *)sq_blk[g + 0]));
        __m256i s1 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut64[g + 1]),
                                         _mm256_load_si256((const __m256i *)sq_blk[g + 1]));
        __m256i sum2 = _mm256_add_epi8(s0, s1);
        acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(sum2, zero));
        acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(sum2, zero));
    }
    *acc0_out = acc0;
    *acc1_out = acc1;
}

static inline __m256i project_basis_32(const uint8_t sq_blk[64][32], const __m128i *lut64,
                                       __m256i p_lo_v, __m256i p_mul_v, __m256i zero) {
    __m256i acc0, acc1;
    project_basis_u16_32(sq_blk, lut64, zero, &acc0, &acc1);
    __m256i sub0 = _mm256_subs_epu16(acc0, p_lo_v);
    __m256i sub1 = _mm256_subs_epu16(acc1, p_lo_v);
    __m256i sc0 = _mm256_mulhi_epu16(sub0, p_mul_v);
    __m256i sc1 = _mm256_mulhi_epu16(sub1, p_mul_v);
    return _mm256_packus_epi16(sc0, sc1);
}

/* AVX2-accelerated min/max range sampling over up to max_blocks blocks (< 0.5 ms). */
void sample_basis_minmax(const uint8_t *blocks, const uint8_t *zdata, const uint64_t *zoff,
                         int64_t nblocks, int64_t n, int min_pieces,
                         const uint8_t *qV, int D, int max_blocks,
                         uint16_t *out_min, uint16_t *out_max, int *out_count) {
    int nb = (int)(nblocks < max_blocks ? nblocks : max_blocks);
    const __m256i nib = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max_empty = _mm256_set1_epi8((char)(64 - min_pieces));
    __attribute__((aligned(32))) uint8_t sq_blk[64][32];
    __m128i lutV[SVD_MAX_D][64];
    for (int d = 0; d < D; d++) {
        out_min[d] = 65535;
        out_max[d] = 0;
        for (int sq = 0; sq < 64; sq++)
            lutV[d][sq] = _mm_loadu_si128((const __m128i *)(qV + ((size_t)d * 64 + sq) * 16));
    }

    uint8_t *buf = zdata ? aligned_alloc(32, (size_t)UNIT * 1024) : NULL;
    int64_t cur_u = -1;
    int cnt = 0;

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk;
        if (zdata) {
#ifdef HAVE_ZSTD
            int64_t u = b / UNIT;
            if (u != cur_u) {
                int64_t u0 = u * UNIT, u1 = u0 + UNIT < nblocks ? u0 + UNIT : nblocks;
                size_t got = ZSTD_decompress(buf, (size_t)(u1 - u0) * 1024, zdata + zoff[u], zoff[u + 1] - zoff[u]);
                if (ZSTD_isError(got) || got != (size_t)(u1 - u0) * 1024) break;
                cur_u = u;
            }
            blk = buf + (b - cur_u * UNIT) * 1024;
#else
            break;
#endif
        } else {
            blk = blocks + (size_t)b * 1024;
        }

        __m256i empty = zero;
        for (int j = 0; j < 32; j++) {
            __m256i v = _mm256_load_si256((const __m256i *)(blk + j * 32));
            __m256i lo = _mm256_and_si256(v, nib);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), nib);
            _mm256_store_si256((__m256i *)sq_blk[2 * j], lo);
            _mm256_store_si256((__m256i *)sq_blk[2 * j + 1], hi);
            empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(lo, zero));
            empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(hi, zero));
        }
        uint32_t ok_m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(empty, max_empty));
        if (b == nblocks - 1) {
            int lanes = (int)(n - (int64_t)b * 32);
            if (lanes < 32) ok_m &= (lanes <= 0) ? 0u : ((1u << lanes) - 1u);
        }
        if (!ok_m) continue;
        cnt += __builtin_popcount(ok_m);

        for (int d = 0; d < D; d++) {
            __m256i acc0, acc1;
            project_basis_u16_32(sq_blk, lutV[d], zero, &acc0, &acc1);
            uint16_t v0[16], v1[16];
            _mm256_storeu_si256((__m256i *)v0, acc0);
            _mm256_storeu_si256((__m256i *)v1, acc1);
            uint16_t mn = out_min[d], mx = out_max[d];
            for (int e = 0; e < 16; e++) {
                int p0 = e < 8 ? e : e + 8;
                int p1 = e < 8 ? e + 8 : e + 16;
                if (ok_m >> p0 & 1) {
                    if (v0[e] < mn) mn = v0[e];
                    if (v0[e] > mx) mx = v0[e];
                }
                if (ok_m >> p1 & 1) {
                    if (v1[e] < mn) mn = v1[e];
                    if (v1[e] > mx) mx = v1[e];
                }
            }
            out_min[d] = mn;
            out_max[d] = mx;
        }
    }
    free(buf);
    *out_count = cnt;
}

/* Out-of-line cold hit handler so the hot vpmaddubsw GEMM loop keeps zero register spills. */
__attribute__((noinline, cold))
static void handle_svd_hit_4(
    int r, int g, int M,
    __m256i a0, __m256i a1, __m256i a2, __m256i a3,
    __m256i c0, __m256i c1, __m256i c2, __m256i c3,
    const int64_t *slot_buf, const uint8_t **blk_buf, const uint8_t *lane_buf,
    topk_i16 *mine, int16_t *wlim_io
) {
    int base = g << 4;
    int lim = base + 16 <= M ? 16 : (M - base);
    __m256i as[4] = {a0, a1, a2, a3};
    __m256i cs[4] = {c0, c1, c2, c3};
    for (int idx = 0; idx < 4; idx++) {
        uint32_t mm = (uint32_t)_mm256_movemask_epi8(cs[idx]);
        if (!mm) continue;
        topk_i16 *tr = mine + r + idx;
        int16_t wlim = wlim_io[idx];
        int16_t vals[16];
        _mm256_storeu_si256((__m256i *)vals, as[idx]);
        for (int e = 0; e < lim; e++) {
            if (vals[e] < wlim && (tr->size < tr->k || vals[e] < tr->worst)) {
                int m_idx = base + e;
                topk_i16_insert_blk(tr, vals[e], slot_buf[m_idx], blk_buf[m_idx], lane_buf[m_idx]);
                if (tr->worst < wlim) wlim = tr->worst;
            }
        }
        wlim_io[idx] = wlim;
    }
}

static void flush_svd_chunk(
    int M, int R, int D,
    const uint8_t P_pair[SVD_MAX_D / 2][SVD_MAX_GROUPS][32],
    const int64_t *slot_buf,
    const uint8_t **blk_buf,
    const uint8_t *lane_buf,
    const int16_t *W_pair,
    topk_i16 *mine,
    padded_i16 *global_worst
) {
    int n_groups = (M + 15) >> 4;
    int n_pairs = D >> 1;

    int r = 0;
    for (; r + 3 < R; r += 4) {
        int16_t gw[4], wlim[4];
        for (int idx = 0; idx < 4; idx++) {
            gw[idx] = __atomic_load_n(&global_worst[r + idx].val, __ATOMIC_RELAXED);
            int16_t tw = mine[r + idx].worst;
            wlim[idx] = tw < gw[idx] ? tw : gw[idx];
        }
        __m256i worst0 = _mm256_set1_epi16(wlim[0]);
        __m256i worst1 = _mm256_set1_epi16(wlim[1]);
        __m256i worst2 = _mm256_set1_epi16(wlim[2]);
        __m256i worst3 = _mm256_set1_epi16(wlim[3]);

        const int16_t *wr0 = W_pair + (r + 0) * n_pairs;
        const int16_t *wr1 = W_pair + (r + 1) * n_pairs;
        const int16_t *wr2 = W_pair + (r + 2) * n_pairs;
        const int16_t *wr3 = W_pair + (r + 3) * n_pairs;

        if (n_pairs == 6) {
            for (int g = 0; g < n_groups; g++) {
                __m256i p0 = _mm256_load_si256((const __m256i *)P_pair[0][g]);
                __m256i a0 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr0[0]));
                __m256i a1 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr1[0]));
                __m256i a2 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr2[0]));
                __m256i a3 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr3[0]));
                #define STEP(K) do { \
                    __m256i pk = _mm256_load_si256((const __m256i *)P_pair[K][g]); \
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr0[K]))); \
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr1[K]))); \
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr2[K]))); \
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr3[K]))); \
                } while (0)
                STEP(1); STEP(2); STEP(3); STEP(4); STEP(5);
                #undef STEP
                __m256i c0 = _mm256_cmpgt_epi16(worst0, a0);
                __m256i c1 = _mm256_cmpgt_epi16(worst1, a1);
                __m256i c2 = _mm256_cmpgt_epi16(worst2, a2);
                __m256i c3 = _mm256_cmpgt_epi16(worst3, a3);
                __m256i any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                if (__builtin_expect(!_mm256_testz_si256(any, any), 0)) {
                    handle_svd_hit_4(r, g, M, a0, a1, a2, a3, c0, c1, c2, c3,
                                     slot_buf, blk_buf, lane_buf, mine, wlim);
                    worst0 = _mm256_set1_epi16(wlim[0]);
                    worst1 = _mm256_set1_epi16(wlim[1]);
                    worst2 = _mm256_set1_epi16(wlim[2]);
                    worst3 = _mm256_set1_epi16(wlim[3]);
                }
            }
        } else if (n_pairs == 8) {
            for (int g = 0; g < n_groups; g++) {
                __m256i p0 = _mm256_load_si256((const __m256i *)P_pair[0][g]);
                __m256i a0 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr0[0]));
                __m256i a1 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr1[0]));
                __m256i a2 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr2[0]));
                __m256i a3 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr3[0]));
                #define STEP(K) do { \
                    __m256i pk = _mm256_load_si256((const __m256i *)P_pair[K][g]); \
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr0[K]))); \
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr1[K]))); \
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr2[K]))); \
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr3[K]))); \
                } while (0)
                STEP(1); STEP(2); STEP(3); STEP(4); STEP(5); STEP(6); STEP(7);
                #undef STEP
                __m256i c0 = _mm256_cmpgt_epi16(worst0, a0);
                __m256i c1 = _mm256_cmpgt_epi16(worst1, a1);
                __m256i c2 = _mm256_cmpgt_epi16(worst2, a2);
                __m256i c3 = _mm256_cmpgt_epi16(worst3, a3);
                __m256i any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                if (__builtin_expect(!_mm256_testz_si256(any, any), 0)) {
                    handle_svd_hit_4(r, g, M, a0, a1, a2, a3, c0, c1, c2, c3,
                                     slot_buf, blk_buf, lane_buf, mine, wlim);
                    worst0 = _mm256_set1_epi16(wlim[0]);
                    worst1 = _mm256_set1_epi16(wlim[1]);
                    worst2 = _mm256_set1_epi16(wlim[2]);
                    worst3 = _mm256_set1_epi16(wlim[3]);
                }
            }
        } else {
            for (int g = 0; g < n_groups; g++) {
                __m256i p0 = _mm256_load_si256((const __m256i *)P_pair[0][g]);
                __m256i a0 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr0[0]));
                __m256i a1 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr1[0]));
                __m256i a2 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr2[0]));
                __m256i a3 = _mm256_maddubs_epi16(p0, _mm256_set1_epi16(wr3[0]));
                for (int p = 1; p < n_pairs; p++) {
                    __m256i pk = _mm256_load_si256((const __m256i *)P_pair[p][g]);
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr0[p])));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr1[p])));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr2[p])));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(pk, _mm256_set1_epi16(wr3[p])));
                }
                __m256i c0 = _mm256_cmpgt_epi16(worst0, a0);
                __m256i c1 = _mm256_cmpgt_epi16(worst1, a1);
                __m256i c2 = _mm256_cmpgt_epi16(worst2, a2);
                __m256i c3 = _mm256_cmpgt_epi16(worst3, a3);
                __m256i any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                if (__builtin_expect(!_mm256_testz_si256(any, any), 0)) {
                    handle_svd_hit_4(r, g, M, a0, a1, a2, a3, c0, c1, c2, c3,
                                     slot_buf, blk_buf, lane_buf, mine, wlim);
                    worst0 = _mm256_set1_epi16(wlim[0]);
                    worst1 = _mm256_set1_epi16(wlim[1]);
                    worst2 = _mm256_set1_epi16(wlim[2]);
                    worst3 = _mm256_set1_epi16(wlim[3]);
                }
            }
        }

        /* Publish tightened bounds ONCE per chunk (zero inner-loop atomic contention). */
        for (int idx = 0; idx < 4; idx++) {
            if (mine[r + idx].worst < gw[idx]) {
                atomic_min_i16(&global_worst[r + idx].val, mine[r + idx].worst);
            }
        }
    }

    for (; r < R; r++) {
        topk_i16 *tr = mine + r;
        int16_t gw = __atomic_load_n(&global_worst[r].val, __ATOMIC_RELAXED);
        int16_t wlim = tr->worst < gw ? tr->worst : gw;
        __m256i worstv = _mm256_set1_epi16(wlim);
        const int16_t *wr = W_pair + r * n_pairs;
        for (int g = 0; g < n_groups; g++) {
            __m256i a = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)P_pair[0][g]), _mm256_set1_epi16(wr[0]));
            for (int p = 1; p < n_pairs; p++) {
                a = _mm256_add_epi16(a, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)P_pair[p][g]), _mm256_set1_epi16(wr[p])));
            }
            __m256i c = _mm256_cmpgt_epi16(worstv, a);
            if (__builtin_expect(!_mm256_testz_si256(c, c), 0)) {
                int base = g << 4;
                int lim = base + 16 <= M ? 16 : (M - base);
                int16_t vals[16];
                _mm256_storeu_si256((__m256i *)vals, a);
                for (int e = 0; e < lim; e++) {
                    if (vals[e] < wlim && (tr->size < tr->k || vals[e] < tr->worst)) {
                        int m_idx = base + e;
                        topk_i16_insert_blk(tr, vals[e], slot_buf[m_idx], blk_buf[m_idx], lane_buf[m_idx]);
                        if (tr->worst < wlim) {
                            wlim = tr->worst;
                            worstv = _mm256_set1_epi16(wlim);
                        }
                    }
                }
            }
        }
        if (tr->worst < gw) atomic_min_i16(&global_worst[r].val, tr->worst);
    }
}

int top_matches_svd(
    const uint8_t *blocks, const uint8_t *zdata, const uint64_t *zoff,
    int64_t nblocks, int64_t n,
    const uint8_t *qV,       /* (D, 64, 16) uint8 in 0..127 */
    const uint16_t *p_lo,    /* (D,) */
    const uint16_t *p_mul,   /* (D,) */
    const int8_t *W_i8,      /* (R, D) int8 with max(pos_sum, neg_sum) <= 127 */
    int R, int D, int k, int min_pieces,
    int16_t *shared_worst,   /* optional (R,) int16 carried across shards */
    int16_t *out_s, int64_t *out_i, uint8_t *out_p
) {
    if (D <= 0 || D > SVD_MAX_D || (D & 1)) return -1;
    int nt = omp_get_max_threads();
    heap_node_i16 *th = malloc(sizeof(heap_node_i16) * (size_t)nt * R * k);
    int64_t *ti = malloc(sizeof(int64_t) * (size_t)nt * R * k);
    /* For uncompressed shards, read 32-byte packed positions straight from blocks during merge (saves 44 MB!). */
    uint8_t *tp = zdata ? malloc((size_t)nt * R * k * 32) : NULL;
    topk_i16 *tk = malloc(sizeof(topk_i16) * (size_t)nt * R);
    padded_i16 *global_worst = aligned_alloc(64, sizeof(padded_i16) * (size_t)R);
    if (!th || !ti || (zdata && !tp) || !tk || !global_worst) {
        free(th); free(ti); free(tp); free(tk); free(global_worst);
        return -1;
    }

    for (int64_t j = 0; j < (int64_t)nt * R; j++) {
        tk[j] = (topk_i16){
            th + j * k, ti + j * k, tp ? (tp + j * k * 32) : NULL,
            k, 0, INT16_MAX
        };
    }
    for (int r = 0; r < R; r++)
        global_worst[r].val = shared_worst ? shared_worst[r] : INT16_MAX;

    int n_pairs = D >> 1;
    int16_t *W_pair = malloc(sizeof(int16_t) * (size_t)R * n_pairs);
    for (int r = 0; r < R; r++) {
        for (int p = 0; p < n_pairs; p++) {
            uint8_t b0 = (uint8_t)W_i8[r * D + 2 * p + 0];
            uint8_t b1 = (uint8_t)W_i8[r * D + 2 * p + 1];
            W_pair[r * n_pairs + p] = (int16_t)((uint16_t)b0 | ((uint16_t)b1 << 8));
        }
    }

    __m128i lutV[SVD_MAX_D][64];
    for (int d = 0; d < D; d++) {
        for (int sq = 0; sq < 64; sq++) {
            lutV[d][sq] = _mm_loadu_si128((const __m128i *)(qV + ((size_t)d * 64 + sq) * 16));
        }
    }

    int64_t nunits = (nblocks + UNIT - 1) / UNIT;
    int do_warm = (nunits >= 32 && global_worst[0].val == INT16_MAX);
    int64_t u_start = do_warm ? 4 : 0;
    int failed = 0;

    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        topk_i16 *mine = tk + (int64_t)t * R;
        const __m256i nib = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i max_empty = _mm256_set1_epi8((char)(64 - min_pieces));
        __m256i p_lo_v[SVD_MAX_D], p_mul_v[SVD_MAX_D];
        for (int d = 0; d < D; d++) {
            p_lo_v[d] = _mm256_set1_epi16((short)p_lo[d]);
            p_mul_v[d] = _mm256_set1_epi16((short)p_mul[d]);
        }

        uint8_t *buf = zdata ? aligned_alloc(32, (size_t)UNIT * 1024) : NULL;
        __attribute__((aligned(32))) uint8_t sq_blk[64][32];
        __attribute__((aligned(32))) uint8_t p_raw[SVD_MAX_D][32];
        __attribute__((aligned(32))) uint8_t P_pair[SVD_MAX_D / 2][SVD_MAX_GROUPS][32];
        int64_t slot_buf[SVD_MAX_POS];
        const uint8_t *blk_buf[SVD_MAX_POS];
        uint8_t lane_buf[SVD_MAX_POS];

        /* Pre-warm global_worst on the first 4 units (32k positions) with one thread if cold,
         * so all threads start with tight bounds and avoid a cold-start insert storm. */
        if (do_warm) {
            #pragma omp single
            {
                for (int64_t u = 0; u < u_start; u++) {
                    int64_t u0 = u * UNIT, u1 = u0 + UNIT < nblocks ? u0 + UNIT : nblocks;
                    const uint8_t *unit = blocks + u0 * 1024;
                    if (zdata) {
#ifdef HAVE_ZSTD
                        size_t got = ZSTD_decompress(buf, (size_t)(u1 - u0) * 1024, zdata + zoff[u], zoff[u + 1] - zoff[u]);
                        if (ZSTD_isError(got) || got != (size_t)(u1 - u0) * 1024) { failed = 1; continue; }
                        unit = buf;
#else
                        failed = 1; continue;
#endif
                    }
                    int M = 0;
                    for (int64_t b = u0; b < u1; b++) {
                        const uint8_t *blk = unit + (b - u0) * 1024;
                        __m256i empty = zero;
                        for (int j = 0; j < 32; j++) {
                            __m256i v = _mm256_load_si256((const __m256i *)(blk + j * 32));
                            __m256i lo = _mm256_and_si256(v, nib);
                            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), nib);
                            _mm256_store_si256((__m256i *)sq_blk[2 * j], lo);
                            _mm256_store_si256((__m256i *)sq_blk[2 * j + 1], hi);
                            empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(lo, zero));
                            empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(hi, zero));
                        }
                        uint32_t ok_m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(empty, max_empty));
                        if (!ok_m) continue;
                        for (int d = 0; d < D; d++) {
                            __m256i pv = project_basis_32(sq_blk, lutV[d], p_lo_v[d], p_mul_v[d], zero);
                            _mm256_store_si256((__m256i *)p_raw[d], pv);
                        }
                        int64_t base_slot = b * 32;
                        while (ok_m) {
                            int lane = __builtin_ctz(ok_m);
                            ok_m &= ok_m - 1;
                            int g = M >> 4, e = M & 15;
                            for (int p = 0; p < n_pairs; p++) {
                                P_pair[p][g][2 * e + 0] = p_raw[2 * p + 0][lane];
                                P_pair[p][g][2 * e + 1] = p_raw[2 * p + 1][lane];
                            }
                            slot_buf[M] = base_slot + lane;
                            blk_buf[M] = blk;
                            lane_buf[M] = (uint8_t)lane;
                            M++;
                            if (M == SVD_MAX_POS) {
                                flush_svd_chunk(M, R, D, P_pair, slot_buf, blk_buf, lane_buf, W_pair, mine, global_worst);
                                M = 0;
                            }
                        }
                    }
                    if (M > 0) {
                        int g = M >> 4, rem = M & 15;
                        if (rem > 0) for (int p = 0; p < n_pairs; p++) memset(&P_pair[p][g][2 * rem], 0, (size_t)(32 - 2 * rem));
                        flush_svd_chunk(M, R, D, P_pair, slot_buf, blk_buf, lane_buf, W_pair, mine, global_worst);
                    }
                }
            }
        }

        #pragma omp for schedule(dynamic, 1)
        for (int64_t u = u_start; u < nunits; u++) {
            int64_t u0 = u * UNIT, u1 = u0 + UNIT < nblocks ? u0 + UNIT : nblocks;
            const uint8_t *unit;
            if (zdata) {
#ifdef HAVE_ZSTD
                size_t got = ZSTD_decompress(buf, (size_t)(u1 - u0) * 1024, zdata + zoff[u], zoff[u + 1] - zoff[u]);
                if (ZSTD_isError(got) || got != (size_t)(u1 - u0) * 1024) {
                    #pragma omp atomic write
                    failed = 1;
                    continue;
                }
                unit = buf;
#else
                #pragma omp atomic write
                failed = 1;
                continue;
#endif
            } else {
                unit = blocks + u0 * 1024;
            }

            int M = 0;
            for (int64_t b = u0; b < u1; b++) {
                const uint8_t *blk = unit + (b - u0) * 1024;
                __m256i empty = zero;
                for (int j = 0; j < 32; j++) {
                    __m256i v = _mm256_load_si256((const __m256i *)(blk + j * 32));
                    __m256i lo = _mm256_and_si256(v, nib);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), nib);
                    _mm256_store_si256((__m256i *)sq_blk[2 * j], lo);
                    _mm256_store_si256((__m256i *)sq_blk[2 * j + 1], hi);
                    empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(lo, zero));
                    empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(hi, zero));
                }
                uint32_t ok_m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(empty, max_empty));
                if (b == nblocks - 1) {
                    int lanes = (int)(n - b * 32);
                    if (lanes < 32) ok_m &= (lanes <= 0) ? 0u : ((1u << lanes) - 1u);
                }
                if (!ok_m) continue;

                for (int d = 0; d < D; d++) {
                    __m256i pv = project_basis_32(sq_blk, lutV[d], p_lo_v[d], p_mul_v[d], zero);
                    _mm256_store_si256((__m256i *)p_raw[d], pv);
                }

                int64_t base_slot = b * 32;
                while (ok_m) {
                    int lane = __builtin_ctz(ok_m);
                    ok_m &= ok_m - 1;
                    int g = M >> 4, e = M & 15;
                    for (int p = 0; p < n_pairs; p++) {
                        P_pair[p][g][2 * e + 0] = p_raw[2 * p + 0][lane];
                        P_pair[p][g][2 * e + 1] = p_raw[2 * p + 1][lane];
                    }
                    slot_buf[M] = base_slot + lane;
                    blk_buf[M] = blk;
                    lane_buf[M] = (uint8_t)lane;
                    M++;
                    if (M == SVD_MAX_POS) {
                        flush_svd_chunk(M, R, D, P_pair, slot_buf, blk_buf, lane_buf, W_pair, mine, global_worst);
                        M = 0;
                    }
                }
            }
            if (M > 0) {
                int g = M >> 4, rem = M & 15;
                if (rem > 0) for (int p = 0; p < n_pairs; p++) memset(&P_pair[p][g][2 * rem], 0, (size_t)(32 - 2 * rem));
                flush_svd_chunk(M, R, D, P_pair, slot_buf, blk_buf, lane_buf, W_pair, mine, global_worst);
            }
        }
        free(buf);
    }

    /* Parallel merge across R regions into output arrays. */
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R; r++) {
        heap_node_i16 *mh = malloc(sizeof(heap_node_i16) * (size_t)k);
        int64_t *oi = out_i + (int64_t)r * k;
        uint8_t *op = out_p + (int64_t)r * k * 32;
        int16_t *os = out_s + (int64_t)r * k;
        for (int j = 0; j < k; j++) { os[j] = INT16_MAX; oi[j] = -1; }
        topk_i16 out = {mh, oi, op, k, 0, INT16_MAX};
        for (int t = 0; t < nt; t++) {
            topk_i16 *src = tk + (int64_t)t * R + r;
            for (int j = 0; j < src->size; j++) {
                int16_t sc = src->heap[j].s;
                if (out.size < out.k || sc < out.worst) {
                    uint16_t h = src->heap[j].h;
                    int64_t slot = src->idx[h];
                    if (src->pos) {
                        topk_i16_insert_packed(&out, sc, slot, src->pos + (size_t)h * 32);
                    } else {
                        const uint8_t *blk = blocks + (slot >> 5) * 1024;
                        topk_i16_insert_blk(&out, sc, slot, blk, (int)(slot & 31));
                    }
                }
            }
        }
        for (int j = 0; j < out.size; j++) os[out.heap[j].h] = out.heap[j].s;
        if (shared_worst && out.size == out.k && out.worst < shared_worst[r]) {
            shared_worst[r] = out.worst;
        }
        free(mh);
    }

    free(th); free(ti); free(tp); free(tk); free(global_worst); free(W_pair);
    return failed ? -2 : 0;
}

/* Exact float64 rescoring of (R, k) packed candidates in C+OpenMP (< 1 ms). */
void rescore_exact_c(const double *tables, const uint8_t *out_p, const int64_t *out_i,
                     int R, int k, double *exact_out) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R; r++) {
        const double *tab = tables + (size_t)r * 64 * 13;
        for (int j = 0; j < k; j++) {
            size_t idx = (size_t)r * k + j;
            if (out_i[idx] < 0) {
                exact_out[idx] = 1e300;
                continue;
            }
            const uint8_t *p = out_p + idx * 32;
            double sum = 0.0;
            for (int sq2 = 0; sq2 < 32; sq2++) {
                uint8_t b = p[sq2];
                sum += tab[(2 * sq2) * 13 + (b & 15)] + tab[(2 * sq2 + 1) * 13 + (b >> 4)];
            }
            exact_out[idx] = sum;
        }
    }
}

/* ============================================================================
 * 2. Direct pre-unpacked exact quantized kernel (used when R <= 24 or directly)
 * ============================================================================ */

int top_matches(const uint8_t *blocks, const uint8_t *zdata, const uint64_t *zoff, int64_t nblocks,
                int64_t n, const uint8_t *qtables, int R, int k, int min_pieces,
                uint16_t *out_s, int64_t *out_i, uint8_t *out_p) {
    int nt = omp_get_max_threads();
    heap_node_u16 *th = malloc(sizeof(heap_node_u16) * (size_t)nt * R * k);
    int64_t *ti = malloc(sizeof(int64_t) * (size_t)nt * R * k);
    uint8_t *tp = zdata ? malloc((size_t)nt * R * k * 32) : NULL;
    topk_u16 *tk = malloc(sizeof(topk_u16) * (size_t)nt * R);
    if (!th || !ti || (zdata && !tp) || !tk) {
        free(th); free(ti); free(tp); free(tk);
        return -1;
    }
    for (int64_t j = 0; j < (int64_t)nt * R; j++)
        tk[j] = (topk_u16){th + j * k, ti + j * k, tp ? (tp + j * k * 32) : NULL, k, 0, UINT16_MAX};
    int64_t nunits = (nblocks + UNIT - 1) / UNIT;
    int failed = 0;

    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        topk_u16 *mine = tk + (int64_t)t * R;
        const __m256i nib = _mm256_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi8(1);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i max_empty = _mm256_set1_epi8((char)(64 - min_pieces));
        __m256i lut[64];
        uint8_t *buf = zdata ? aligned_alloc(32, (size_t)UNIT * 1024) : NULL;
        __attribute__((aligned(32))) uint8_t sq_blk[64][32];

        #pragma omp for schedule(dynamic, 1)
        for (int64_t u = 0; u < nunits; u++) {
            int64_t u0 = u * UNIT, u1 = u0 + UNIT < nblocks ? u0 + UNIT : nblocks;
            const uint8_t *unit;
            if (zdata) {
#ifdef HAVE_ZSTD
                size_t got = ZSTD_decompress(buf, (size_t)(u1 - u0) * 1024, zdata + zoff[u], zoff[u + 1] - zoff[u]);
                if (ZSTD_isError(got) || got != (size_t)(u1 - u0) * 1024) {
                    #pragma omp atomic write
                    failed = 1;
                    continue;
                }
                unit = buf;
#else
                #pragma omp atomic write
                failed = 1;
                continue;
#endif
            } else {
                unit = blocks + u0 * 1024;
            }
            for (int64_t b = u0; b < u1; b++) {
                const uint8_t *blk = unit + (b - u0) * 1024;
                __m256i empty = zero;
                for (int j = 0; j < 32; j++) {
                    __m256i v = _mm256_load_si256((const __m256i *)(blk + j * 32));
                    __m256i lo = _mm256_and_si256(v, nib);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), nib);
                    _mm256_store_si256((__m256i *)sq_blk[2 * j], lo);
                    _mm256_store_si256((__m256i *)sq_blk[2 * j + 1], hi);
                    empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(lo, zero));
                    empty = _mm256_sub_epi8(empty, _mm256_cmpeq_epi8(hi, zero));
                }
                uint32_t ok = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(empty, max_empty));
                if (!ok) continue;
                int lanes = b == nblocks - 1 ? (int)(n - b * 32) : 32;

                for (int r = 0; r < R; r++) {
                    for (int sq = 0; sq < 64; sq++)
                        lut[sq] = _mm256_broadcastsi128_si256(
                            _mm_loadu_si128((const __m128i *)(qtables + ((int64_t)r * 64 + sq) * 16)));
                    topk_u16 *tr = mine + r;
                    __m256i acc0 = zero, acc1 = zero;
                    for (int j = 0; j < 32; j++) {
                        __m256i a = _mm256_shuffle_epi8(lut[2 * j], _mm256_load_si256((const __m256i *)sq_blk[2 * j]));
                        __m256i c = _mm256_shuffle_epi8(lut[2 * j + 1], _mm256_load_si256((const __m256i *)sq_blk[2 * j + 1]));
                        acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(a, c), ones));
                        acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a, c), ones));
                    }
                    __m256i w = _mm256_set1_epi16((short)(tr->worst > 32767 ? 32767 : tr->worst));
                    uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(w, acc0));
                    uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(w, acc1));
                    if (!(m0 | m1)) continue;
                    uint16_t v0[16], v1[16];
                    _mm256_storeu_si256((__m256i *)v0, acc0);
                    _mm256_storeu_si256((__m256i *)v1, acc1);
                    for (int e = 0; e < 16; e++) {
                        int p0 = e < 8 ? e : e + 8;
                        int p1 = e < 8 ? e + 8 : e + 16;
                        if (p0 < lanes && (ok >> p0 & 1) && (tr->size < tr->k || v0[e] < tr->worst))
                            topk_u16_insert_blk(tr, v0[e], b * 32 + p0, blk, p0);
                        if (p1 < lanes && (ok >> p1 & 1) && (tr->size < tr->k || v1[e] < tr->worst))
                            topk_u16_insert_blk(tr, v1[e], b * 32 + p1, blk, p1);
                    }
                }
            }
        }
        free(buf);
    }

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R; r++) {
        heap_node_u16 *mh = malloc(sizeof(heap_node_u16) * (size_t)k);
        int64_t *oi = out_i + (int64_t)r * k;
        uint8_t *op = out_p + (int64_t)r * k * 32;
        uint16_t *os = out_s + (int64_t)r * k;
        for (int j = 0; j < k; j++) { os[j] = UINT16_MAX; oi[j] = -1; }
        topk_u16 out = {mh, oi, op, k, 0, UINT16_MAX};
        for (int t = 0; t < nt; t++) {
            topk_u16 *src = tk + (int64_t)t * R + r;
            for (int j = 0; j < src->size; j++) {
                uint16_t sc = src->heap[j].s;
                if (out.size < out.k || sc < out.worst) {
                    uint16_t h = src->heap[j].h;
                    int64_t slot = src->idx[h];
                    if (src->pos) {
                        topk_u16_insert_packed(&out, sc, slot, src->pos + (size_t)h * 32);
                    } else {
                        const uint8_t *blk = blocks + (slot >> 5) * 1024;
                        topk_u16_insert_blk(&out, sc, slot, blk, (int)(slot & 31));
                    }
                }
            }
        }
        for (int j = 0; j < out.size; j++) os[out.heap[j].h] = out.heap[j].s;
        free(mh);
    }
    free(th); free(ti); free(tp); free(tk);
    return failed ? -2 : 0;
}

/* ============================================================================
 * 3. Zstd helpers (unchanged ABI)
 * ============================================================================ */

int decode_unit(const uint8_t *zdata, const uint64_t *zoff, int64_t nblocks, int64_t u, uint8_t *out) {
#ifdef HAVE_ZSTD
    int64_t u0 = u * UNIT, u1 = u0 + UNIT < nblocks ? u0 + UNIT : nblocks;
    size_t got = ZSTD_decompress(out, (size_t)(u1 - u0) * 1024, zdata + zoff[u], zoff[u + 1] - zoff[u]);
    return ZSTD_isError(got) || got != (size_t)(u1 - u0) * 1024 ? -1 : (int)(u1 - u0);
#else
    return -1;
#endif
}

int64_t unit_bound(void) {
#ifdef HAVE_ZSTD
    return (int64_t)ZSTD_compressBound((size_t)UNIT * 1024);
#else
    return -1;
#endif
}

int compress_units(const uint8_t *blocks, int64_t nblocks, int level, int64_t u0, int64_t nu,
                   uint8_t *dst, int64_t cap, int64_t *sizes) {
#ifdef HAVE_ZSTD
    int bad = 0;
    #pragma omp parallel
    {
        uint8_t *check = malloc((size_t)UNIT * 1024);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < nu; i++) {
            int64_t b0 = (u0 + i) * UNIT, b1 = b0 + UNIT < nblocks ? b0 + UNIT : nblocks;
            size_t raw = (size_t)(b1 - b0) * 1024;
            size_t got = ZSTD_compress(dst + i * cap, (size_t)cap, blocks + b0 * 1024, raw, level);
            int ok = !ZSTD_isError(got) && check &&
                     ZSTD_decompress(check, raw, dst + i * cap, got) == raw &&
                     memcmp(check, blocks + b0 * 1024, raw) == 0;
            if (!ok) {
                #pragma omp atomic write
                bad = 1;
            } else {
                sizes[i] = (int64_t)got;
            }
        }
        free(check);
    }
    return bad ? -1 : 0;
#else
    return -1;
#endif
}
