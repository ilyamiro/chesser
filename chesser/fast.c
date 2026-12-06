/* Native OpenMP + AVX2 kernels for chesser image generation:
 *   - quadrant_means_u8 / quadrant_means_f64: per-square 2x2 quadrant luminance means
 *   - square_costs_c: optimal per-square shading & option costs (exact float64)
 *   - synthesize_boards_c: bitboard-based free-form board annealing (exact legality)
 *   - verify_boards_c: batch position legality verification (matches python-chess + legality.py)
 *   - render_c: direct RGB tile rendering with scaling and grid separators
 */
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NUM_OPTIONS 13

/* ============================================================================
 * 1. Quadrant means & square_costs
 * ============================================================================ */

void quadrant_means_u8(const uint8_t *img, const double *lut, int H, int W, int n,
                       const uint8_t *qmap, double *T_out) {
    int half = n / 2;
    int cnt[4] = {0, 0, 0, 0};
    for (int i = 0; i < n * n; i++) cnt[qmap[i]]++;
    double inv_cnt[4];
    for (int q = 0; q < 4; q++) inv_cnt[q] = cnt[q] > 0 ? 1.0 / (double)cnt[q] : 0.0;
    int stride = W * n;

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            const uint8_t *row_base = img + (size_t)(h * n) * stride + w * n;
            for (int r = 0; r < half; r++) {
                const uint8_t *p = row_base + (size_t)r * stride;
                for (int c = 0; c < half; c++) s0 += lut[p[c]];
                for (int c = half; c < n; c++) s1 += lut[p[c]];
            }
            for (int r = half; r < n; r++) {
                const uint8_t *p = row_base + (size_t)r * stride;
                for (int c = 0; c < half; c++) s2 += lut[p[c]];
                for (int c = half; c < n; c++) s3 += lut[p[c]];
            }
            double *dst = T_out + ((size_t)h * W + w) * 4;
            dst[0] = s0 * inv_cnt[0];
            dst[1] = s1 * inv_cnt[1];
            dst[2] = s2 * inv_cnt[2];
            dst[3] = s3 * inv_cnt[3];
        }
    }
}

void quadrant_means_f64(const double *img, int H, int W, int n,
                        const uint8_t *qmap, double *T_out) {
    int half = n / 2;
    int cnt[4] = {0, 0, 0, 0};
    for (int i = 0; i < n * n; i++) cnt[qmap[i]]++;
    double inv_cnt[4];
    for (int q = 0; q < 4; q++) inv_cnt[q] = cnt[q] > 0 ? 1.0 / (double)cnt[q] : 0.0;
    int stride = W * n;

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            const double *row_base = img + (size_t)(h * n) * stride + w * n;
            for (int r = 0; r < half; r++) {
                const double *p = row_base + (size_t)r * stride;
                for (int c = 0; c < half; c++) s0 += p[c];
                for (int c = half; c < n; c++) s1 += p[c];
            }
            for (int r = half; r < n; r++) {
                const double *p = row_base + (size_t)r * stride;
                for (int c = 0; c < half; c++) s2 += p[c];
                for (int c = half; c < n; c++) s3 += p[c];
            }
            double *dst = T_out + ((size_t)h * W + w) * 4;
            dst[0] = s0 * inv_cnt[0];
            dst[1] = s1 * inv_cnt[1];
            dst[2] = s2 * inv_cnt[2];
            dst[3] = s3 * inv_cnt[3];
        }
    }
}

static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}

void square_costs_c(
    const double *T,           /* (H, W, 4) */
    const double *reference,   /* (H, W) */
    const uint8_t *light,      /* (H, W) */
    int H, int W,
    int n_shades, int n_ps,
    const double *bases,       /* (2, n_shades) */
    const double *bands,       /* (2, 2) */
    double spread, double smooth,
    const double *a_in,        /* (13, 4) */
    const double *c_in,        /* (n_ps, 13, 4) */
    const uint8_t *valid_in,   /* (2, n_shades, n_ps, 13) */
    double *best_out,          /* (H, W, 13) */
    int64_t *best_ps_out,      /* (H, W, 13) */
    double *best_bg_out        /* (H, W, 13, 4) */
) {
    /* Precompute clamped [lo, hi] per (lt, si) */
    double *base_lo = malloc(sizeof(double) * 2 * n_shades);
    double *base_hi = malloc(sizeof(double) * 2 * n_shades);
    for (int lt = 0; lt < 2; lt++) {
        double blo = bands[lt * 2 + 0];
        double bhi = bands[lt * 2 + 1];
        for (int si = 0; si < n_shades; si++) {
            double b = bases[lt * n_shades + si];
            double lo = b - spread;
            double hi = b + spread;
            base_lo[lt * n_shades + si] = lo > blo ? lo : blo;
            base_hi[lt * n_shades + si] = hi < bhi ? hi : bhi;
        }
    }

    /* Precompute inv_a and has_bg mask per option */
    double inv_a[NUM_OPTIONS][4];
    __m256d a_vec[NUM_OPTIONS], inv_a_vec[NUM_OPTIONS], has_bg_mask[NUM_OPTIONS];
    for (int opt = 0; opt < NUM_OPTIONS; opt++) {
        uint64_t m[4];
        for (int q = 0; q < 4; q++) {
            double av = a_in[opt * 4 + q];
            if (av > 0.0) {
                inv_a[opt][q] = 1.0 / av;
                m[q] = ~0ULL;
            } else {
                inv_a[opt][q] = 0.0;
                m[q] = 0ULL;
            }
        }
        a_vec[opt] = _mm256_loadu_pd(a_in + opt * 4);
        inv_a_vec[opt] = _mm256_loadu_pd(inv_a[opt]);
        has_bg_mask[opt] = _mm256_castsi256_pd(_mm256_loadu_si256((const __m256i *)m));
    }

    /* Build compact list of valid si per (lt, opt, ps) */
    int *valid_cnt = calloc((size_t)2 * NUM_OPTIONS * n_ps, sizeof(int));
    int *valid_si = malloc(sizeof(int) * 2 * NUM_OPTIONS * n_ps * n_shades);
    for (int lt = 0; lt < 2; lt++) {
        for (int opt = 0; opt < NUM_OPTIONS; opt++) {
            for (int ps = 0; ps < n_ps; ps++) {
                int *list = valid_si + (((lt * NUM_OPTIONS + opt) * n_ps + ps) * n_shades);
                int cnt = 0;
                for (int si = 0; si < n_shades; si++) {
                    if (valid_in[((lt * n_shades + si) * n_ps + ps) * NUM_OPTIONS + opt]) {
                        list[cnt++] = si;
                    }
                }
                valid_cnt[(lt * NUM_OPTIONS + opt) * n_ps + ps] = cnt;
            }
        }
    }

    int HW = H * W;
    #pragma omp parallel
    {
        double *spen = malloc(sizeof(double) * n_shades);

        #pragma omp for schedule(static)
        for (int idx = 0; idx < HW; idx++) {
            int lt = light[idx];
            const double *b_arr = bases + lt * n_shades;
            const double *lo_arr = base_lo + lt * n_shades;
            const double *hi_arr = base_hi + lt * n_shades;
            double ref = reference[idx];
            for (int si = 0; si < n_shades; si++) {
                double d = b_arr[si] - ref;
                spen[si] = smooth * d * d;
            }
            __m256d tv = _mm256_loadu_pd(T + (size_t)idx * 4);

            double *b_out = best_out + (size_t)idx * NUM_OPTIONS;
            int64_t *ps_out = best_ps_out + (size_t)idx * NUM_OPTIONS;
            double *bg_out = best_bg_out + (size_t)idx * NUM_OPTIONS * 4;

            /* opt = 0 (empty square): a = [1,1,1,1], c = [0,0,0,0], ps always 0 */
            {
                double best_err = INFINITY;
                __m256d best_bg = _mm256_setzero_pd();
                for (int si = 0; si < n_shades; si++) {
                    double sp = spen[si];
                    if (sp >= best_err) continue;
                    __m256d lov = _mm256_set1_pd(lo_arr[si]);
                    __m256d hiv = _mm256_set1_pd(hi_arr[si]);
                    __m256d bg = _mm256_min_pd(_mm256_max_pd(tv, lov), hiv);
                    __m256d diff = _mm256_sub_pd(tv, bg);
                    double err = 0.25 * hsum256_pd(_mm256_mul_pd(diff, diff)) + sp;
                    if (err < best_err) {
                        best_err = err;
                        best_bg = bg;
                    }
                }
                b_out[0] = best_err;
                ps_out[0] = 0;
                _mm256_storeu_pd(bg_out, best_bg);
            }

            /* opt = 1..12 */
            for (int opt = 1; opt < NUM_OPTIONS; opt++) {
                double best_err = INFINITY;
                int best_si = n_shades;
                int best_ps = 0;
                __m256d best_bg = _mm256_setzero_pd();

                __m256d av = a_vec[opt];
                __m256d inv_av = inv_a_vec[opt];
                __m256d hmask = has_bg_mask[opt];

                for (int ps = 0; ps < n_ps; ps++) {
                    int cnt = valid_cnt[(lt * NUM_OPTIONS + opt) * n_ps + ps];
                    if (cnt == 0) continue;
                    const int *slist = valid_si + (((lt * NUM_OPTIONS + opt) * n_ps + ps) * n_shades);
                    __m256d cv = _mm256_loadu_pd(c_in + (ps * NUM_OPTIONS + opt) * 4);
                    __m256d tmc = _mm256_sub_pd(tv, cv);
                    __m256d idl = _mm256_mul_pd(tmc, inv_av);

                    for (int k = 0; k < cnt; k++) {
                        int si = slist[k];
                        double sp = spen[si];
                        if (sp > best_err) continue;
                        __m256d bv = _mm256_set1_pd(b_arr[si]);
                        __m256d lov = _mm256_set1_pd(lo_arr[si]);
                        __m256d hiv = _mm256_set1_pd(hi_arr[si]);
                        __m256d ideal = _mm256_blendv_pd(bv, idl, hmask);
                        __m256d bg = _mm256_min_pd(_mm256_max_pd(ideal, lov), hiv);
                        __m256d diff = _mm256_fnmadd_pd(av, bg, tmc);
                        double err = 0.25 * hsum256_pd(_mm256_mul_pd(diff, diff)) + sp;
                        if (err < best_err ||
                            (err == best_err && (si < best_si || (si == best_si && ps < best_ps)))) {
                            best_err = err;
                            best_si = si;
                            best_ps = ps;
                            best_bg = bg;
                        }
                    }
                }
                b_out[opt] = best_err;
                ps_out[opt] = best_ps;
                _mm256_storeu_pd(bg_out + opt * 4, best_bg);
            }
        }
        free(spen);
    }

    free(base_lo);
    free(base_hi);
    free(valid_cnt);
    free(valid_si);
}

/* ============================================================================
 * 2. Chess bitboard legality & free-form board synthesis
 * ============================================================================ */

#define BB_LIGHT_SQUARES 0x55aa55aa55aa55aaULL
#define BB_DARK_SQUARES  0xaa55aa55aa55aa55ULL
#define BB_BACKRANKS     0xff000000000000ffULL

static uint64_t KNIGHT_ATT[64];
static uint64_t KING_ATT[64];
static uint64_t WPAWN_ATT[64]; /* squares a white pawn on sq attacks */
static uint64_t BPAWN_ATT[64]; /* squares a black pawn on sq attacks */
/* Directions: 0=N(+8), 1=NE(+9), 2=E(+1), 3=NW(+7), 4=S(-8), 5=SW(-9), 6=W(-1), 7=SE(-7) */
static uint64_t RAY_DIR[8][64];
static uint64_t RAY_BETWEEN[64][64]; /* matches python-chess chess.ray(a, b) */
static int TABLES_INIT = 0;

static void init_chess_tables(void) {
    if (TABLES_INIT) return;
    static const int kn_dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    static const int kn_df[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    static const int dir_dr[8] = {1, 1, 0, 1, -1, -1, 0, -1};
    static const int dir_df[8] = {0, 1, 1, -1, 0, -1, -1, 1};

    for (int sq = 0; sq < 64; sq++) {
        int r = sq >> 3, f = sq & 7;
        uint64_t ka = 0, na = 0, wp = 0, bp = 0;
        for (int dr = -1; dr <= 1; dr++) {
            for (int df = -1; df <= 1; df++) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr, nf = f + df;
                if ((unsigned)nr < 8 && (unsigned)nf < 8) ka |= 1ULL << (nr * 8 + nf);
            }
        }
        for (int i = 0; i < 8; i++) {
            int nr = r + kn_dr[i], nf = f + kn_df[i];
            if ((unsigned)nr < 8 && (unsigned)nf < 8) na |= 1ULL << (nr * 8 + nf);
        }
        if (r + 1 < 8) {
            if (f > 0) wp |= 1ULL << ((r + 1) * 8 + (f - 1));
            if (f < 7) wp |= 1ULL << ((r + 1) * 8 + (f + 1));
        }
        if (r - 1 >= 0) {
            if (f > 0) bp |= 1ULL << ((r - 1) * 8 + (f - 1));
            if (f < 7) bp |= 1ULL << ((r - 1) * 8 + (f + 1));
        }
        KING_ATT[sq] = ka;
        KNIGHT_ATT[sq] = na;
        WPAWN_ATT[sq] = wp;
        BPAWN_ATT[sq] = bp;

        for (int d = 0; d < 8; d++) {
            uint64_t ray = 0;
            int nr = r + dir_dr[d], nf = f + dir_df[d];
            while ((unsigned)nr < 8 && (unsigned)nf < 8) {
                ray |= 1ULL << (nr * 8 + nf);
                nr += dir_dr[d];
                nf += dir_df[d];
            }
            RAY_DIR[d][sq] = ray;
        }
    }

    for (int a = 0; a < 64; a++) {
        int ar = a >> 3, af = a & 7;
        for (int b = 0; b < 64; b++) {
            if (a == b) {
                RAY_BETWEEN[a][b] = 0ULL;
                continue;
            }
            int br = b >> 3, bf = b & 7;
            int dr = br - ar, df = bf - af;
            int sr = 0, sf = 0;
            if (dr == 0) {
                sf = df > 0 ? 1 : -1;
            } else if (df == 0) {
                sr = dr > 0 ? 1 : -1;
            } else if (dr == df) {
                sr = dr > 0 ? 1 : -1;
                sf = sr;
            } else if (dr == -df) {
                sr = dr > 0 ? 1 : -1;
                sf = -sr;
            } else {
                RAY_BETWEEN[a][b] = 0ULL;
                continue;
            }
            uint64_t line = 0;
            int r = ar, f = af;
            while ((unsigned)r < 8 && (unsigned)f < 8) { line |= 1ULL << (r * 8 + f); r += sr; f += sf; }
            r = ar - sr; f = af - sf;
            while ((unsigned)r < 8 && (unsigned)f < 8) { line |= 1ULL << (r * 8 + f); r -= sr; f -= sf; }
            RAY_BETWEEN[a][b] = line;
        }
    }
    TABLES_INIT = 1;
}

static inline uint64_t rook_attacks(int sq, uint64_t occ) {
    uint64_t att = 0, b;
    /* positive dirs: 0(N), 2(E) -> lsb */
    uint64_t r0 = RAY_DIR[0][sq]; b = r0 & occ; att |= b ? (r0 ^ RAY_DIR[0][__builtin_ctzll(b)]) : r0;
    uint64_t r2 = RAY_DIR[2][sq]; b = r2 & occ; att |= b ? (r2 ^ RAY_DIR[2][__builtin_ctzll(b)]) : r2;
    /* negative dirs: 4(S), 6(W) -> msb */
    uint64_t r4 = RAY_DIR[4][sq]; b = r4 & occ; att |= b ? (r4 ^ RAY_DIR[4][63 - __builtin_clzll(b)]) : r4;
    uint64_t r6 = RAY_DIR[6][sq]; b = r6 & occ; att |= b ? (r6 ^ RAY_DIR[6][63 - __builtin_clzll(b)]) : r6;
    return att;
}

static inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    uint64_t att = 0, b;
    /* positive dirs: 1(NE), 3(NW) -> lsb */
    uint64_t r1 = RAY_DIR[1][sq]; b = r1 & occ; att |= b ? (r1 ^ RAY_DIR[1][__builtin_ctzll(b)]) : r1;
    uint64_t r3 = RAY_DIR[3][sq]; b = r3 & occ; att |= b ? (r3 ^ RAY_DIR[3][__builtin_ctzll(b)]) : r3;
    /* negative dirs: 5(SW), 7(SE) -> msb */
    uint64_t r5 = RAY_DIR[5][sq]; b = r5 & occ; att |= b ? (r5 ^ RAY_DIR[5][63 - __builtin_clzll(b)]) : r5;
    uint64_t r7 = RAY_DIR[7][sq]; b = r7 & occ; att |= b ? (r7 ^ RAY_DIR[7][63 - __builtin_clzll(b)]) : r7;
    return att;
}

/* White attackers to square sq */
static inline uint64_t white_attackers_to(int sq, uint64_t occ, const uint64_t bb[13]) {
    uint64_t att = 0;
    att |= BPAWN_ATT[sq] & bb[1];
    att |= KNIGHT_ATT[sq] & bb[2];
    att |= KING_ATT[sq] & bb[6];
    uint64_t diag = bb[3] | bb[5];
    if (diag) att |= bishop_attacks(sq, occ) & diag;
    uint64_t orth = bb[4] | bb[5];
    if (orth) att |= rook_attacks(sq, occ) & orth;
    return att;
}

/* Black attackers to square sq */
static inline uint64_t black_attackers_to(int sq, uint64_t occ, const uint64_t bb[13]) {
    uint64_t att = 0;
    att |= WPAWN_ATT[sq] & bb[7];
    att |= KNIGHT_ATT[sq] & bb[8];
    att |= KING_ATT[sq] & bb[12];
    uint64_t diag = bb[9] | bb[11];
    if (diag) att |= bishop_attacks(sq, occ) & diag;
    uint64_t orth = bb[10] | bb[11];
    if (orth) att |= rook_attacks(sq, occ) & orth;
    return att;
}

static inline int promotions_needed_white(const uint64_t bb[13]) {
    int q = __builtin_popcountll(bb[5]);
    int r = __builtin_popcountll(bb[4]);
    int n = __builtin_popcountll(bb[2]);
    uint64_t b = bb[3];
    int lb = __builtin_popcountll(b & BB_LIGHT_SQUARES);
    int db = __builtin_popcountll(b & BB_DARK_SQUARES);
    uint64_t p = bb[1];
    /* C1(2) dark walled by B2(9) & D2(11) */
    if (((p & ((1ULL << 9) | (1ULL << 11))) == ((1ULL << 9) | (1ULL << 11))) && !(b & (1ULL << 2))) db++;
    /* F1(5) light walled by E2(12) & G2(14) */
    if (((p & ((1ULL << 12) | (1ULL << 14))) == ((1ULL << 12) | (1ULL << 14))) && !(b & (1ULL << 5))) lb++;
    return (q > 1 ? q - 1 : 0) + (r > 2 ? r - 2 : 0) + (n > 2 ? n - 2 : 0)
         + (lb > 1 ? lb - 1 : 0) + (db > 1 ? db - 1 : 0);
}

static inline int promotions_needed_black(const uint64_t bb[13]) {
    int q = __builtin_popcountll(bb[11]);
    int r = __builtin_popcountll(bb[10]);
    int n = __builtin_popcountll(bb[8]);
    uint64_t b = bb[9];
    int lb = __builtin_popcountll(b & BB_LIGHT_SQUARES);
    int db = __builtin_popcountll(b & BB_DARK_SQUARES);
    uint64_t p = bb[7];
    /* C8(58) light walled by B7(49) & D7(51) */
    if (((p & ((1ULL << 49) | (1ULL << 51))) == ((1ULL << 49) | (1ULL << 51))) && !(b & (1ULL << 58))) lb++;
    /* F8(61) dark walled by E7(52) & G7(54) */
    if (((p & ((1ULL << 52) | (1ULL << 54))) == ((1ULL << 52) | (1ULL << 54))) && !(b & (1ULL << 61))) db++;
    return (q > 1 ? q - 1 : 0) + (r > 2 ? r - 2 : 0) + (n > 2 ? n - 2 : 0)
         + (lb > 1 ? lb - 1 : 0) + (db > 1 ? db - 1 : 0);
}

static inline int min_pawn_file_shifts(uint64_t pawns, int n_pawns) {
    if (n_pawns <= 1) return 0;
    /* Fast check: fold ranks onto file byte. If popcount == n_pawns, all files distinct => 0 shifts! */
    uint64_t fmask = pawns | (pawns >> 32);
    fmask |= fmask >> 16;
    fmask |= fmask >> 8;
    if (__builtin_popcount((unsigned)(fmask & 0xFF)) == n_pawns) return 0;

    int counts[8];
    uint64_t fa = 0x0101010101010101ULL;
    int files[8], k = 0;
    for (int f = 0; f < 8; f++) {
        int c = __builtin_popcountll(pawns & (fa << f));
        counts[f] = c;
        for (int t = 0; t < c; t++) files[k++] = f;
    }
    (void)counts;
    int prev[9];
    for (int j = 0; j < 9; j++) prev[j] = 0;
    for (int i = 0; i < k; i++) {
        int f = files[i];
        int cur[9];
        cur[0] = 1000;
        for (int j = 1; j < 9; j++) {
            int d = f - (j - 1);
            if (d < 0) d = -d;
            int cand = prev[j - 1] + d;
            cur[j] = cur[j - 1] < cand ? cur[j - 1] : cand;
        }
        for (int j = 0; j < 9; j++) prev[j] = cur[j];
    }
    return prev[8];
}

/* Exact check matching legality.realistic() + legality.is_legal() + chess.Board.status()
 * when castling_rights == 0 and ep_square == None.
 * If turn_out != NULL, writes side to move (1 = WHITE, 0 = BLACK) when legal. */
static inline int check_position_legal(const uint64_t bb[13], uint64_t occ_w, uint64_t occ_b,
                                       int max_promotions, int forced_turn, uint8_t *turn_out) {
    /* 1. Pawns on back rank */
    if ((bb[1] | bb[7]) & BB_BACKRANKS) return 0;

    /* 2. Exactly one king each */
    if (__builtin_popcountll(bb[6]) != 1 || __builtin_popcountll(bb[12]) != 1) return 0;
    int wk = __builtin_ctzll(bb[6]);
    int bk = __builtin_ctzll(bb[12]);

    /* 3. Kings not adjacent */
    if (KING_ATT[wk] & (1ULL << bk)) return 0;

    /* 4. Piece & pawn counts */
    int nw = __builtin_popcountll(occ_w);
    int nb = __builtin_popcountll(occ_b);
    if (nw > 16 || nb > 16) return 0;
    int nwp = __builtin_popcountll(bb[1]);
    int nbp = __builtin_popcountll(bb[7]);
    if (nwp > 8 || nbp > 8) return 0;

    /* 5. Promotions & realistic check */
    int pw = promotions_needed_white(bb);
    if (pw > max_promotions || nwp + pw > 8) return 0;
    int pb = promotions_needed_black(bb);
    if (pb > max_promotions || nbp + pb > 8) return 0;

    /* 6. Checkers & turn */
    uint64_t occ = occ_w | occ_b;
    uint64_t bk_att = white_attackers_to(bk, occ, bb);
    uint64_t wk_att = black_attackers_to(wk, occ, bb);
    uint8_t turn;
    if (forced_turn < 0) {
        /* legality.set_turn: BLACK if black king attacked by white, else WHITE */
        turn = bk_att ? 0 : 1;
    } else {
        turn = (uint8_t)forced_turn;
    }
    /* Side not to move cannot be in check (was_into_check) */
    if (turn == 1) {
        if (bk_att) return 0;
    } else {
        if (wk_att) return 0;
    }
    uint64_t checkers = (turn == 1) ? wk_att : bk_att;
    if (checkers) {
        int nc = __builtin_popcountll(checkers);
        if (nc > 2) return 0;
        if (nc == 2) {
            int s1 = __builtin_ctzll(checkers);
            int s2 = __builtin_ctzll(checkers & (checkers - 1));
            int ksq = (turn == 1) ? wk : bk;
            if (RAY_BETWEEN[s1][s2] & (1ULL << ksq)) return 0;
        }
    }

    /* 7. Pawn file shifts <= missing enemy pieces */
    if (nwp > 1 && min_pawn_file_shifts(bb[1], nwp) > 16 - nb) return 0;
    if (nbp > 1 && min_pawn_file_shifts(bb[7], nbp) > 16 - nw) return 0;

    if (turn_out) *turn_out = turn;
    return 1;
}

/* Batch verification for write() (forced_turn >= 0: 1=WHITE, 0=BLACK, -1=auto) */
int verify_boards_c(const uint8_t *opts_all, const int8_t *turns, int N, int max_promotions) {
    init_chess_tables();
    for (int i = 0; i < N; i++) {
        uint64_t bb[13] = {0};
        uint64_t occ_w = 0, occ_b = 0;
        const uint8_t *opts = opts_all + (size_t)i * 64;
        for (int sq = 0; sq < 64; sq++) {
            uint8_t o = opts[sq];
            if (o) {
                uint64_t bit = 1ULL << sq;
                bb[o] |= bit;
                if (o <= 6) occ_w |= bit;
                else occ_b |= bit;
            }
        }
        int ft = turns ? (int)turns[i] : -1;
        if (!check_position_legal(bb, occ_w, occ_b, max_promotions, ft, NULL)) return i;
    }
    return -1; /* all legal */
}

/* Fast deterministic PRNG (xoshiro256**) */
typedef struct {
    uint64_t s[4];
} rng_t;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s;
    uint64_t x = s[1] * 5;
    uint64_t res = ((x << 7) | (x >> 57)) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    return res;
}

static inline double rng_double(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int rng_int(rng_t *r, int n) {
    return (int)(((uint64_t)(uint32_t)rng_next(r) * (uint64_t)n) >> 32);
}

typedef struct {
    const double *cost; /* 64 * 13 */
    uint8_t opts[64];
    uint64_t bb[13];
    uint64_t occ_w, occ_b;
    uint8_t ranked[64][11];
    uint8_t occ_list[64];
    int8_t occ_pos[64];
    int n_occ;
    int max_promotions;
    uint8_t turn;
    rng_t rng;
} board_search_t;

static inline void bs_set(board_search_t *bs, int sq, uint8_t opt) {
    uint8_t old = bs->opts[sq];
    if (old == opt) return;
    uint64_t bit = 1ULL << sq;
    if (old) {
        bs->bb[old] ^= bit;
        if (old <= 6) bs->occ_w ^= bit;
        else bs->occ_b ^= bit;
        if (old != 6 && old != 12) {
            int pos = bs->occ_pos[sq];
            int last = bs->occ_list[--bs->n_occ];
            bs->occ_list[pos] = (uint8_t)last;
            bs->occ_pos[last] = (int8_t)pos;
            bs->occ_pos[sq] = -1;
        }
    }
    bs->opts[sq] = opt;
    if (opt) {
        bs->bb[opt] |= bit;
        if (opt <= 6) bs->occ_w |= bit;
        else bs->occ_b |= bit;
        if (opt != 6 && opt != 12) {
            bs->occ_pos[sq] = (int8_t)bs->n_occ;
            bs->occ_list[bs->n_occ++] = (uint8_t)sq;
        }
    }
}

static inline int bs_try1(board_search_t *bs, int sq, uint8_t opt) {
    uint8_t old = bs->opts[sq];
    bs_set(bs, sq, opt);
    uint8_t turn = 1;
    if (check_position_legal(bs->bb, bs->occ_w, bs->occ_b, bs->max_promotions, -1, &turn)) {
        bs->turn = turn;
        return 1;
    }
    bs_set(bs, sq, old);
    return 0;
}

static inline int bs_try2(board_search_t *bs, int sq1, uint8_t o1, int sq2, uint8_t o2) {
    uint8_t old1 = bs->opts[sq1], old2 = bs->opts[sq2];
    bs_set(bs, sq1, o1);
    bs_set(bs, sq2, o2);
    uint8_t turn = 1;
    if (check_position_legal(bs->bb, bs->occ_w, bs->occ_b, bs->max_promotions, -1, &turn)) {
        bs->turn = turn;
        return 1;
    }
    bs_set(bs, sq2, old2);
    bs_set(bs, sq1, old1);
    return 0;
}

typedef struct {
    double delta;
    uint8_t sq;
    uint8_t opt;
} cand_t;

static int cmp_cand(const void *a, const void *b) {
    double da = ((const cand_t *)a)->delta;
    double db = ((const cand_t *)b)->delta;
    return (da > db) - (da < db);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void bs_place_kings(board_search_t *bs) {
    /* Exact match to BoardSearch.place_kings */
    int wk_idx[64], bk_idx[64];
    double wk_val[64], bk_val[64];
    for (int sq = 0; sq < 64; sq++) {
        wk_idx[sq] = sq; bk_idx[sq] = sq;
        wk_val[sq] = bs->cost[sq * 13 + 6] - bs->cost[sq * 13 + 0];
        bk_val[sq] = bs->cost[sq * 13 + 12] - bs->cost[sq * 13 + 0];
    }
    /* Partial selection sort of top 16 */
    for (int i = 0; i < 16; i++) {
        int mw = i, mb = i;
        for (int j = i + 1; j < 64; j++) {
            if (wk_val[wk_idx[j]] < wk_val[wk_idx[mw]]) mw = j;
            if (bk_val[bk_idx[j]] < bk_val[bk_idx[mb]]) mb = j;
        }
        int tw = wk_idx[i]; wk_idx[i] = wk_idx[mw]; wk_idx[mw] = tw;
        int tb = bk_idx[i]; bk_idx[i] = bk_idx[mb]; bk_idx[mb] = tb;
    }
    double best = INFINITY;
    int bw = wk_idx[0], bb = bk_idx[1];
    for (int i = 0; i < 16; i++) {
        int w = wk_idx[i];
        int wr = w >> 3, wf = w & 7;
        for (int j = 0; j < 16; j++) {
            int b = bk_idx[j];
            int dr = (b >> 3) - wr; if (dr < 0) dr = -dr;
            int df = (b & 7) - wf; if (df < 0) df = -df;
            if (dr <= 1 && df <= 1) continue;
            double v = wk_val[w] + bk_val[b];
            if (v < best) { best = v; bw = w; bb = b; }
        }
    }
    bs_set(bs, bw, 6);
    bs_set(bs, bb, 12);
    bs->turn = 1;
}

static void bs_greedy(board_search_t *bs) {
    cand_t cands[64 * 6];
    for (;;) {
        int nc = 0;
        for (int sq = 0; sq < 64; sq++) {
            uint8_t cur = bs->opts[sq];
            if (cur == 6 || cur == 12) continue;
            double cur_c = bs->cost[sq * 13 + cur];
            for (int k = 0; k < 6; k++) {
                uint8_t o = bs->ranked[sq][k];
                double d = bs->cost[sq * 13 + o] - cur_c;
                if (d < 0.0) {
                    cands[nc++] = (cand_t){d, (uint8_t)sq, o};
                }
            }
        }
        if (nc == 0) return;
        qsort(cands, (size_t)nc, sizeof(cand_t), cmp_cand);
        int improved = 0;
        for (int i = 0; i < nc; i++) {
            int sq = cands[i].sq;
            uint8_t o = cands[i].opt;
            uint8_t cur = bs->opts[sq];
            if (cur != 6 && cur != 12 && bs->cost[sq * 13 + o] < bs->cost[sq * 13 + cur]) {
                improved |= bs_try1(bs, sq, o);
            }
        }
        if (!improved) return;
    }
}

static double bs_total(const board_search_t *bs) {
    double s = 0.0;
    for (int sq = 0; sq < 64; sq++) s += bs->cost[sq * 13 + bs->opts[sq]];
    return s;
}

static void bs_anneal(board_search_t *bs, int iters) {
    double gaps[64];
    for (int sq = 0; sq < 64; sq++) {
        gaps[sq] = bs->cost[sq * 13 + bs->ranked[sq][1]] - bs->cost[sq * 13 + bs->ranked[sq][0]];
    }
    qsort(gaps, 64, sizeof(double), cmp_double);
    double t0 = gaps[32] * 2.0;
    if (t0 < 1e-6) t0 = 1e-6;

    double best = bs_total(bs);
    double current = best;
    uint8_t best_opts[64];
    memcpy(best_opts, bs->opts, 64);

    /* Geometric cooling: temp = t0 * (0.01 ** (i / max(iters - 1, 1))) */
    double decay = (iters > 1) ? pow(0.01, 1.0 / (double)(iters - 1)) : 1.0;
    double temp = t0;

    for (int i = 0; i < iters; i++) {
        double r = rng_double(&bs->rng);
        if (r < 0.6) {
            int sq = rng_int(&bs->rng, 64);
            uint8_t cur = bs->opts[sq];
            if (cur != 6 && cur != 12) {
                uint8_t o = bs->ranked[sq][rng_int(&bs->rng, 4)];
                if (o != cur) {
                    double d = bs->cost[sq * 13 + o] - bs->cost[sq * 13 + cur];
                    if (d <= 0.0 || rng_double(&bs->rng) < exp(-d / temp)) {
                        if (bs_try1(bs, sq, o)) {
                            current += d;
                            if (current < best - 1e-9) {
                                best = current;
                                memcpy(best_opts, bs->opts, 64);
                            }
                        }
                    }
                }
            }
        } else if (r < 0.8) {
            int a = rng_int(&bs->rng, 64);
            int b = rng_int(&bs->rng, 64);
            uint8_t oa = bs->opts[a], ob = bs->opts[b];
            if (oa != ob) {
                double d = (bs->cost[a * 13 + ob] - bs->cost[a * 13 + oa])
                         + (bs->cost[b * 13 + oa] - bs->cost[b * 13 + ob]);
                if (d <= 0.0 || rng_double(&bs->rng) < exp(-d / temp)) {
                    if (bs_try2(bs, a, ob, b, oa)) {
                        current += d;
                        if (current < best - 1e-9) {
                            best = current;
                            memcpy(best_opts, bs->opts, 64);
                        }
                    }
                }
            }
        } else {
            if (bs->n_occ > 0) {
                int a = bs->occ_list[rng_int(&bs->rng, bs->n_occ)];
                int b = rng_int(&bs->rng, 64);
                uint8_t ob = bs->opts[b];
                if (a != b && ob != 6 && ob != 12) {
                    uint8_t oa = bs->opts[a];
                    uint8_t nb = bs->ranked[b][rng_int(&bs->rng, 4)];
                    double d = (bs->cost[a * 13 + 0] - bs->cost[a * 13 + oa])
                             + (bs->cost[b * 13 + nb] - bs->cost[b * 13 + ob]);
                    if (d <= 0.0 || rng_double(&bs->rng) < exp(-d / temp)) {
                        if (bs_try2(bs, a, 0, b, nb)) {
                            current += d;
                            if (current < best - 1e-9) {
                                best = current;
                                memcpy(best_opts, bs->opts, 64);
                            }
                        }
                    }
                }
            }
        }
        temp *= decay;
    }

    /* Restore best_opts */
    for (int sq = 0; sq < 64; sq++) bs_set(bs, sq, best_opts[sq]);
    check_position_legal(bs->bb, bs->occ_w, bs->occ_b, bs->max_promotions, -1, &bs->turn);
}

void synthesize_boards_c(
    const double *tables,   /* (N, 64, 13) */
    const uint64_t *seeds,  /* (N,) */
    int N, int iters, int max_promotions, int workers,
    uint8_t *out_opts,      /* (N, 64) */
    uint8_t *out_turn,      /* (N,) 1=WHITE, 0=BLACK */
    double *out_err         /* (N,) */
) {
    init_chess_tables();
    static const uint8_t NON_KING[11] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11};

    int nt = workers > 0 ? workers : omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int idx = 0; idx < N; idx++) {
        board_search_t bs;
        memset(&bs, 0, sizeof(bs));
        bs.cost = tables + (size_t)idx * 64 * 13;
        bs.max_promotions = max_promotions;
        memset(bs.occ_pos, -1, 64);
        rng_seed(&bs.rng, seeds[idx]);

        /* Rank non-king options per square */
        for (int sq = 0; sq < 64; sq++) {
            uint8_t *rk = bs.ranked[sq];
            memcpy(rk, NON_KING, 11);
            const double *csq = bs.cost + sq * 13;
            for (int i = 1; i < 11; i++) {
                uint8_t key = rk[i];
                double kv = csq[key];
                int j = i - 1;
                while (j >= 0 && csq[rk[j]] > kv) {
                    rk[j + 1] = rk[j];
                    j--;
                }
                rk[j + 1] = key;
            }
        }

        bs_place_kings(&bs);
        bs_greedy(&bs);
        bs_anneal(&bs, iters);
        bs_greedy(&bs);

        memcpy(out_opts + (size_t)idx * 64, bs.opts, 64);
        out_turn[idx] = bs.turn;
        out_err[idx] = bs_total(&bs);
    }
}

/* ============================================================================
 * 3. Direct RGB tile renderer with scaling and grid lines
 * ============================================================================ */

static inline uint8_t clamp_u8(double x) {
    int v = (int)lrint(x);
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static inline void shade_rgb(const double base_rgb[3], double base_lum, double lum, uint8_t out[3]) {
    if (lum >= base_lum) {
        double denom = 255.0 - base_lum;
        if (denom < 1e-9) denom = 1e-9;
        double f = (lum - base_lum) / denom;
        for (int c = 0; c < 3; c++) out[c] = clamp_u8(base_rgb[c] + (255.0 - base_rgb[c]) * f);
    } else {
        double denom = base_lum > 1e-9 ? base_lum : 1e-9;
        double f = lum / denom;
        for (int c = 0; c < 3; c++) out[c] = clamp_u8(base_rgb[c] * f);
    }
}

void render_c(
    int H, int W, int n, int n_ps,
    const uint8_t *grid,        /* (H, W) option 0..12 */
    const uint8_t *ps_sel,      /* (H, W) selected piece_shade */
    const double *bg_sel,       /* (H, W, 4) selected background lum */
    const uint8_t *light,       /* (H, W) 0 or 1 */
    const uint8_t *palette_rgb, /* (n_ps, 13, n, n, 3) */
    const uint8_t *palette_mask,/* (13, n, n) */
    const uint8_t *qmap,        /* (n, n) */
    const double *theme_colors, /* (2, 3): dark, light */
    int scale, int grid_px,
    const double *grid_color,   /* (3,) */
    double grid_opacity,
    uint8_t *out,               /* (out_h, out_w, 3) */
    int out_h, int out_w
) {
    (void)n_ps;
    double dark_lum = theme_colors[0] * 0.299 + theme_colors[1] * 0.587 + theme_colors[2] * 0.114;
    double light_lum = theme_colors[3] * 0.299 + theme_colors[4] * 0.587 + theme_colors[5] * 0.114;
    int bh = H / 8, bw = W / 8;
    int sq_px = n * scale;
    int board_px = 8 * sq_px;
    int g = grid_px > 0 ? grid_px : 0;
    size_t row_stride = (size_t)out_w * 3;
    int nn = n * n;

    #pragma omp parallel for schedule(static) collapse(2)
    for (int br = 0; br < bh; br++) {
        for (int bc = 0; bc < bw; bc++) {
            int y_board = g + br * (board_px + g);
            int x_board = g + bc * (board_px + g);
            for (int sr = 0; sr < 8; sr++) {
                int r_idx = br * 8 + sr;
                int y0 = y_board + sr * sq_px;
                for (int sc = 0; sc < 8; sc++) {
                    int c_idx = bc * 8 + sc;
                    int x0 = x_board + sc * sq_px;
                    size_t cell = (size_t)r_idx * W + c_idx;
                    int opt = grid[cell];
                    int ps = ps_sel[cell];
                    int lt = light[cell];
                    const double *base_c = lt ? (theme_colors + 3) : theme_colors;
                    double base_l = lt ? light_lum : dark_lum;
                    const double *bg4 = bg_sel + cell * 4;
                    uint8_t qrgb[4][3];
                    for (int q = 0; q < 4; q++) shade_rgb(base_c, base_l, bg4[q], qrgb[q]);

                    const uint8_t *pmask = palette_mask + (size_t)opt * nn;
                    const uint8_t *prgb = palette_rgb + ((size_t)(ps * NUM_OPTIONS + opt) * nn) * 3;

                    if (scale == 1) {
                        for (int py = 0; py < n; py++) {
                            uint8_t *dst = out + (size_t)(y0 + py) * row_stride + (size_t)x0 * 3;
                            const uint8_t *mr = pmask + py * n;
                            const uint8_t *qr = qmap + py * n;
                            const uint8_t *pr = prgb + (size_t)py * n * 3;
                            for (int px = 0; px < n; px++) {
                                const uint8_t *src = mr[px] ? (pr + px * 3) : qrgb[qr[px]];
                                dst[px * 3 + 0] = src[0];
                                dst[px * 3 + 1] = src[1];
                                dst[px * 3 + 2] = src[2];
                            }
                        }
                    } else {
                        for (int py = 0; py < n; py++) {
                            const uint8_t *mr = pmask + py * n;
                            const uint8_t *qr = qmap + py * n;
                            const uint8_t *pr = prgb + (size_t)py * n * 3;
                            uint8_t *dst0 = out + (size_t)(y0 + py * scale) * row_stride + (size_t)x0 * 3;
                            for (int px = 0; px < n; px++) {
                                const uint8_t *src = mr[px] ? (pr + px * 3) : qrgb[qr[px]];
                                for (int sx = 0; sx < scale; sx++) {
                                    uint8_t *d = dst0 + (size_t)(px * scale + sx) * 3;
                                    d[0] = src[0]; d[1] = src[1]; d[2] = src[2];
                                }
                            }
                            for (int sy = 1; sy < scale; sy++) {
                                memcpy(out + (size_t)(y0 + py * scale + sy) * row_stride + (size_t)x0 * 3,
                                       dst0, (size_t)sq_px * 3);
                            }
                        }
                    }
                }
            }
        }
    }

    if (g > 0) {
        double a = grid_opacity;
        double ia = 1.0 - a;
        double gc[3] = {a * grid_color[0], a * grid_color[1], a * grid_color[2]};

        /* Vertical separator lines first (matches engine.py) */
        for (int i = 0; i <= bw; i++) {
            int x = i * (board_px + g);
            int has_l = i > 0;
            int has_r = i < bw;
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < out_h; y++) {
                uint8_t *row = out + (size_t)y * row_stride;
                uint8_t col_rgb[3];
                if (has_l && has_r) {
                    const uint8_t *pl = row + (size_t)(x - 1) * 3;
                    const uint8_t *pr = row + (size_t)(x + g) * 3;
                    for (int c = 0; c < 3; c++)
                        col_rgb[c] = clamp_u8(ia * 0.5 * (pl[c] + pr[c]) + gc[c]);
                } else if (has_l) {
                    const uint8_t *pl = row + (size_t)(x - 1) * 3;
                    for (int c = 0; c < 3; c++) col_rgb[c] = clamp_u8(ia * pl[c] + gc[c]);
                } else {
                    const uint8_t *pr = row + (size_t)(x + g) * 3;
                    for (int c = 0; c < 3; c++) col_rgb[c] = clamp_u8(ia * pr[c] + gc[c]);
                }
                for (int dx = 0; dx < g; dx++) {
                    uint8_t *d = row + (size_t)(x + dx) * 3;
                    d[0] = col_rgb[0]; d[1] = col_rgb[1]; d[2] = col_rgb[2];
                }
            }
        }

        /* Horizontal separator lines blend over the crossings */
        for (int i = 0; i <= bh; i++) {
            int y = i * (board_px + g);
            int has_u = i > 0;
            int has_d = i < bh;
            const uint8_t *ru = has_u ? (out + (size_t)(y - 1) * row_stride) : NULL;
            const uint8_t *rd = has_d ? (out + (size_t)(y + g) * row_stride) : NULL;
            uint8_t *dst0 = out + (size_t)y * row_stride;
            #pragma omp parallel for schedule(static)
            for (int x = 0; x < out_w; x++) {
                size_t off = (size_t)x * 3;
                if (has_u && has_d) {
                    for (int c = 0; c < 3; c++)
                        dst0[off + c] = clamp_u8(ia * 0.5 * (ru[off + c] + rd[off + c]) + gc[c]);
                } else if (has_u) {
                    for (int c = 0; c < 3; c++) dst0[off + c] = clamp_u8(ia * ru[off + c] + gc[c]);
                } else {
                    for (int c = 0; c < 3; c++) dst0[off + c] = clamp_u8(ia * rd[off + c] + gc[c]);
                }
            }
            for (int dy = 1; dy < g; dy++) {
                memcpy(out + (size_t)(y + dy) * row_stride, dst0, row_stride);
            }
        }
    }
}
