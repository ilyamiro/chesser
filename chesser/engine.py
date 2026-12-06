"""Image -> grid of chessboards, each square an n x n tile (8 by default)."""

import ctypes
import functools
import math
import os
import random
import struct
import subprocess
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import chess
import numpy as np
from PIL import Image

from . import legality
from .config import cache_dir
from .sprites import NUM_OPTIONS, OUTLINE_LUM, THEMES, luminance, option_piece, piece_layers, shade

HERE = Path(__file__).parent


@functools.cache
def _load_fast_kernel():
    """Compile (when fast.c changed) and load the native OpenMP/AVX2 engine kernel."""
    src, lib = HERE / "fast.c", cache_dir() / "_fast.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        tmp = lib.with_suffix(f".tmp.{os.getpid()}.so")
        cmd = ["cc", "-O3", "-mavx2", "-mfma", "-mbmi2", "-mpopcnt", "-fopenmp",
               "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"]
        subprocess.run(cmd, check=True)
        os.replace(tmp, lib)
    so = ctypes.CDLL(str(lib))
    p, i32, f64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    so.quadrant_means_u8.restype = None
    so.quadrant_means_u8.argtypes = [p, p, i32, i32, i32, p, p]
    so.quadrant_means_f64.restype = None
    so.quadrant_means_f64.argtypes = [p, i32, i32, i32, p, p]
    so.square_costs_c.restype = None
    so.square_costs_c.argtypes = [p, p, p, i32, i32, i32, i32, p, p, f64, f64, p, p, p, p, p, p]
    so.synthesize_boards_c.restype = None
    so.synthesize_boards_c.argtypes = [p, p, i32, i32, i32, i32, p, p, p]
    so.verify_boards_c.restype = i32
    so.verify_boards_c.argtypes = [p, p, i32, i32]
    so.render_c.restype = None
    so.render_c.argtypes = [i32, i32, i32, i32, p, p, p, p, p, p, p, p, i32, i32, p, f64, p, i32, i32]
    return so

KINGS = (6, 12)
NON_KING = [o for o in range(NUM_OPTIONS) if o not in KINGS]


def quadrant_map(n):
    """(n, n) quadrant index of each pixel: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right."""
    half = np.arange(n) >= n // 2
    return half[:, None] * 2 + half[None, :]


class Palette:
    """Pieces and square shades for a theme, plus what matching needs to know about them.

    A square's background is a base shade (one of `shades` levels in its band)
    with each 2x2 quadrant shifted by up to +-spread, so squares carry a little
    gradient while staying inside their band. Pieces are drawn on top.
    """

    def __init__(self, theme="mono", square_size=8, shades=12, light_band=(150, 235), dark_band=(25, 110),
                 piece_shades=5, white_band=(170, 255), black_band=(0, 85), min_contrast=30, spread=10):
        n = self.n = square_size
        self.theme = THEMES[theme]
        self.spread = spread
        self.bands = np.array([dark_band, light_band], dtype=np.float64)  # [square is light]
        self.bases = np.stack([np.linspace(*dark_band, shades), np.linspace(*light_band, shades)])
        self.rgb, lum, self.mask, fill = piece_layers(theme, n, piece_shades, white_band, black_band)
        self.qmap = quadrant_map(n)
        npix = np.bincount(self.qmap.ravel(), minlength=4)
        q1h = np.eye(4)[self.qmap]  # (n, n, 4)
        # Quadrant mean = a * background + c, per (piece shade, option, quadrant).
        self.a = np.einsum("oij,ijq->oq", ~self.mask, q1h) / npix
        self.c = np.einsum("poij,ijq->poq", lum * self.mask, q1h) / npix

        # Readability: the silhouette (outline or fill) must stand out from the square.
        b = self.bases[:, :, None, None]
        contrast = np.maximum(abs(OUTLINE_LUM - b), abs(fill[None, None] - b))  # (2, shades, P, 13)
        contrast[..., 0] = np.inf
        valid = contrast >= min_contrast
        for light in (0, 1):
            for opt in range(1, NUM_OPTIONS):
                if not valid[light, ..., opt].any():
                    valid[light, ..., opt].flat[contrast[light, ..., opt].argmax()] = True
        self.valid = valid

        # Darkest and brightest square averages the tiles can produce.
        am, cm = self.a.mean(1), self.c.mean(2)  # (13,), (P, 13)
        means = am[None, None, None, :, None] * self.bands[:, None, None, None, :] + cm[None, None, :, :, None]
        ok = valid.any(1)[:, None, :, :, None]
        self.tone_range = means[np.broadcast_to(ok, means.shape)].min(), means[np.broadcast_to(ok, means.shape)].max()


def cropped_fraction(w, h, boards_wide, boards_high):
    """Share of the picture lost when centre-cropping it to the grid's aspect ratio."""
    a, t = w / h, boards_wide / boards_high
    return 1 - min(a, t) / max(a, t)


def load_target(path, boards_wide, boards_high=None, square_size=8):
    """Load an image cropped (never stretched) to a whole number of boards.

    Without boards_high, both neighbouring board counts are tried and the one
    that crops away the least of the picture wins. The crop is centred and done
    at full resolution, before downscaling.
    """
    img = Image.open(path)
    w, h = img.size
    if boards_high is None:
        exact = boards_wide * h / w
        options = {max(1, math.floor(exact)), max(1, math.ceil(exact))}
        boards_high = min(options, key=lambda bh: cropped_fraction(w, h, boards_wide, bh))
    board_px = 8 * square_size
    out_w, out_h = boards_wide * board_px, boards_high * board_px
    # Ask JPEG decoder for luma directly (skips chroma decoding, optionally IDCT-downscales).
    if img.format == "JPEG":
        img.draft("L", (out_w, out_h))
    img = img.convert("L")
    w2, h2 = img.size
    t = boards_wide / boards_high
    cw, ch = (round(h2 * t), h2) if w2 / h2 > t else (w2, round(w2 / t))
    left, top = (w2 - cw) // 2, (h2 - ch) // 2
    img = img.crop((left, top, left + cw, top + ch))
    img = img.resize((out_w, out_h), Image.LANCZOS)
    return np.asarray(img), boards_high, cropped_fraction(w, h, boards_wide, boards_high)


def fit_contrast_lut(target_u8, palette, low_pct=1.0, high_pct=99.0):
    """256-entry float64 LUT stretching a uint8 image's tones onto palette.tone_range."""
    hist = np.bincount(target_u8.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    n = cdf[-1]
    lo = float(np.searchsorted(cdf, (low_pct / 100.0) * n))
    hi = float(np.searchsorted(cdf, (high_pct / 100.0) * n))
    t = np.clip((np.arange(256, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    t_lo, t_hi = palette.tone_range
    return np.ascontiguousarray(t_lo + t * (t_hi - t_lo), dtype=np.float64)


def fit_contrast(target, palette, low_pct=1.0, high_pct=99.0):
    """Stretch the image's tones onto the range the tiles can actually reproduce."""
    if target.dtype == np.uint8:
        return fit_contrast_lut(target, palette, low_pct, high_pct)[target]
    lo, hi = np.percentile(target, [low_pct, high_pct])
    t = np.clip((target - lo) / max(hi - lo, 1e-9), 0, 1)
    lo, hi = palette.tone_range
    return lo + t * (hi - lo)


def light_mask(rows, cols):
    """1 where an image-grid square is a light square (a1, bottom-left of each board, is dark)."""
    r, c = np.mgrid[0:rows, 0:cols]
    return ((c % 8) + (7 - r % 8)) % 2


class Choice:
    """Per image square and option: best piece shade and per-quadrant background luminance."""

    def __init__(self, piece_shade, background):
        self.piece_shade = piece_shade  # (H, W, 13)
        self.background = background    # (H, W, 13, 4)


def board_blur(values, sigma):
    """Gaussian blur of a (H, W) per-square map, separately inside each 8x8 board."""
    if sigma <= 0:
        return values
    H, W = values.shape
    r = max(1, int(np.ceil(2.5 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    v = values.reshape(H // 8, 8, W // 8, 8)
    for axis in (1, 3):
        pad = [(0, 0)] * 4
        pad[axis] = (r, r)
        p = np.pad(v, pad, mode="reflect" if r < 8 else "edge")
        v = sum(w * np.take(p, np.arange(i, i + 8), axis=axis) for i, w in enumerate(k))
    return v.reshape(H, W)


def square_costs(target, palette, smooth=0.5, smooth_radius=1.5, lut=None):
    """Per-square cost of every option, already minimised over all shading.

    Returns cost (H, W, 13), a Choice, and the light mask (H, W), where H, W
    count squares. If `lut` (256-entry float64) is given and `target` is uint8,
    contrast mapping is fused directly into quadrant averaging.
    """
    n = palette.n
    H, W = target.shape[0] // n, target.shape[1] // n
    kernel = _load_fast_kernel()
    qmap_u8 = np.ascontiguousarray(palette.qmap, dtype=np.uint8)
    T = np.empty((H, W, 4), dtype=np.float64)
    if target.dtype == np.uint8:
        t_u8 = np.ascontiguousarray(target, dtype=np.uint8)
        lut_c = np.ascontiguousarray(lut if lut is not None else np.arange(256, dtype=np.float64), dtype=np.float64)
        kernel.quadrant_means_u8(t_u8.ctypes.data, lut_c.ctypes.data, H, W, n, qmap_u8.ctypes.data, T.ctypes.data)
    else:
        t_f64 = np.ascontiguousarray(target, dtype=np.float64)
        kernel.quadrant_means_f64(t_f64.ctypes.data, H, W, n, qmap_u8.ctypes.data, T.ctypes.data)

    light = light_mask(H, W)
    light_u8 = np.ascontiguousarray(light, dtype=np.uint8)
    band = palette.bands[light]  # (H, W, 2)
    reference = np.ascontiguousarray(
        np.clip(board_blur(T.mean(-1), smooth_radius), band[..., 0], band[..., 1]),
        dtype=np.float64,
    )
    bases = np.ascontiguousarray(palette.bases, dtype=np.float64)
    bands = np.ascontiguousarray(palette.bands, dtype=np.float64)
    a_c = np.ascontiguousarray(palette.a, dtype=np.float64)
    c_c = np.ascontiguousarray(palette.c, dtype=np.float64)
    valid_c = np.ascontiguousarray(palette.valid, dtype=np.uint8)

    best = np.empty((H, W, NUM_OPTIONS), dtype=np.float64)
    best_ps = np.empty((H, W, NUM_OPTIONS), dtype=np.int64)
    best_bg = np.empty((H, W, NUM_OPTIONS, 4), dtype=np.float64)
    kernel.square_costs_c(
        T.ctypes.data, reference.ctypes.data, light_u8.ctypes.data,
        H, W, bases.shape[1], len(palette.c),
        bases.ctypes.data, bands.ctypes.data,
        float(palette.spread), float(smooth),
        a_c.ctypes.data, c_c.ctypes.data, valid_c.ctypes.data,
        best.ctypes.data, best_ps.ctypes.data, best_bg.ctypes.data,
    )
    return best, Choice(best_ps, best_bg), light


def board_cost(cost, br, bc):
    """Slice one board's (64, 13) cost table, indexed by chess square (a1 = 0)."""
    block = cost[br * 8:(br + 1) * 8, bc * 8:(bc + 1) * 8]
    return block[::-1].reshape(64, NUM_OPTIONS)


def opts_to_board(opts, turn=None):
    board = chess.Board(None)
    for sq, opt in enumerate(opts):
        if opt:
            board.set_piece_at(sq, option_piece(opt))
    if turn is None:
        legality.set_turn(board)
    else:
        board.turn = turn
    return board


class BoardSearch:
    """Local search over one board that only ever visits legal positions."""

    def __init__(self, cost, seed, max_promotions=8):
        self.cost = cost.tolist()
        self.max_promotions = max_promotions
        self.rng = random.Random(seed)
        self.board = chess.Board(None)
        self.opts = [0] * 64
        # For each square, options ranked best-first (kings are only moved by swaps).
        self.ranked = [sorted(NON_KING, key=lambda o, sq=sq: self.cost[sq][o]) for sq in range(64)]

    def total(self):
        return sum(self.cost[sq][o] for sq, o in enumerate(self.opts))

    def _set(self, sq, opt):
        self.opts[sq] = opt
        if opt:
            self.board.set_piece_at(sq, option_piece(opt))
        else:
            self.board.remove_piece_at(sq)

    def try_changes(self, changes):
        """Apply [(square, option)] if the result is legal; return whether it was kept."""
        old = [(sq, self.opts[sq]) for sq, _ in changes]
        for sq, opt in changes:
            self._set(sq, opt)
        legality.set_turn(self.board)
        if legality.realistic(self.board, self.max_promotions) and legality.is_legal(self.board):
            return True
        for sq, opt in reversed(old):
            self._set(sq, opt)
        return False

    def place_kings(self):
        c = self.cost
        wk = sorted(range(64), key=lambda sq: c[sq][6] - c[sq][0])[:16]
        bk = sorted(range(64), key=lambda sq: c[sq][12] - c[sq][0])[:16]
        pairs = [(c[w][6] - c[w][0] + c[b][12] - c[b][0], w, b)
                 for w in wk for b in bk if chess.square_distance(w, b) > 1]
        _, w, b = min(pairs)
        self._set(w, 6)
        self._set(b, 12)

    def delta(self, changes):
        return sum(self.cost[sq][o] - self.cost[sq][self.opts[sq]] for sq, o in changes)

    def greedy(self):
        while True:
            cands = sorted(
                (self.cost[sq][o] - self.cost[sq][self.opts[sq]], sq, o)
                for sq in range(64) if self.opts[sq] not in KINGS
                for o in self.ranked[sq][:6] if self.cost[sq][o] < self.cost[sq][self.opts[sq]])
            improved = False
            for _, sq, o in cands:
                if self.opts[sq] not in KINGS and self.cost[sq][o] < self.cost[sq][self.opts[sq]]:
                    improved |= self.try_changes([(sq, o)])
            if not improved:
                return

    def propose(self):
        rng, opts = self.rng, self.opts
        r = rng.random()
        if r < 0.6:
            sq = rng.randrange(64)
            if opts[sq] in KINGS:
                return None
            o = rng.choice(self.ranked[sq][:4])
            return [(sq, o)] if o != opts[sq] else None
        if r < 0.8:
            a, b = rng.randrange(64), rng.randrange(64)
            return [(a, opts[b]), (b, opts[a])] if opts[a] != opts[b] else None
        # Move material: empty one square and fill another (frees piece budget).
        occupied = [sq for sq in range(64) if opts[sq] and opts[sq] not in KINGS]
        if not occupied:
            return None
        a, b = rng.choice(occupied), rng.randrange(64)
        if a == b or opts[b] in KINGS:
            return None
        return [(a, 0), (b, rng.choice(self.ranked[b][:4]))]

    def anneal(self, iters):
        gaps = sorted(self.cost[sq][self.ranked[sq][1]] - self.cost[sq][self.ranked[sq][0]] for sq in range(64))
        t0 = max(gaps[32] * 2, 1e-6)
        best, best_opts = self.total(), list(self.opts)
        current = best
        for i in range(iters):
            temp = t0 * (0.01 ** (i / max(iters - 1, 1)))
            changes = self.propose()
            if not changes:
                continue
            d = self.delta(changes)
            if d > 0 and self.rng.random() >= math.exp(-d / temp):
                continue
            if self.try_changes(changes):
                current += d
                if current < best - 1e-9:
                    best, best_opts = current, list(self.opts)
        self.board = opts_to_board(best_opts)
        self.opts = list(best_opts)


def synthesize(args):
    cost, seed, iters, max_promotions = args
    search = BoardSearch(cost, seed, max_promotions)
    search.place_kings()
    search.greedy()
    search.anneal(iters)
    search.greedy()
    return search.opts, search.total()


def synthesize_all_fast(cost, boards_high, boards_wide, iters, seed, workers, max_promotions=1):
    """Run native OpenMP free-form board synthesis. Returns (opts_u8 (N,64), turns (N,), errs (N,))."""
    bh, bw = boards_high, boards_wide
    # Slice all (bh*bw, 64, 13) board tables in one vectorized reshape (a1 = 0, flipped rank).
    tables = np.ascontiguousarray(
        cost.reshape(bh, 8, bw, 8, NUM_OPTIONS).transpose(0, 2, 1, 3, 4)[:, :, ::-1, :, :].reshape(bh * bw, 64, NUM_OPTIONS),
        dtype=np.float64,
    )
    seeds = np.array(
        [seed * 100003 + br * 1000 + bc for br in range(bh) for bc in range(bw)],
        dtype=np.uint64,
    )
    N = bh * bw
    out_opts = np.empty((N, 64), dtype=np.uint8)
    out_turn = np.empty(N, dtype=np.uint8)
    out_err = np.empty(N, dtype=np.float64)
    kernel = _load_fast_kernel()
    kernel.synthesize_boards_c(
        tables.ctypes.data, seeds.ctypes.data, N, int(iters), int(max_promotions),
        int(workers) if workers else 0,
        out_opts.ctypes.data, out_turn.ctypes.data, out_err.ctypes.data,
    )
    return out_opts, out_turn, out_err


def synthesize_all(cost, boards_high, boards_wide, iters, seed, workers, max_promotions=1):
    out_opts, _, out_err = synthesize_all_fast(cost, boards_high, boards_wide, iters, seed, workers, max_promotions)
    return [(out_opts[i].tolist(), float(out_err[i])) for i in range(len(out_err))]


def verify_boards(opts_all, turns, max_promotions=8):
    """Verify legality of (N, 64) uint8 boards in native C. Returns -1 if all legal, else first bad index."""
    opts_c = np.ascontiguousarray(opts_all, dtype=np.uint8)
    turns_c = np.ascontiguousarray(turns, dtype=np.int8) if turns is not None else None
    return _load_fast_kernel().verify_boards_c(
        opts_c.ctypes.data, turns_c.ctypes.data if turns_c is not None else None,
        len(opts_c), int(max_promotions),
    )


_OPT_FEN = ("", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")


def opts_to_fen(opts, turn):
    """Fast FEN builder equivalent to opts_to_board(opts, turn).fen()."""
    ranks = []
    for rank in range(7, -1, -1):
        base = rank * 8
        parts = []
        empty = 0
        for f in range(8):
            o = opts[base + f]
            if o:
                if empty:
                    parts.append(str(empty))
                    empty = 0
                parts.append(_OPT_FEN[o])
            else:
                empty += 1
        if empty:
            parts.append(str(empty))
        ranks.append("".join(parts))
    return f"{'/'.join(ranks)} {'w' if turn else 'b'} - - 0 1"


def render_array(palette, grid, choice, light, scale=1, grid_px=0, grid_color=(20, 20, 20), grid_opacity=0.45):
    """Render into a contiguous (out_h, out_w, 3) uint8 RGB numpy array using native C+OpenMP."""
    H, W = grid.shape
    n = palette.n
    grid_i = np.asarray(grid)
    sel = grid_i[..., None]
    ps_sel = np.ascontiguousarray(np.take_along_axis(choice.piece_shade, sel, 2)[..., 0], dtype=np.uint8)
    bg_sel = np.ascontiguousarray(np.take_along_axis(choice.background, sel[..., None], 2)[:, :, 0], dtype=np.float64)
    grid_u8 = np.ascontiguousarray(grid_i, dtype=np.uint8)
    light_u8 = np.ascontiguousarray(light, dtype=np.uint8)
    pal_rgb = np.ascontiguousarray(palette.rgb, dtype=np.uint8)
    pal_mask = np.ascontiguousarray(palette.mask, dtype=np.uint8)
    qmap_u8 = np.ascontiguousarray(palette.qmap, dtype=np.uint8)
    theme_colors = np.ascontiguousarray([palette.theme["dark"], palette.theme["light"]], dtype=np.float64)
    gcolor = np.ascontiguousarray(grid_color, dtype=np.float64)

    g = grid_px if grid_px > 0 else 0
    size = 8 * n * scale
    bh, bw = H // 8, W // 8
    out_h = bh * size + (bh + 1) * g
    out_w = bw * size + (bw + 1) * g
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)

    _load_fast_kernel().render_c(
        H, W, n, pal_rgb.shape[0],
        grid_u8.ctypes.data, ps_sel.ctypes.data, bg_sel.ctypes.data, light_u8.ctypes.data,
        pal_rgb.ctypes.data, pal_mask.ctypes.data, qmap_u8.ctypes.data, theme_colors.ctypes.data,
        int(scale), int(g), gcolor.ctypes.data, float(grid_opacity),
        out.ctypes.data, out_h, out_w,
    )
    return out


def render(palette, grid, choice, light, scale=1, grid_px=0, grid_color=(20, 20, 20), grid_opacity=0.45):
    """grid: (H, W) option per image square. Returns an RGB PIL image."""
    return Image.fromarray(render_array(palette, grid, choice, light, scale, grid_px, grid_color, grid_opacity))


def _adler32_combine(adler1, adler2, len2):
    base = 65521
    rem = len2 % base
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % base
    sum1 += (adler2 & 0xFFFF) + base - 1
    sum2 += ((adler1 >> 16) & 0xFFFF) + ((adler2 >> 16) & 0xFFFF) + base - rem
    if sum1 >= base:
        sum1 -= base
    if sum1 >= base:
        sum1 -= base
    if sum2 >= (base << 1):
        sum2 -= (base << 1)
    if sum2 >= base:
        sum2 -= base
    return sum1 | (sum2 << 16)


def save_image(arr, path, level=3):
    """Save a (H, W, 3) uint8 RGB array; uses parallel zlib PNG encoding for .png outputs."""
    if not str(path).lower().endswith(".png"):
        Image.fromarray(arr).save(path)
        return
    H, W, _ = arr.shape
    threads = min(os.cpu_count() or 1, 12) if arr.nbytes >= 262144 else 1
    if threads <= 1 or H < threads:
        raw = np.empty((H, W * 3 + 1), dtype=np.uint8)
        raw[:, 0] = 0
        raw[:, 1:] = arr.reshape(H, W * 3)
        zstream = zlib.compress(raw.data, level)
    else:
        strips = np.array_split(arr, threads, axis=0)

        def compress_strip(idx_strip):
            idx, s = idx_strip
            sh, sw, _ = s.shape
            raw = np.empty((sh, sw * 3 + 1), dtype=np.uint8)
            raw[:, 0] = 0
            raw[:, 1:] = s.reshape(sh, sw * 3)
            b = raw.data
            c = zlib.compressobj(level, zlib.DEFLATED, -15)
            if idx < threads - 1:
                comp = c.compress(b) + c.flush(zlib.Z_SYNC_FLUSH)
            else:
                comp = c.compress(b) + c.flush(zlib.Z_FINISH)
            return comp, zlib.adler32(b), raw.nbytes

        with ThreadPoolExecutor(max_workers=threads) as ex:
            parts = list(ex.map(compress_strip, enumerate(strips)))
        adler = 1
        for _, a, ln in parts:
            adler = _adler32_combine(adler, a, ln)
        zstream = b"\x78\x01" + b"".join(p[0] for p in parts) + struct.pack(">I", adler)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zstream) + chunk(b"IEND", b""))


def place_board(grid, br, bc, opts):
    """Write a board's 64 options (a1 = 0) into the image-square grid."""
    grid[br * 8:(br + 1) * 8, bc * 8:(bc + 1) * 8] = np.asarray(opts).reshape(8, 8)[::-1]
