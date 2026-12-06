"""Index of positions from real games, and matching them against image regions.

Shards are built by the Rust indexer (native/, one shard per PGN file) and
memory-mapped here, so the index can be far larger than RAM. Search runs the
AVX2 kernel in match.c over every shard, keeping the best candidates per
region by quantized score; those candidates are then rescored exactly.
"""

import ctypes
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np

from .config import cache_dir
from .sprites import NUM_OPTIONS

HERE = Path(__file__).parent
NATIVE = HERE.parent / "native"


@functools.cache
def _load_kernel():
    """Compile (when match.c changed) and load the search kernel; zstd support needs libzstd."""
    src, lib = HERE / "match.c", cache_dir() / "_match.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        tmp = lib.with_suffix(f".tmp.{os.getpid()}.so")
        cmd = ["cc", "-O3", "-mavx2", "-mfma", "-mbmi2", "-mpopcnt", "-fopenmp",
               "-shared", "-fPIC", str(src), "-o", str(tmp)]
        if subprocess.run(cmd + ["-DHAVE_ZSTD", "-lzstd"], capture_output=True).returncode:
            subprocess.run(cmd, check=True)  # no libzstd: compressed shards stay unreadable
        os.replace(tmp, lib)
    so = ctypes.CDLL(str(lib))
    p, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    so.top_matches.restype = i32
    so.top_matches.argtypes = [p, p, p, i64, i64, p, i32, i32, i32, p, p, p]
    so.sample_basis_minmax.restype = None
    so.sample_basis_minmax.argtypes = [p, p, p, i64, i64, i32, p, i32, i32, p, p, p]
    so.top_matches_svd.restype = i32
    so.top_matches_svd.argtypes = [p, p, p, i64, i64, p, p, p, p, i32, i32, i32, i32, p, p, p, p]
    so.rescore_exact_c.restype = None
    so.rescore_exact_c.argtypes = [p, p, p, i32, i32, p]
    so.decode_unit.restype = i32
    so.decode_unit.argtypes = [p, p, i64, i64, p]
    so.unit_bound.restype = i64
    so.unit_bound.argtypes = []
    so.compress_units.restype = i32
    so.compress_units.argtypes = [p, i64, i32, i64, i64, p, i64, p]
    return so


def native_binary(name):
    """A native tool: $CHESSER_<NAME>, on PATH, or a release build of the repo's native/ crate."""
    found = os.environ.get("CHESSER_" + name.removeprefix("chesser-").upper()) or shutil.which(name)
    if found:
        return found
    built = NATIVE / "target" / "release" / name
    if not built.exists():
        if not (NATIVE / "Cargo.toml").exists():
            raise FileNotFoundError(f"{name} not found: run `cargo install --path native` from the repository")
        subprocess.run(["cargo", "build", "--release"], cwd=NATIVE, check=True,
                       env={**os.environ, "RUSTFLAGS": "-C target-cpu=native"})
    return str(built)


def build_shard(pgn, out_dir, min_ply=8, stride=4, threads=None):
    """Run the Rust indexer on one PGN file."""
    cmd = [native_binary("chesser-indexer"), str(pgn), str(out_dir), "--min-ply", str(min_ply), "--stride", str(stride)]
    if threads:
        cmd += ["--threads", str(threads)]
    subprocess.run(cmd, check=True)


def quantize(tables):
    """(R, 64, 13) float costs -> (R, 64, 16) uint8 lookup tables in 0..255.

    Each square's minimum is subtracted (a per-region constant, so rankings are
    unchanged) and one scale per region maps the largest remaining cost to 255,
    so nothing is clipped. Unused codes 13-15 never occur in an index.
    """
    d = tables - tables.min(2, keepdims=True)
    scale = 255.0 / np.maximum(d.max((1, 2)), 1e-9)
    q = np.full((len(tables), 64, 16), 255, dtype=np.uint8)
    q[:, :, :NUM_OPTIONS] = np.round(d * scale[:, None, None])
    return q


UNIT = 256  # blocks per compressed unit (must match match.c)


def unpack(packed):
    """(n, 32) packed bytes -> (n, 64) option codes."""
    out = np.empty((len(packed), 64), dtype=np.uint8)
    out[:, 0::2] = packed & 15
    out[:, 1::2] = packed >> 4
    return out


def compress_shard(path, level=9, log=print):
    """Store a shard's blocks as zstd units (lossless, every unit re-read and compared), then drop blocks.bin."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("compression"):
        return
    kernel = _load_kernel()
    cap = kernel.unit_bound()
    if cap < 0:
        log(f"{path.name}: libzstd not found, leaving blocks uncompressed")
        return
    nb = meta["blocks"]
    src = np.memmap(path / "blocks.bin", dtype=np.uint8, mode="r", shape=(nb, 1024))
    nunits = -(-nb // UNIT)
    sizes_all, batch = [], 512
    with open(path / "blocks.zst.tmp", "wb") as f:
        for u0 in range(0, nunits, batch):
            nu = min(batch, nunits - u0)
            sizes = np.empty(nu, dtype=np.int64)
            dst = np.empty(nu * cap, dtype=np.uint8)
            if kernel.compress_units(src.ctypes.data, nb, level, u0, nu, dst.ctypes.data, cap, sizes.ctypes.data):
                raise IOError(f"{path}: compression check failed")
            for i in range(nu):
                f.write(dst[i * cap:i * cap + sizes[i]].data)
            sizes_all.append(sizes)
            print(f"\r{path.name}: compressing {(u0 + nu) / nunits * 100:3.0f}%", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(sizes_all))]).astype(np.uint64)
    offsets.tofile(path / "blocks.zidx")
    os.replace(path / "blocks.zst.tmp", path / "blocks.zst")
    meta["compression"] = "zstd"
    (path / "meta.json.tmp").write_text(json.dumps(meta))
    os.replace(path / "meta.json.tmp", path / "meta.json")
    del src
    (path / "blocks.bin").unlink()
    log(f"{path.name}: blocks {nb * 1024 / 1e9:.1f} GB -> {offsets[-1] / 1e9:.1f} GB")


class Shard:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        nb = self.nblocks = self.meta["blocks"]
        self.n = self.meta["positions"]
        self.compressed = self.meta.get("compression") == "zstd"
        if self.compressed:
            if _load_kernel().unit_bound() < 0:
                raise RuntimeError(f"{self.path}: compressed shard needs libzstd to build the search kernel")
            self.blocks = None
            self.zdata = np.memmap(self.path / "blocks.zst", dtype=np.uint8, mode="r")
            self.zoff = np.fromfile(self.path / "blocks.zidx", dtype=np.uint64)
        else:
            self.blocks = np.memmap(self.path / "blocks.bin", dtype=np.uint8, mode="r", shape=(nb, 32, 32))
        self.game = np.memmap(self.path / "game.bin", dtype=np.uint32, mode="r")
        self.ply = np.memmap(self.path / "ply.bin", dtype=np.uint16, mode="r")
        self.offsets = np.memmap(self.path / "offsets.bin", dtype=np.uint64, mode="r")
        self._games_fh = None

    def codes(self, slots):
        """Option codes (len(slots), 64) for the given slot indices."""
        slots = np.asarray(slots)
        if self.compressed:
            unit = np.empty((UNIT, 32, 32), dtype=np.uint8)
            packed = np.empty((len(slots), 32), dtype=np.uint8)
            for u in np.unique(slots // 32 // UNIT):
                if _load_kernel().decode_unit(self.zdata.ctypes.data, self.zoff.ctypes.data, self.nblocks,
                                              int(u), unit.ctypes.data) < 0:
                    raise IOError(f"{self.path}: corrupt compressed unit {u}")
                pick = slots // 32 // UNIT == u
                packed[pick] = unit[slots[pick] // 32 - u * UNIT, :, slots[pick] % 32]
        else:
            packed = self.blocks[slots // 32, :, slots % 32]  # (n, 32)
        return unpack(packed)

    def info(self, slot):
        gid = int(self.game[slot])
        if self._games_fh is None:
            self._games_fh = open(self.path / "games.jsonl", "rb")
        self._games_fh.seek(int(self.offsets[gid]))
        headers = json.loads(self._games_fh.readline())
        ply = int(self.ply[slot])
        site = headers.get("Site", "")
        if site.startswith("https://lichess.org/"):
            headers["url"] = f"{site}#{ply}"
        headers["ply"] = ply
        headers["shard"] = self.path.name
        return headers

    def turn(self, slot):
        return chess.WHITE if self.ply[slot] % 2 == 0 else chess.BLACK


class GameIndex:
    """All shards under a directory (each subdirectory with a meta.json)."""

    def __init__(self, root):
        root = Path(root)
        dirs = [root] if (root / "meta.json").exists() else sorted(p.parent for p in root.glob("*/meta.json"))
        if not dirs:
            raise FileNotFoundError(f"no index shards under {root}")
        self.shards = [Shard(d) for d in dirs]
        self.kernel = _load_kernel()

    def __len__(self):
        return sum(s.n for s in self.shards)

    def _prepare_svd(self, tables, min_pieces, D=12):
        """Factor (R, 64, 13) tables into D quantized basis tables + int8 region weights via fast randomized SVD."""
        R = len(tables)
        d = tables - tables.min(2, keepdims=True)
        scale = 1.0 / np.maximum(d.max((1, 2)), 1e-9)
        dn = np.ascontiguousarray((d * scale[:, None, None]).reshape(R, 64 * NUM_OPTIONS), dtype=np.float32)

        # Fast deterministic randomized SVD for top-D singular vectors (~2 ms vs ~120 ms full SVD).
        oversample = min(R, D + 12)
        rng = np.random.default_rng(0)
        omega = rng.standard_normal((dn.shape[1], oversample), dtype=np.float32)
        Y = dn @ omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(2):
            Q, _ = np.linalg.qr(dn @ (dn.T @ Q), mode="reduced")
        B = Q.T @ dn  # (oversample, 832)
        Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
        U = (Q @ Ub[:, :D]).astype(np.float64)
        S = S[:D].astype(np.float64)
        Vt = Vt[:D].astype(np.float64)

        # Quantize basis vectors to 0..127 (2-square u8 SIMD accumulation -> max sum 8128).
        qV = np.full((D, 64, 16), 127, dtype=np.uint8)
        v_scales = np.empty(D, dtype=np.float64)
        for j in range(D):
            vj = Vt[j].reshape(64, NUM_OPTIONS)
            vd = vj - vj.min(1, keepdims=True)
            vsc = 127.0 / max(float(vd.max()), 1e-9)
            qV[j, :, :NUM_OPTIONS] = np.round(vd * vsc).astype(np.uint8)
            v_scales[j] = vsc
        qV = np.ascontiguousarray(qV)

        # Estimate empirical [p_lo, p_hi] from up to 256 blocks using AVX2 (< 0.5 ms), with generous
        # 35% tail padding so extreme best-matching positions never saturate/clip to 0 or 255.
        s0 = self.shards[0]
        max_blk = min(256, s0.nblocks)
        s_min = np.empty(D, dtype=np.uint16)
        s_max = np.empty(D, dtype=np.uint16)
        cnt = ctypes.c_int(0)
        self.kernel.sample_basis_minmax(
            None if s0.compressed else s0.blocks.ctypes.data,
            s0.zdata.ctypes.data if s0.compressed else None,
            s0.zoff.ctypes.data if s0.compressed else None,
            s0.nblocks, s0.n, int(min_pieces),
            qV.ctypes.data, int(D), int(max_blk),
            s_min.ctypes.data, s_max.ctypes.data, ctypes.byref(cnt),
        )
        n_samp = cnt.value
        p_lo = np.empty(D, dtype=np.uint16)
        p_mul = np.empty(D, dtype=np.uint16)
        p_step = np.empty(D, dtype=np.float64)
        for j in range(D):
            max_theo = float(qV[j, :, :NUM_OPTIONS].max(1).sum())
            if n_samp >= 64:
                lo = float(s_min[j])
                hi = float(s_max[j])
                pad = 0.35 * max(hi - lo, 64.0)
                lo = max(0.0, lo - pad)
                hi = min(max_theo, hi + pad)
            else:
                lo = 0.0
                hi = max_theo
            span = max(hi - lo, 256.0)
            mul = min(65535, max(1, int(round(255.0 * 65536.0 / span))))
            p_lo[j] = int(round(lo))
            p_mul[j] = mul
            p_step[j] = (65536.0 / mul) / v_scales[j]

        # Region weights scaled so max(pos_sum, neg_sum) <= 127 (zero int16 overflow in vpmaddubsw).
        W_f = (U * S[None, :]) * p_step[None, :]
        W_i8 = np.empty((R, D), dtype=np.int8)
        for r in range(R):
            wr = W_f[r]
            pos = float(wr[wr > 0].sum())
            neg = float((-wr[wr < 0]).sum())
            denom = max(pos, neg, 1e-9)
            wi = np.round(wr * (126.0 / denom)).astype(np.int32)
            while max(int(wi[wi > 0].sum()), int((-wi[wi < 0]).sum())) > 127:
                wi = np.trunc(wi * 0.95).astype(np.int32)
            W_i8[r] = wi.astype(np.int8)
        return qV, np.ascontiguousarray(p_lo), np.ascontiguousarray(p_mul), np.ascontiguousarray(W_i8)

    def top_matches(self, tables, k=32, min_pieces=0, include_packed=False):
        """Best k (exact error, (shard, slot)) per region, sorted ascending.

        If include_packed is True, returns (exact error, (shard, slot), packed_bytes)
        so callers avoid re-reading or re-decompressing shard blocks.
        """
        tables_f64 = np.ascontiguousarray(tables, dtype=np.float64)
        R = len(tables_f64)
        use_svd = R > 24
        D = 16
        k_search = max(k, 128) if use_svd else k
        if use_svd:
            qV, p_lo, p_mul, W_i8 = self._prepare_svd(tables_f64, min_pieces, D=D)
            shared_worst = np.full(R, 32767, dtype=np.int16)
        else:
            q = np.ascontiguousarray(quantize(tables_f64))

        cands = [[] for _ in range(R)]
        exact_all = np.empty((R, k_search), dtype=np.float64)
        for si, shard in enumerate(self.shards):
            out_i = np.empty((R, k_search), dtype=np.int64)
            out_p = np.empty((R, k_search, 32), dtype=np.uint8)
            if use_svd:
                out_s = np.empty((R, k_search), dtype=np.int16)
                rc = self.kernel.top_matches_svd(
                    None if shard.compressed else shard.blocks.ctypes.data,
                    shard.zdata.ctypes.data if shard.compressed else None,
                    shard.zoff.ctypes.data if shard.compressed else None,
                    shard.nblocks, shard.n,
                    qV.ctypes.data, p_lo.ctypes.data, p_mul.ctypes.data, W_i8.ctypes.data,
                    R, D, k_search, min_pieces,
                    shared_worst.ctypes.data,
                    out_s.ctypes.data, out_i.ctypes.data, out_p.ctypes.data,
                )
            else:
                out_s = np.empty((R, k_search), dtype=np.uint16)
                rc = self.kernel.top_matches(
                    None if shard.compressed else shard.blocks.ctypes.data,
                    shard.zdata.ctypes.data if shard.compressed else None,
                    shard.zoff.ctypes.data if shard.compressed else None,
                    shard.nblocks, shard.n, q.ctypes.data, R, k_search, min_pieces,
                    out_s.ctypes.data, out_i.ctypes.data, out_p.ctypes.data,
                )
            if rc == -2:
                raise IOError(f"{shard.path}: corrupt or unreadable compressed blocks")
            if rc:
                raise MemoryError("match kernel allocation failed")
            # Exact float64 rescore in C+OpenMP (< 1 ms).
            self.kernel.rescore_exact_c(
                tables_f64.ctypes.data, out_p.ctypes.data, out_i.ctypes.data,
                R, k_search, exact_all.ctypes.data,
            )
            order = np.argsort(exact_all, axis=1)[:, :k]
            valid = out_i >= 0
            raw_p = out_p.tobytes() if include_packed else None
            row_stride = k_search * 32
            for r in range(R):
                ord_r = order[r]
                val_r = valid[r, ord_r]
                keep = ord_r[val_r]
                if len(keep) == 0:
                    continue
                errs = exact_all[r, keep].tolist()
                slots = out_i[r, keep].tolist()
                if include_packed:
                    base = r * row_stride
                    p_bytes = [raw_p[base + j * 32:base + (j + 1) * 32] for j in keep.tolist()]
                    cands[r].extend(zip(errs, [(si, s) for s in slots], p_bytes))
                else:
                    cands[r].extend(zip(errs, [(si, s) for s in slots]))
        if len(self.shards) == 1:
            return cands
        return [sorted(c, key=lambda x: x[0])[:k] for c in cands]
