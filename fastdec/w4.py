"""射影の 4/5 ビット符号を、パッケージの読み込み関数から受け取り、VRAM に 1 組だけ置く (並びは docs/ENGINE.md)。

    import w4
    w4.capture()                 # エンジンを作る前に 1 回
    rt = ...                     # 通常の読み込み
    P = w4.upload(lib)           # 読み込みの後。以後は w4.STORE でも取れる
    P[(li, "q_proj")].q, .sc, .hi, .A, .B, .bits, .gsize, .rows, .cols
"""
import os
import numpy as np
from fermion._neutrino2._gpu import _cuda_rt as R

HOST, STORE = {}, None
KINDS = ("q_proj", "k_proj", "v_proj", "rpb_proj", "o_gate", "o_proj")

def capture(also=None):
    """_dequant_attn_to_gpu を包んで符号を控える。元の処理 (検査と BF16 への展開) はそのまま動かす。"""
    S = R.StreamingWeights; orig = S._dequant_attn_to_gpu
    if getattr(orig, "_w4", False): return
    def f(self, arr, li, name, *a, **k):
        d = {x: np.array(y) for x, y in arr.items()}
        if str(d["kind"]) != "v51_nf" or str(d["quant_kind"]) != "nf" or str(d["rot_mode"]) != "r51":
            raise RuntimeError(f"[w4] 想定外の形式 {li} {name} {d['kind']} {d['quant_kind']} {d['rot_mode']}")
        r = orig(self, arr, li, name, *a, **k)
        HOST[(int(li), R.ATT_SHORT_MAP[name])] = d
        if also: also(int(li), R.ATT_SHORT_MAP[name], d, r)
        return r
    f._w4 = True; S._dequant_attn_to_gpu = f

HEAD = {}

def capture_head():
    """lm_head の符号を控える。パッケージの読み込み関数はそのまま動かし、途中の引数だけを写す。"""
    S, lib = R.StreamingWeights, R.load_lib(); orig = S._stream_vocab_from_file
    if getattr(orig, "_w4", False): return
    val = lambda x: int(getattr(x, "value", x) or 0)
    def d2h(p, shape, dt):
        a = np.empty(shape, dt)
        if lib.n2rt_sync() or lib.n2rt_memcpy_d2h(a.ctypes.data, val(p), a.nbytes): raise RuntimeError("[w4] lm_head の写しに失敗")
        return a
    def voc(self, f, base, meta, name, *a, **k):
        if name != "head": return orig(self, f, base, meta, name, *a, **k)
        ev, last, dst = {n: [] for n in ("4", "3", "T")}, {}, [0]
        nb, tb = R._unpack_nbits_np, R._unpack_trellis_tb_np; nf, tail, sc = lib.n2rt_nf_dequant_f32, lib.n2rt_tail_dequant_f32, lib.n2rt_scatter_rows_bf16
        def nb_(packed, n, bits, *x, **y): last.update(k=str(int(bits)), q=np.array(np.frombuffer(packed, np.uint8) if not hasattr(packed, "shape") else packed)); return nb(packed, n, bits, *x, **y)
        def tb_(packed, r, T, L, *x, **y): assert (int(r), int(T), int(L)) == (8, 144, 16); last.update(k="T", q=np.array(packed)); return tb(packed, r, T, L, *x, **y)
        def nf_(*x): r = nf(*x); last["sc"] = d2h(x[2], (val(x[3]), val(x[4]) // val(x[5])), np.float16); assert val(x[5]) == 128; return r
        def tail_(*x):
            r = tail(*x); last["sc"] = d2h(x[2], (val(x[3]),), np.float16)
            if "cb" not in HEAD: HEAD["cb"] = d2h(x[1], (65536, 4), np.float32)
            return r
        def sc_(*x): r = sc(*x); n = val(x[2]); assert n == len(last["sc"]); ev[last["k"]].append((last["q"], last["sc"], d2h(x[1], n, np.int64))); dst[0] = val(x[4]); return r
        R._unpack_nbits_np, R._unpack_trellis_tb_np = nb_, tb_; lib.n2rt_nf_dequant_f32, lib.n2rt_tail_dequant_f32, lib.n2rt_scatter_rows_bf16 = nf_, tail_, sc_
        try: r = orig(self, f, base, meta, name, *a, **k)
        finally: R._unpack_nbits_np, R._unpack_trellis_tb_np = nb, tb; lib.n2rt_nf_dequant_f32, lib.n2rt_tail_dequant_f32, lib.n2rt_scatter_rows_bf16 = nf, tail, sc
        for t, v in ev.items(): HEAD[t] = tuple(np.concatenate([x[i].reshape(len(x[1]), -1) if i < 2 else x[i] for x in v]) for i in range(3))
        ids = np.concatenate([HEAD[t][2] for t in ("4", "3", "T")]); rest = np.setdiff1d(np.arange(200058), ids); assert len(ids) + len(rest) == 200058 and (np.diff(rest) == 1).all(), "行の番号に重なりか抜け"
        HEAD["raw"] = (d2h(dst[0] + int(rest[0]) * 4608, (len(rest), 2304), np.uint16), None, rest); return r
    voc._w4 = True; S._stream_vocab_from_file = voc

def pack(d):
    """符号を u8 の配列から VRAM の並びへ。(下位 4 ビットの面, 最上位ビットの面か None)"""
    rows, cols = (int(v) for v in d["shape"]); bits = int(d["bits"])
    u = np.asarray(R._unpack_nbits_np(d["q"], rows * cols, bits)).astype(np.uint8)
    lo = (u[0::2] & 15) | ((u[1::2] & 15) << 4)
    hi = np.packbits((u >> 4).reshape(rows, cols), axis=1, bitorder="little") if bits == 5 else None
    return lo.reshape(rows, cols // 2), hi

def rotation(li, name, cols):
    """(B, K, 符号 f32 [cols], Q f32 [K, K])。u[k] = sum_j Q[k, j] H(s * x)[j]、H は正規化済みの B 点アダマール。"""
    full = {v: k for k, v in R.ATT_SHORT_MAP.items()}.get(name, name)
    B, seed = R._rot_spec(li, full, cols); K = cols // B
    return B, K, np.ascontiguousarray(R.r3_signs_np(li, seed, cols), np.float32), np.ascontiguousarray(R.rot_ortho_q_np(li, seed, K), np.float32)

class Proj:
    __slots__ = ("q", "hi", "sc", "A", "B", "bits", "gsize", "rows", "cols", "rank")
    def regions(self):
        """計算で読む所の (番地, バイト数)。先読み用。"""
        n = self.rows * self.cols; return [(self.q, n // 2), (self.sc, n // 128 * (4 if self.bits == 5 else 2))] + ([(self.hi, n // 8)] if self.bits == 5 else [])

class Store(dict):
    """(層, 種類) -> Proj。rot[(層, 'attn_in' か 'o_in')] = (符号の番地, Q の番地)。cb[bits] = 表 f32 の番地。"""
    base = size = 0

def upload(lib, keep_host=False, tile=True):
    """1 回の確保にまとめて置く。確保の単位は 256 バイト。
    q と hi は 16 行 x 128 列のタイル (docs/ENGINE.md)。並びはこれ 1 つだけで、tile は前の呼び出し方のために残してある。"""
    if not tile: raise ValueError("[w4] 行優先の並びはなくなりました")
    global STORE
    if STORE is not None: return STORE
    if len(HOST) != 24 * 6: raise RuntimeError(f"[w4] 符号が {len(HOST)}/144 個しかありません")
    parts, size, S = [], 0, Store(); S.tile = True
    def put(a):
        nonlocal size
        a = np.ascontiguousarray(a); o = size; parts.append((o, a)); size += (a.nbytes + 255) & ~255; return o
    tl = lambda a, w: a.reshape(len(a) // 16, 16, -1, w).transpose(0, 2, 1, 3)
    S.cb = {b: put(np.asarray(R.NF_CENTROIDS_NP[b], np.float32)) for b in (3, 4, 5)}
    S.rot = {}
    for li in range(24):
        for tag, k, c in (("attn_in", "q_proj", 2304), ("o_in", "o_proj", 3072)):
            _, _, s, Q = rotation(li, k, c); S.rot[(li, tag)] = (put(s), put(Q))
        for k in KINDS:
            d = HOST[(li, k)]; p = Proj(); lo, hi = pack(d)
            p.rows, p.cols = (int(v) for v in d["shape"]); p.bits, p.gsize = int(d["bits"]), int(d["gsize"])
            assert p.bits in (4, 5) and p.gsize == (128 if p.bits == 4 else 64), (li, k, p.bits, p.gsize)
            p.q, p.sc, p.hi = put(tl(lo, 64)), put(d["sc"].astype(np.float16)), 0 if hi is None else put(tl(hi, 16))
            p.A = p.B = p.rank = 0
            if "eora_A" in d: p.A, p.B, p.rank = put(d["eora_A"].astype(np.float16)), put(d["eora_B"].astype(np.float16)), d["eora_A"].shape[1]
            S[(li, k)] = p
    base = int(lib.n2rt_malloc(size) or 0)
    if not base: raise RuntimeError(f"[w4] VRAM を {size / 2**20:.0f} MiB 確保できません")
    for o, a in parts:
        if lib.n2rt_memcpy_h2d(base + o, a.ctypes.data, a.nbytes): raise RuntimeError("[w4] 転送に失敗")
    S.cb = {b: base + o for b, o in S.cb.items()}
    S.rot = {k: (base + a, base + b) for k, (a, b) in S.rot.items()}
    for p in S.values():
        p.q += base; p.sc += base
        for x in ("hi", "A", "B"):
            if getattr(p, x) or (x != "hi" and p.rank): setattr(p, x, getattr(p, x) + base)
    S.base, S.size = base, size; STORE = S
    if not keep_host: HOST.clear()
    return S

def pack3(q, rows):
    """3 ビットの段: 256 列ごとに 1 行 96 B。レーン q (0-3) は 16 列の塊 4 つ (128 e + 64 g + 16 q) を持ち、
    64 符号 = 192 ビットを、先の 128 ビットは 16 q バイト目、残りの 64 ビットは 64 + 8 q バイト目に下位から詰める。"""
    out = np.empty((rows, 9, 96), np.uint8); col = np.array([[128 * e + 64 * g + 16 * k + i for e in (0, 1) for g in (0, 1) for i in range(16)] for k in range(4)])
    sh = (1 << np.arange(3)).astype(np.uint8)
    for r in range(0, rows, 4096):
        n = min(4096, rows - r); u = np.asarray(R._unpack_nbits_np(np.ascontiguousarray(q[r:r + n]).ravel(), n * 2304, 3)).astype(np.uint8).reshape(n, 9, 256)
        for k in range(4):
            b = np.packbits(((u[:, :, col[k], None] & sh) != 0).reshape(n, 9, 192), axis=2, bitorder="little"); out[r:r + n, :, 16 * k:16 * k + 16] = b[:, :, :16]; out[r:r + n, :, 64 + 8 * k:72 + 8 * k] = b[:, :, 16:]
    return out

def trellis_index():
    s = np.arange(65536, dtype=np.int64); b = ((s ^ (s >> 8)) * 0x88b5) & 0xffff; b ^= b >> 7; c = (b * 0xdb2d) & 0xffff
    return (c ^ (c >> 9)) & 0x3ff, c >> 14, (c >> 10) & 15

def head_lut(cb):
    """65,536 状態の表 (f32) を、1,024 個 x int8 の表と回転・符号に分ける。1 つでも合わなければ止める。"""
    v = np.rint(cb * 36).astype(np.int64); i, r, sg = trellis_index(); j = np.arange(4)
    w = np.take_along_axis(np.where((sg[:, None] >> j) & 1, -v, v), (j - r[:, None]) & 3, -1); lut = np.zeros((1024, 4), np.int64); lut[i] = w
    if np.abs(cb * 36 - v).max() > 1e-3 or np.abs(v).max() > 127 or not (lut[i] == w).all(): raise RuntimeError("[w4] lm_head の表の形が想定と違います")
    return lut.astype(np.int8)

class Head: __slots__ = ("base", "size", "q", "sc", "ids", "rows", "lut", "sg", "Q")

def upload_head(lib):
    """lm_head の 4 段を VRAM に置く。q / sc / ids / rows は段名 "4", "3", "T", "raw" で引く。"""
    parts, size, H = [], 0, Head()
    def put(a):
        nonlocal size
        a = np.ascontiguousarray(a); o = size; parts.append((o, a)); size += (a.nbytes + 255) & ~255; return o
    B, seed = R._rot_spec(0, "head", 2304); K = 2304 // B; sg = np.asarray(R.r3_signs_np(0, seed, 2304), np.float32); Q = np.asarray(R.rot_ortho_q_np(0, seed, K), np.float32); assert (B, K) == (256, 9)
    x = (HEAD["raw"][0].astype(np.uint32) << 16).view(np.float32).astype(np.float64) * sg; S = np.asarray(R.sylvester_np(B), np.float64)
    raw = np.einsum("kj,njb->nkb", Q.astype(np.float64), x.reshape(-1, K, B) @ S).reshape(-1, 2304).astype(np.float16)     # 58 行も同じ回転にして f16 で持つ
    # どの段も、1 ワープが 1 回に読む分を連続させる (head1.cu の先頭の説明)
    a4 = HEAD["4"][0].reshape(-1, 1152); a4 = a4.reshape(len(a4) // 16, 16, 18, 64).transpose(0, 2, 1, 3); t = HEAD["T"][0].reshape(-1, 576); t = t.reshape(len(t), 144, 4)[:, :, ::-1].reshape(len(t) // 32, 4, 8, 4, 9, 16).transpose(0, 4, 1, 2, 3, 5)
    a3 = pack3(HEAD["3"][0], len(HEAD["3"][2])); a3 = np.concatenate([a3[:, :, i:j].reshape(len(a3) // 16, 2, 8, 9, 4, w).transpose(0, 3, 1, 2, 4, 5).reshape(len(a3) // 16, 9, -1) for i, j, w in ((0, 64, 16), (64, 96, 8))], 2)
    q = {"4": a4, "3": a3, "T": t, "raw": raw}
    H.rows = {k: len(HEAD[k][2]) for k in q}; H.q = {k: put(v) for k, v in q.items()}; H.sc = {k: put(HEAD[k][1]) for k in ("4", "3", "T")}
    H.ids = {k: put(HEAD[k][2].astype(np.uint32)) for k in q}; H.lut, H.sg, H.Q = put(head_lut(HEAD["cb"])), put(sg), put(Q)
    base = int(lib.n2rt_malloc(size) or 0)
    if not base: raise RuntimeError(f"[w4] VRAM を {size / 2**20:.0f} MiB 確保できません")
    for o, a in parts:
        if lib.n2rt_memcpy_h2d(base + o, a.ctypes.data, a.nbytes): raise RuntimeError("[w4] 転送に失敗")
    for d in (H.q, H.sc, H.ids):
        for k in d: d[k] += base
    H.lut += base; H.sg += base; H.Q += base; H.base, H.size = base, size; HEAD.clear(); return H
