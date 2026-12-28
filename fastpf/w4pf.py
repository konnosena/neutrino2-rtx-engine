"""4 / 5 ビットの射影 (fastdec/w4.py の 1 組、タイルの並び) を幹で使う。Trunk.p4 に入れると block() がこちらを通る。

1 パス (注意の側):  [mix2 → gate2 → rot2] を CH トークンずつ → exp5 (このパスの重みを作業領域 20 MB へ INT8 で展開) → rg (INT8 x INT8 の行列積)
       (o_proj):    rot2 → exp5 → rg
       (MLP の側):  mix2 → [gate2 → mix2 (正規化だけ)] を CH トークンずつ
CH トークンずつつなぐのは、間の値を同じ番地に上書きして L2 の中だけで受け渡すため。
sink / k_wp / v_wp は回転後の座標に直した INT8 を読み込み時に作り、128 行 1 組 (行 0-23 / 32-63 / 64-95) で持つ。
行の倍率 (sw) は変わらないので、読み込み時に exp4 で 1 回だけ求める (1 MB)。
"""
from __future__ import annotations
import ctypes as C, os, sys
import numpy as np
from .tk import compile_file, unbf, bf16
U, i32, f32 = C.c_uint64, C.c_int, C.c_float
PLAIN, CLIPQ, REL, SMALL, OFF = range(5)
KIN = (("q_proj", 3072), ("o_gate", 3072), ("k_proj", 1024), ("v_proj", 1024), ("rpb_proj", 384))
NIN = 8576
LDB = dict(q=6144, gate=6144, rs=1536, sink=48, kraw=2048, vraw=2048, kwp=64, vwp=64, attn=6144, gated=3072, gs=4, oout=4608)      # 出力などの 1 行のバイト数


class Mix2A(C.Structure):
    _fields_ = [(n, U) for n in ("prev", "upd", "cw", "st", "st_out", "hout")] + [("bs", U * 4), ("q", U), ("nw", U * 3), ("xb", U * 3),
                ("xq", U * 3), ("xs", U * 3), ("ms", U * 2), ("mq", U), ("coef", U), ("S", C.c_int), ("T0", C.c_int), ("E", C.c_int)]
class Gate2A(C.Structure):
    _fields_ = [("x", U * 3), ("ms", U * 2), ("coef", U), ("w1", U * 3), ("w2", U * 3), ("w3", U * 3), ("y", U * 3), ("S", C.c_int), ("J", C.c_int), ("ncf", C.c_int)]
class RSeg(C.Structure): _fields_ = [(n, U) for n in ("x", "g", "s", "M", "q", "qs", "nw")]                       # rot2.cu
class RoArgs(C.Structure): _fields_ = [("s", RSeg * 3), ("n", i32), ("S", i32)]
class R3Seg(C.Structure): _fields_ = [(n, U) for n in ("x", "g", "q", "qs", "nw")]                                 # rot3.cu
class R3Args(C.Structure): _fields_ = [("s", R3Seg * 3), ("sg", U), ("n", i32), ("S", i32), ("M", f32 * 81)]
class ESeg(C.Structure): _fields_ = [(n, U) for n in ("q", "hi", "sc", "A", "B", "cb", "out", "sw")] + [(n, i32) for n in ("N", "C", "bits", "pad")]      # exp4.cu / exp5.cu
class EArgs(C.Structure): _fields_ = [("s", ESeg * 6), ("n", i32), ("rows", i32)]
class Unit(C.Structure): _fields_ = [(n, U) for n in ("out", "out2", "out3", "sc", "ls")] + [("clip", f32), ("ldo", i32), ("op", i32), ("pad", i32)]       # rg.cu
class Tile(C.Structure): _fields_ = [(n, U) for n in ("x", "sx", "w0", "w1", "sw0", "sw1")] + [("u", Unit * 2)]
class RArgs(C.Structure): _fields_ = [("nt", i32), ("S", i32), ("K", i32), ("MC", i32), ("t", Tile * 44)]
RSM, X5SM = 4 * (128 + 256) * 64 + 128 * 16 + 64, (128 + 768) * 64 + 128 * 256 + 128                                # 共有メモリーの大きさ


def had(z, B):
    z = z.reshape(-1, B).copy(); b = 1
    while b < B: z = z.reshape(-1, B // (2 * b), 2, b); z = np.stack([z[:, :, 0] + z[:, :, 1], z[:, :, 0] - z[:, :, 1]], 2).reshape(-1, B); b *= 2
    return z / np.sqrt(B)


def R_(x, s, Q):
    """x [n][C] -> R(x)。CPU での参照用。"""
    n, Cn = x.shape; K = len(Q); z = had(x * s, Cn // K).reshape(n, K, -1); return np.einsum("kj,njb->nkb", Q, z).reshape(n, Cn)


def mixer(Q):
    """ワープ (256 列) どうしを混ぜる行列 (rot2.cu 用)。"""
    if len(Q) == 9: return Q.astype(np.float32)
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2; return np.kron(Q, H4).astype(np.float32)


def no8():
    """INT8 の写しなしの読み込み (fastdec/no8.py) が有効なら、その STATE。重みはそこにある 1 組を共有する。"""
    for n, m in list(sys.modules.items()):
        if n.rpartition(".")[2] == "no8" and getattr(m, "STATE", {}).get("on"): return m.STATE


def store(lib):
    z = no8()
    if not z: raise RuntimeError("4 ビットの重み (no8) がない")
    return z["w"].P


class P4:
    def __init__(self, t):
        self.t, lib = t, t.lib; P = self.P = store(lib); assert P.tile
        self.CH = int(os.environ.get("N2_FASTPF_CH", "0")) or 16 * t.nsm; self.err = None      # err = [] にすると活性値の丸め誤差を測る (試験用)
        self.ex = [t.fn("exp5.cu", "exp5", (f"LR={i}",)) for i in (0, 1)]; self.R3 = True; self.ro = {n: t.fn("rot3.cu" if self.R3 else "rot2.cu", "rot", (f"NW={n}",)) for n in (9, 12)}; self.Q = {}; self.rg = t.fn("rg.cu", "rg"); self.g2 = {}
        self.w = t.alloc(NIN * 2304); self.sw = t.alloc(24 * (NIN + 2304) * 4); self.c = {}; o = t.alloc(16)
        for m in (16, 48):                             # 共有メモリーの大きさはカーネルに聞く
            f = t.cu.module(compile_file("gate2.cu", (f"MT={m}",))); t.cu.fn(f, "smem_size")(1, 1, [o]); lib.n2rt_sync(); z = C.c_int(); assert lib.n2rt_memcpy_d2h(C.addressof(z), o, 4) == 0; self.g2[m] = t.cu.fn(f, "gate2"), z.value
        def down(p, shape, dt): a = np.empty(shape, dt); assert lib.n2rt_memcpy_d2h(a.ctypes.data, p, a.nbytes) == 0; return a
        blob, n, at = [], 0, {}
        def put(k, a):
            nonlocal n
            b = np.ascontiguousarray(a).tobytes(); b += bytes(-len(b) % 256); at[k] = n; n += len(b); blob.append(b)
        for li, L in enumerate(t.w.layers):
            s, Q = (down(p, m, np.float32) for p, m in zip(P.rot[(li, "attn_in")], (2304, (9, 9)))); so, Qo = (down(p, m, np.float32) for p, m in zip(P.rot[(li, "o_in")], (3072, (3, 3))))
            put(("M", li), mixer(Qo)); self.Q[li, 9], self.Q[li, 12] = [(f32 * 81)(*q.ravel()) for q in (Q, Qo)]
            W = np.zeros((128, 2304), np.float32)
            for k, r, m in (("sink_w", 0, 24), ("k_wp", 32, 32), ("v_wp", 64, 32)):
                if L[k]: W[r:r + m] = unbf(down(L[k], (m, 2304), np.uint16))
            W = R_(W, s, Q); a = np.maximum(np.abs(W).max(1, keepdims=True) / 127, 1e-30); put(("w", li), np.rint(W / a).astype(np.int8)); put(("sw", li), a.astype(np.float32))
            assert not any(P[(li, k)].rank for k in ("o_gate", "k_proj", "v_proj", "rpb_proj")), "低ランクは q と o だけの想定"
            for k, ss, q in (("q_proj", s, Q), ("o_proj", so, Qo)):       # A (B x) = A (B R^T) R(x)
                p = P[(li, k)]
                if p.rank: b = R_(down(p.B, (32, p.cols), np.float16).astype(np.float32), ss, q).astype(np.float16); put(("B", li, k), b); put(("Bt", li, k), b.T)
            if L["is_loop"]:                           # ゲートの W2, W3 は f32 で置かれているので BF16 の写しを作る (計 28 MB)
                for j in range(4):
                    for i in (1, 2): put(("g", li, j, i), bf16(down(L["mg"][j][i], (2304, 64), np.float32)))
        blob = b"".join(blob); p = t.alloc(n); buf = (C.c_char * n).from_buffer_copy(blob); assert lib.n2rt_memcpy_h2d(p, C.addressof(buf), n) == 0; lib.n2rt_sync(); self.at = {k: p + v for k, v in at.items()}
        f = [t.cu.fn(t.cu.module(compile_file("exp4.cu", (f"LR={i}",))), "exp4") for i in (0, 1)]       # 行の倍率を求める (exp4 は倍率も書く)
        for li in range(len(t.w.layers)):
            row = 0
            for k, _ in KIN + (("o_proj", 2304),):
                g = self.eseg(li, k, row); g.B = self.at.get(("B", li, k), 0); g.out = self.w; row += g.N
                f[bool(g.B)](t.nsm, g.C // 8, [EArgs(n=1, rows=g.N, s=(ESeg * 6)(g))])
        lib.n2rt_sync()

    def swp(self, li, row): return self.sw + (li * (NIN + 2304) + row) * 4

    def eseg(self, li, k, row):
        """row: 層の中の通し番号 (o_proj は 8576 から)。o_proj の重みは作業領域の先頭に展開する。"""
        p = self.P[(li, k)]
        return ESeg(q=p.q, hi=p.hi, sc=p.sc, A=p.A, B=self.at.get(("Bt", li, k), 0), cb=self.P.cb[p.bits], out=self.w + row % NIN * p.cols, sw=self.swp(li, row), N=p.rows, C=p.cols, bits=p.bits)

    def expand(self, segs):
        for lr in (0, 1):
            z = [s for s in segs if bool(s.B) == bool(lr)]
            if not z: continue
            a = EArgs(n=len(z), rows=sum(s.N // 128 * (s.C // 768) for s in z))      # rows = タイル数
            for i, s in enumerate(z): a.s[i] = s
            yield lr, min(a.rows, self.t.nsm * (1 if lr else 2)), a

    def tiles(self, S, K, units):
        """units: (x, sx, w, sw, Unit) の並び。x が同じ 2 つを 1 タイルにまとめる。"""
        a = RArgs(S=S, K=K, MC=8); n = i = 0
        while i < len(units):
            x = units[i]; y = units[i + 1] if i + 1 < len(units) and units[i + 1][0] == x[0] else None; i += 2 if y else 1; y = y or (*x[:4], Unit(op=OFF))
            a.t[n] = Tile(x=x[0], sx=x[1], w0=x[2], w1=y[2], sw0=x[3], sw1=y[3], u=(Unit * 2)(x[4], y[4])); n += 1
        a.nt = n; return a

    # ---- 残差の合成・ゲート・回転
    def mix(self, a, T0, T, nb, nq=1, nm=0):
        a.T0, a.E = T0, T0 + T; self.t.fn("mix2.cu", "mix", (f"NB={nb}", f"NQ={nq}", f"NM={nm}"))((T + 7) // 8, 288, [a]); self.t.mark("mix")

    def gate(self, T, x, ms, coef, li, js, y):
        """x, y は T 行だけの一時領域の番地。js = 射影の番号の並び (0-2 = q, k, v、3 = MLP)。"""
        J = len(js); g = Gate2A(coef=coef, S=T, J=J, ncf=J); g.ms[0], g.ms[1] = ms; mg = self.t.w.layers[li]["mg"]
        for i, j in enumerate(js): g.x[i], g.w1[i], g.w2[i], g.w3[i], g.y[i] = x[i], mg[j][0], self.at["g", li, j, 1], self.at["g", li, j, 2], y[i]
        m = 16 * J; f, sm = self.g2[m]; f((T + m - 1) // m * J, 4 * m, [g], sm); self.t.mark("gate")

    def rot(self, n, r):
        """rot3: 1 ワープ = 1 トークン。rot2: 1 CTA = 1 トークン。"""
        if self.R3: self.ro[n](min(8 * self.t.nsm, r.n * r.S), 32, [r])
        else: self.ro[n](min(self.t.nsm * (7 if n == 9 else 5), r.n * r.S), n * 32, [r])

    def side_in(self, S, a, nb, nq, nm, li, nws):
        """注意の入力を作り、回転した INT8 を xq / xs に書く。a は出力先以外を埋めた MixA。"""
        t, at = self.t, self.t.at; CH = min(self.CH, S, (at("moe") - at("xb")) // (6 * 4608 * 64) * 64); b = Mix2A.from_buffer_copy(bytes(a) + bytes(C.sizeof(Mix2A) - C.sizeof(a))); b.S = S
        tmp = [at("xb") + i * 4608 * CH for i in range(6)]; assert tmp[5] + 4608 * CH <= at("moe"), "一時領域が足りない"
        nx = nm or nq; s, Q = self.P.rot[(li, "attn_in")]
        for T0 in range(0, S, CH):
            T = min(CH, S - T0)
            for j in range(nq): b.xb[j] = tmp[j] - T0 * 4608; b.nw[j] = 0 if nm else nws[j]
            if nm: b.coef = at("coef") - T0 * nm * 16
            self.mix(b, T0, T, nb, nq, nm)
            if nm: self.gate(T, [tmp[j % nq] for j in range(3)], (a.ms[0] + T0 * 4608, a.ms[1] + T0 * 4608), at("coef"), li, (0, 1, 2), tmp[3:])
            r = R3Args(n=nx, S=T, sg=s, M=self.Q[li, 9]) if self.R3 else RoArgs(n=nx, S=T)
            for j in range(nx):
                z = dict(x=tmp[3 + j] if nm else tmp[j], q=at("xq") + (j * S + T0) * 2304, qs=at("xs") + (j * S + T0) * 4, nw=nws[j] if nm else 0)
                r.s[j] = R3Seg(**z) if self.R3 else RSeg(s=s, M=Q, **z)
            self.rot(9, r); t.mark("rot")
            if self.err is not None:
                for j in range(nx): self.measure("qkv"[j] if nx == 3 else "qkv", li, r.s[j], T, Q=(s, Q), nw=nws[j] if nm else 0)

    def side_mlp(self, S, a, nb, nm, li, nw, xs):
        """MoE の入力。mlpx (BF16) と、ルーター用の INT8 (mlpq、128 列ごとの倍率 xs) を書く。"""
        t, at = self.t, self.t.at; b = Mix2A.from_buffer_copy(bytes(a) + bytes(C.sizeof(Mix2A) - C.sizeof(a))); b.S = S; CH = min(self.CH, S) if nm else S
        o = Mix2A(S=S) if nm else b; o.nw[0], o.xb[0], o.xq[0], o.xs[0] = nw, at("mlpx"), at("mlpq"), xs
        x, y = at("mlpn"), t.base + 16128 * t.max_S      # mlpq の後ろから moe の手前までは空いている
        for T0 in range(0, S, CH):
            T = min(CH, S - T0)
            if nm: b.xb[0] = x - T0 * 4608; b.coef = at("coef") - T0 * 16
            self.mix(b, T0, T, nb, 1, nm)
            if nm: self.gate(T, [x], (a.ms[0] + T0 * 4608, a.ms[1] + T0 * 4608), at("coef"), li, (3,), [y]); o.prev = y - T0 * 4608; self.mix(o, T0, T, 0)

    def measure(self, name, li, r, S, Q, nw=0, g=0):
        """INT8 化の相対誤差: 回転してトークンごとの倍率 1 個 (今の版) と、回転なしで 128 列ごとの倍率 (前の版)。"""
        lib, S = self.t.lib, min(S, 256); lib.n2rt_sync(); K = 3072 if g else 2304; down = lambda p, sh, dt: (lambda a: (lib.n2rt_memcpy_d2h(a.ctypes.data, p, a.nbytes), a)[1])(np.empty(sh, dt))
        x = unbf(down(r.x, (S, K), np.uint16)).astype(np.float64)
        if g: x = x / (1 + np.exp(-unbf(down(g, (S, K), np.uint16)).astype(np.float64)))
        if nw: x = x / np.sqrt((x ** 2).mean(1, keepdims=True) + 1e-6) * down(nw, (2304,), np.float32)
        s, q = down(Q[0], (K,), np.float32), down(Q[1], (3, 3) if g else (9, 9), np.float32); y = down(r.q, (S, K), np.int8).astype(np.float64) * down(r.qs, (S, 1), np.float32); e = lambda a, b: float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
        z = x.reshape(S, -1, 128); m = np.abs(z).max(2, keepdims=True) / 127 + 1e-30; self.err.append((name, li, e(y, R_(x, s, q)), e(np.rint(z / m) * m, z)))

    # ---- 行列積
    def run_in(self, li, S, nx, ls, what="all", r0=0, n=0):
        """nx = 1: q / k / v の入力が同じ。3: 別々 (全域層と、周回の 2 周目以降)。入力は side_in の出力、出力は gemm.cu の版と同じ場所。
        what = "q" (q / o_gate / rpb / sink)、"kv" (k / v / k_wp / v_wp)、"all"。r0 行目から n 行だけ計算する。番地は S 行のときと同じ。"""
        t = self.t; n = n or S - r0; key = (li, S, nx, bool(ls), what, r0, n)
        if key not in self.c:
            at, L = (lambda k: t.at(k) + r0 * LDB[k]), t.w.layers[li]; ls = ls and ls + r0 * 4
            xq, xs = [t.at("xq") + (j * S + r0) * 2304 for j in range(3)], [t.at("xs") + (j * S + r0) * 4 for j in range(3)]
            row, off = 0, {}
            for k, m in KIN: off[k] = row; row += m
            sm = lambda j, **o: (xq[j], xs[j], self.at["w", li], self.at["sw", li], Unit(op=SMALL, **o))
            def u(k, j, op, out, ld, el=2, **o):
                sc = o.pop("sc", 0)
                return [(xq[j], xs[j], self.w + (off[k] + c) * 2304, self.swp(li, off[k] + c), Unit(op=op, out=at(out) + c * el, ldo=ld, sc=sc and sc + c * 4, **o)) for c in range(0, dict(KIN)[k], 128)]
            glob = not L["is_sliding"]; k_, v_ = (1, 2) if nx == 3 else (0, 0)
            Q = u("q_proj", 0, CLIPQ, "q", 3072, sc=L["q_scale"], ls=ls, clip=22.627416997969522) + u("o_gate", 0, PLAIN, "gate", 3072) + u("rpb_proj", 0, REL, "rs", 384, 4, sc=L["rel_scale"], ls=ls, clip=8.)
            Q += [sm(0, out=at("sink"))]; KV = u("k_proj", k_, PLAIN, "kraw", 1024) + ([sm(1, out2=at("kwp"))] if glob else []) + u("v_proj", v_, PLAIN, "vraw", 1024) + ([sm(2, out3=at("vwp"))] if glob else [])
            z = (Q if what != "kv" else []) + (KV if what != "q" else [])
            self.c[key] = list(self.expand([self.eseg(li, k, off[k]) for k, _ in KIN if what == "all" or (k in ("k_proj", "v_proj")) == (what == "kv")])), self.tiles(n, 2304, z)
        ex, g = self.c[key]
        for lr, gr, a in ex: self.ex[lr](gr, 256, [a], X5SM if lr else 0)
        t.mark("exp"); self.rg(min(t.nsm, (n + 127) // 128 * g.nt), 256, [g], RSM)

    def run_o(self, li, S, r0=0, n=0):
        """o_proj: 入力は attn x sigmoid(gate)、出力 oout。r0 行目から n 行だけ計算する。番地は S 行のときと同じ。"""
        t = self.t; S = n or S - r0; key = (li, S, r0)
        if key not in self.c:
            at = lambda k: t.at(k) + r0 * LDB[k]; z = dict(x=at("attn"), g=at("gate"), q=at("gated"), qs=at("gs")); s = self.P.rot[(li, "o_in")][0]
            if self.R3: r = R3Args(n=1, S=S, sg=s, M=self.Q[li, 12]); r.s[0] = R3Seg(**z)
            else: r = RoArgs(n=1, S=S); r.s[0] = RSeg(s=s, M=self.at["M", li], **z)
            self.c[key] = r, list(self.expand([self.eseg(li, "o_proj", NIN)])), self.tiles(S, 3072, [(at("gated"), at("gs"), self.w + c * 3072, self.swp(li, NIN + c), Unit(op=PLAIN, out=at("oout") + c * 2, ldo=2304)) for c in range(0, 2304, 128)])
        r, ex, g = self.c[key]
        self.rot(12, r); t.mark("ogq")
        if self.err is not None: self.measure("o", li, r.s[0], S, Q=self.P.rot[(li, "o_in")], g=t.at("gate"))
        for lr, gr, a in ex: self.ex[lr](gr, 256, [a], X5SM if lr else 0)
        t.mark("exp"); self.rg(min(t.nsm, (S + 127) // 128 * g.nt), 256, [g], RSM)
