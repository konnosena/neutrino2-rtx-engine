"""自作の 1 ステップ (S 行、1-16)。射影は 4 / 5 ビットのまま (w4)、KV・リング・conv の状態はエンジンの物をそのまま使う。"""
from __future__ import annotations
import ctypes as C, os, sys, time
from pathlib import Path
import numpy as np
from . import dk, fkv, graph, w4
from .dk import U, F, I, LDU, Seg, gemv1_args
# (状態の番号, 層, 周) を実行順に
PASSES = [(l, l, 0) for l in range(6)] + [(l + (0, 18, 30)[i], l, i) for i in range(3) for l in range(6, 18)] + [(l, l, 0) for l in range(18, 24)]

NV = 200058
LDY = 8664                                           # 射影の出力 f32: q 3072, o_gate 3072, k 1024, v 1024, rpb 384, sink 24, kwp 32, vwp 32
OQ, OG, OK, OV, OR, OS, OW = 0, 3072, 6144, 7168, 8192, 8576, 8600

class Rot(C.Structure): _fields_ = [(n, U) for n in ("sg", "Q", "u", "B", "xb", "xq", "xs")] + [("ldu", I), ("pad", I)]
class PreA(C.Structure):
    _fields_ = [(n, U) for n in ("prev", "upd", "cw", "st", "hout")] + [("bs", U * 4), ("q", U), ("nw", U * 3), ("ms", U * 2), ("mq", U), ("cf", U), ("z", U), ("r", Rot * 3), ("S", I), ("K", I)]
class RotA(C.Structure): _fields_ = [("y", U), ("nw", U * 3), ("r", Rot * 3), ("S", I), ("J", I), ("K", I), ("pad", I)]
class CvI(C.Structure): _fields_ = [("src", U), ("st", U), ("cols", I), ("lds", I)]
class RgI(C.Structure): _fields_ = [("k", U), ("r", U), ("n", C.c_int64)]
class PSeg(C.Structure): _fields_ = [("w", U), ("x", U)]
class PartA(C.Structure): _fields_ = [("s", PSeg * 3), ("out", U)] + [(n, I) for n in ("J", "rows", "cols", "ldx", "S")]
class G2A(C.Structure): _fields_ = [("w2", U * 3), ("w3", U * 3), ("g", U), ("z", U), ("cf", U), ("y", U), ("J", I), ("S", I)]
class QkvA(C.Structure): _fields_ = [("y", U), ("yk", U * 2), ("qs", U), ("rs", U), ("ls", U), ("w", U * 2), ("st", U * 2), ("q", U), ("r", U), ("sk", U), ("kv", U * 2)] + [(n, I) for n in ("S", "dyn", "ldk", "ldy")]
class HArgs(C.Structure): _fields_ = [("s", Seg), ("lg", U), ("best", U), ("S", I), ("ng", I)]
class TArgs(C.Structure): _fields_ = [("s", Seg), ("lg", U), ("best", U), ("lut", U), ("S", I), ("ng", I)]
class SideA(C.Structure): _fields_ = [(n, U) for n in ("pay", "off", "bits", "rs", "sg", "q9")]
class MoA(C.Structure): _fields_ = [("g", SideA), ("d", SideA)] + [(n, U) for n in ("lut", "xq", "sx", "it", "h", "hq", "hs", "out", "part", "cnt")] + [("S", I), ("ni", I)]
class OgrA(C.Structure): _fields_ = [(n, U) for n in ("acc", "den", "y", "sg", "Q", "B", "u")] + [(n, I) for n in ("ldy", "np", "S", "K")]
class NearA(C.Structure): _fields_ = [(n, U) for n in ("q", "rs", "rel", "sink", "k", "v")] + [("hs", C.c_int64)] + [(n, U) for n in ("nk", "nv", "sealed", "ppos", "acc", "den")] + [("S", I), ("nseg", I), ("nr", I), ("r0", I)]
class FarA(C.Structure): _fields_ = [(n, U) for n in ("q", "rs", "rel", "sink", "k0", "k1", "ks", "v0", "v1", "vs", "kperm", "vperm", "kstd", "kmean", "kms", "sealed", "ppos", "acc", "den")] + [(n, I) for n in ("S", "nb64", "nb16", "seed_k", "seed_v", "nc")] + [("eps", C.c_float), ("nr", I), ("r0", I), ("pad", I)]

unbf = lambda a: (a.astype(np.uint32) << 16).view(np.float32)

def rotate_rows(W, B, K, s, Q):
    """W の各行に R を掛ける (R は直交なので W x = (R W) (R x))。"""
    H = np.asarray(w4.R.sylvester_np(B), np.float64)
    return np.einsum("kj,njb->nkb", Q.astype(np.float64), (W.astype(np.float64) * s).reshape(-1, K, B) @ H).reshape(W.shape)


def head_args(H, u, lg, best, S):
    """lm_head の 4 段: [(カーネル, 格子, スレッド, 引数, 共有メモリー)]。u = f16 [S][LDU]、lg = f32 [S][NV]、best = u64 [S]。"""
    m, r = min(S, 8), []
    for k, name, bits, per, th, sm in (("T", "headt", 2, 256, 256, 4352 + 16384 + 96 + 2 * m * 2320), ("3", "head3", 3, 256, 512, 256 + 8192 + m * LDU * 2), ("4", "head4", 4, 128, 512, 12288 + m * LDU * 2), ("raw", "head4", 16, 128, 512, 12288 + m * LDU * 2)):
        s = Seg(H.q[k], 0, H.sc.get(k, 0), H.ids[k], u, 0, H.rows[k], 2304, bits, LDU, NV, 0); ng = (H.rows[k] + per - 1) // per
        r.append((name, ng * ((S + 7) // 8), th, [TArgs(s, lg, best, H.lut, S, ng) if k == "T" else HArgs(s, lg, best, S, ng)], sm))
    return r

class Pass: __slots__ = ("p", "li", "it", "L", "S", "pos0", "state", "k", "v")


class DStep:
    ROW = dict(u=3 * LDU * 2, y=LDY * 4, z=3 * 4608 * 2, cf=24, g=3 * 12 * 64 * 4, gy=3 * 2304 * 4, uo=LDU * 2, um=LDU * 2, xb=4608, xq=2304, sx=4,
               idx=64, w=32, q=6144, rs=1536, sink=48, tok=4, pos=4, ls=4, best=8)
    NH = 10
    ST = 8192 + 2 * 9216 + 4096          # 周回ごとに残す物 (1 行): k / v の生の出力、o_proj と MoE の出力、新しい K / V

    def __init__(self, engine, smax=16, share=None):
        from fermion._neutrino2._gpu import _cuda_rt as crt
        from .tk import Cu
        self.e, self.r, self.crt, self.lib, self.w = engine, engine.prefill, crt, engine.prefill.lib, engine.weights
        self.S = smax; self.shared = share is not None      # 重みを別の DStep から借りる (試験用)
        self.P, self.H = (share.P, share.H) if share else (w4.upload(self.lib), w4.upload_head(self.lib)); self.hd = C.c_void_p(getattr(engine.prefill.handle, "value", engine.prefill.handle)); self.cu = Cu(self.lib); dk.setup(self.cu.d); self.fns = {}; self.bufs = []; self.nbytes = self.P.size + self.H.size
        self._small(); n = 0; self.off = {}
        for k, b in self.ROW.items(): self.off[k] = n; n += (b * smax + 255) & ~255
        for i in range(self.NH): self.off["h", i] = n; n += 9216 * smax
        self.base = self.alloc(n); f = next(x for x in engine._slot0_views.full if x is not None); assert f.kv_quant == 2, "fkv5_3.48b だけに対応"
        self.fk = fkv.find_passes(self.hd.value, f.cap); need = [i for i, x in enumerate(engine._slot0_views.full) if x is not None]; assert sorted(self.fk) == need, (sorted(self.fk), need)

    # ---- 部品
    def fn(self, file, name, **defs):
        d = tuple(f"{k}={v}" for k, v in defs.items()); k = (file, d)
        if k not in self.fns: self.fns[k] = self.cu.module(dk.compile_file(file, d))
        if (k, name) not in self.fns: self.fns[k, name] = self.cu.fn(self.fns[k], name)
        return self.fns[k, name]
    def sbase(self):
        """静的な共有変数が始まる番地を、このカードで実際に調べる。"""
        if not hasattr(self, "_sb"): p = self.alloc(256); self.h2d(p, np.full(1, 0xFFFFFFFF, np.uint32)); self.fn("host1.cu", "sbase")(1, 32, [p]); self.lib.n2rt_sync(); self._sb = dk.sb_ok(int(self.d2h(p, 1, np.uint32)[0]))      # 読み込み前 (dk.check) の値とも照合
        return self._sb
    def alloc(self, n): b = self.crt.CudaBuffer(self.lib, int(n)); self.bufs.append(b); self.nbytes += int(n); return int(b.ptr)
    def warm(self, widths=()):
        """1 トークンのグラフと、下書きの検証のグラフを先に作る。"""
        self._tables(); self.gs[1] = self.graph(1)
        for S in widths: self.gs["v", S] = self.graph(S, False)
    def free(self):
        self.lib.n2rt_sync(); [g.free() for g, _ in getattr(self, "gs", {}).values()]; [b.free() for b in self.bufs]; self.bufs, self.gs = [], {}
        if not self.shared: [self.lib.n2rt_free(x.base) for x in (self.P, self.H)]
    def at(self, k): return self.base + self.off[k]
    def d2h(self, p, shape, dt):
        a = np.empty(shape, dt); r = self.lib.n2rt_memcpy_d2h(a.ctypes.data, int(p), a.nbytes); assert r == 0, (hex(int(p)), a.nbytes, r); return a
    def h2d(self, p, a): a = np.ascontiguousarray(a); r = self.lib.n2rt_memcpy_h2d(int(p), a.ctypes.data, a.nbytes); assert r == 0, r

    def _small(self):
        """BF16 / f32 の小さい行列を f16 にする。u を使う物は同じ回転を先に掛けておく。"""
        blob, at, off = [], 0, {}
        def put(k, a):
            nonlocal at
            b = np.ascontiguousarray(a, np.float16); assert np.isfinite(b).all(), k; b = b.tobytes(); b += bytes(-len(b) % 256); off[k] = at; blob.append(b); at += len(b)
        f = self.lib.n2_get_moe_ptrs; f.argtypes = [C.c_void_p, C.c_int, C.c_int] + [C.POINTER(C.c_uint64)] * 7; f.restype = C.c_int; self.moe = []
        for li, L in enumerate(self.w.layers):
            g = []
            for side in (0, 1):
                o = [C.c_uint64() for _ in range(7)]; assert f(getattr(self.r.handle, "value", self.r.handle), li, side, *[C.byref(x) for x in o]) == 0; g.append([x.value for x in o])
            self.moe.append(g); rin = w4.rotation(li, "q_proj", 2304)
            for k, n in (("sink_w", 24), ("k_wp", 32), ("v_wp", 32)):
                if L[k]: put((li, k), rotate_rows(unbf(self.d2h(L[k], (n, 2304), np.uint16)), *rin))
            sg, q9 = self.d2h(g[0][4], 2304, np.float32), self.d2h(g[0][5], (9, 9), np.float32)
            put((li, "router"), rotate_rows(self.d2h(L["router_w"], (128, 2304), np.float32), 256, 9, sg, q9))
            for j, t in enumerate(L["mg"] or ()):
                put((li, "w1", j), unbf(self.d2h(t[0], (64, 4608), np.uint16)))
                for i in (1, 2): put((li, f"w{i + 1}", j), self.d2h(t[i], (2304, 64), np.float32))
        b = np.frombuffer(b"".join(blob), np.uint8); p = self.alloc(len(b)); self.h2d(p, b); self.sm = {k: p + v for k, v in off.items()}; self.sm_bytes = len(b)

    # ---- 1 ステップの手順 (S ごとに 1 回だけ作る)
    def build(self, S, commit=True):
        """[(名前, 関数, 格子, スレッド, 引数の並び, 共有メモリー, 直前と並行か) か (名前, Python 関数)] を作る。状態 (conv、環) は最後の commit だけが書く。"""
        at, w, P = self.at, self.w, self.P; V = self.e._slot0_views; prog = []; plain = dict(PLAIN=1); g8 = (S + 7) // 8; ci, rg = [], []
        def add(name, f, grid, th, args, smem=0, par=False): prog.append((name, f, grid, th, args, smem, par))      # par = 直前の物と並行でよい
        t1 = lambda n: self.fn("trunk1.cu", n, **plain); hs = [at(("h", i)) for i in range(self.NH)]
        add("emb", t1("emb"), S, 288, [at("tok"), int(w.embed_ptr), int(w.embed_norm_w), hs[0], at("best"), I(S)])
        prev, upd, pw, bs, saved, msg = hs[0], 0, None, [], None, None
        def take(*x): u = {*x, *bs, *(msg or ()), *((saved[0], *saved[1]) if saved else ())}; return next(b for b in hs if b not in u)     # 使っていない h の置き場
        def pre(a, nb, nq, nm, name): a.S, a.K = S, nm or nq + 4 * bool(a.r[0].B); add(name, self.fn("trunk1.cu", "pre", NB=nb, NQ=nq, NM=nm), S * a.K, 288, [a])
        def upd_args(a, hout):
            a.prev, a.upd, a.hout = prev, upd, hout if upd else 0
            if upd: a.cw, a.st = pw
        def gates(li, js, nws, rots, nm):
            a = PartA(out=at("g"), J=nm, rows=64, cols=4608, ldx=3 * 4608, S=S); b = G2A(g=at("g"), z=at("z"), cf=at("cf"), y=at("gy"), J=nm, S=S); c = RotA(y=at("gy"), S=S, J=nm, K=nm + 4 * bool(rots[0].B))
            for i, j in enumerate(js): a.s[i] = PSeg(self.sm[li, "w1", j], at("z") + i * 9216); b.w2[i], b.w3[i] = self.sm[li, "w2", j], self.sm[li, "w3", j]; c.nw[i], c.r[i] = nws[i], rots[i]
            add("g1", t1("part"), 12 * nm * g8, 128, [a]); add("g2", t1("g2"), 36 * nm * g8, 128, [b]); add("rot", t1("rot"), S * c.K, 288, [c])
        def seg(li, k, u, out, ldu, ldo): p = P[li, k]; return Seg(p.q, p.hi, p.sc, p.A, u, out, p.rows, p.cols, p.bits, ldu, ldo, 0)
        for ip, (p, li, it) in enumerate(PASSES):
            L = w.layers[li]; glob, bound = not L["is_sliding"], bool(L["is_boundary"]); conv = [int(x) for x in V.conv[p]]; kv, oo, mo, nk, nv = self.stash(p, S)
            if li == 6 and it:                                              # 前の周の h を確定する (混合なし)
                a = PreA(S=S, K=1); hf = take(prev); upd_args(a, hf); add("fin", t1("conv"), S, 288, [a]); msg = (bs[2], hf); bs = saved[1][:]; prev, upd = saved[0], 0
            a = PreA(); nb = len(bs); hnew = take(prev) if upd else prev; upd_args(a, hnew)
            for i, b in enumerate(bs): a.bs[i] = b
            nq, nm = 3 if glob else 1, 3 if msg and L["is_loop"] else 0; a.q = L["attn_res_q"] or 0
            nws = [L["q_norm"], L["k_norm"], L["v_norm"]] if glob else [L["in_norm"]] * 3; s, Q = P.rot[li, "attn_in"]; pq = P[li, "q_proj"]
            rots = [Rot(sg=s, Q=Q, u=at("u") + j * LDU * 2, B=pq.B if pq.rank and j == 0 else 0, ldu=3 * LDU) for j in range(3)]
            for j in range(3): a.nw[j], a.r[j] = nws[j], rots[j]
            if nm: a.ms[0], a.ms[1] = msg; a.mq = int(w.message_input_q) + (li - 6) * 36864; a.cf, a.z = at("cf"), at("z"); a.r[0].B = 0
            pre(a, nb, nq, nm, "pre")
            if li == 6 and it == 0: saved = (hnew, bs[:])
            if nm: gates(li, (0, 1, 2), nws, rots, 3)
            u, y = [at("u") + j * LDU * 2 for j in range(3)], at("y"); ik, iv = (1, 2) if glob or nm else (0, 0); T = 3 * LDU
            sm16 = lambda k, uu, o, n: Seg(self.sm[li, k], 0, 0, 0, uu, y + o * 4, n, 2304, 16, T, LDY, 0)
            segs = [seg(li, "q_proj", u[0], y + OQ * 4, T, LDY), seg(li, "o_gate", u[0], y + OG * 4, T, LDY), seg(li, "k_proj", u[ik], kv, T, 2048), seg(li, "v_proj", u[iv], kv + 4096, T, 2048),
                    seg(li, "rpb_proj", u[0], y + OR * 4, T, LDY), sm16("sink_w", u[0], OS, 24)]
            if glob: segs += [sm16("k_wp", u[1], OW, 32), sm16("v_wp", u[2], OW + 32, 32)]
            self.gemv(add, "gemv_in", segs, S, 128)
            k = QkvA(y=y, qs=L["q_scale"], rs=L["rel_scale"], ls=at("ls") if glob else 0, q=at("q"), r=at("rs"), sk=at("sink"), S=S, dyn=int(glob), ldk=2048, ldy=LDY)
            for i, n in enumerate("kv"): k.yk[i], k.w[i], k.st[i], k.kv[i] = kv + i * 4096, L[n + "_sw"] if glob else L[n + "_sconv_w"], conv[i], (nk, nv)[i]; ci.append(CvI(kv + i * 4096, conv[i], 1024, 2048))
            ci += [CvI(oo, conv[2], 2304, 2304), CvI(mo, conv[3], 2304, 2304)]
            add("qkv", t1("qkv"), 3 * S, 512, [k])
            c = Pass(); c.p, c.li, c.it, c.L, c.S, c.k, c.v = p, li, it, L, S, nk, nv; og = OgrA(y=y, ldy=LDY, S=S); og.np, og.acc, og.den = self.attn_own(add, prog, c)
            if not glob: rk, rv, n = V.slide[p]; rg += [RgI(nk, int(rk), n), RgI(nv, int(rv), n)]
            s, Q = P.rot[li, "o_in"]; po = P[li, "o_proj"]; og.sg, og.Q, og.B, og.u = s, Q, po.B if po.rank else 0, at("uo"); og.K = 1 + 4 * bool(og.B); add("ogr", t1("ogr"), S * og.K, 384, [og])
            self.gemv(add, "gemv_o", [seg(li, "o_proj", at("uo"), oo, LDU, 2304)], S, 64)
            prev = hnew
            if bound: bs.append(hnew); prev = 0
            hmid = take(prev); upd, pw = oo, (L["post_attn_conv_w"], conv[2])
            a = PreA(); upd_args(a, hmid); nm = 1 if msg and L["is_loop"] else 0
            for i, b in enumerate(bs): a.bs[i] = b
            a.q = L["mlp_res_q"]; g = self.moe[li][0]; rt = Rot(sg=g[4], Q=g[5], u=at("um"), xb=at("xb"), xq=at("xq"), xs=at("sx"), ldu=LDU); a.nw[0], a.r[0] = L["post_attn_norm"], rt
            if nm: a.ms[0], a.ms[1] = msg; a.mq = int(w.message_input_q) + (li - 6) * 36864 + 3 * 9216; a.cf, a.z = at("cf"), at("z")
            pre(a, len(bs), 1, nm, "mid")
            if nm: gates(li, (3,), [L["post_attn_norm"]], [rt], 1)
            a = PartA(out=at("g"), J=1, rows=128, cols=2304, ldx=LDU, S=S); a.s[0] = PSeg(self.sm[li, "router"], at("um"))
            add("router", t1("part"), 12 * g8, 128, [a])
            add("top", t1("top"), S, 128, [at("g"), L["router_b"], at("idx"), at("w"), I(S), self.items() if S == 1 else 0])
            self.moe_own(add, li, S, mo); prev, upd, pw = hmid, mo, (L["post_mlp_conv_w"], conv[3])
            prog.append(("probe", (p, li, it, prev, upd, pw)))
            if li == 17 and it == 2: msg = saved = None
        a = PreA(); upd_args(a, 0)
        for i, b in enumerate(bs): a.bs[i] = b
        a.q = int(w.final_input_q); a.nw[0] = int(w.final_norm_w); H = self.H; a.r[0] = Rot(sg=H.sg, Q=H.Q, u=at("um"), xb=at("xb"), ldu=LDU)
        pre(a, len(bs), 1, 0, "final")
        for i, (name, *x) in enumerate(head_args(H, at("um"), self.lg(S), at("best"), S)): add(name + ("r" if i == 3 else ""), self.fn("head1.cu", name), *x, par=i > 0)
        self.commit_args(S, ci, rg)
        if commit: add("commit", t1("commit"), len(ci) + len(rg), 288, self._cm[S][:4] + [I(S)], par=True)
        return prog

    def commit_args(self, S, ci, rg):
        """状態の書き込みの一覧 (最後の節点。lm_head と並行)。"""
        if not hasattr(self, "_cm"): self._cm = {}
        if S in self._cm: return
        a, b = (CvI * len(ci))(*ci), (RgI * len(rg))(*rg); n = C.sizeof(a); p = self.alloc(n + C.sizeof(b)); self.h2d(p, np.frombuffer(bytes(a) + bytes(b), np.uint8)); self._cm[S] = [p, p + n, self.at("pos"), I(len(ci)), I(len(rg))]
    def stash(self, p, S):
        """周回 p の、最後まで残す物の番地: k / v の生の出力 f32 [S][2048]、o_proj と MoE の出力 f32 [S][2304]、新しい K と V BF16 [8][S][128]。"""
        if not hasattr(self, "_st"): self._st = self.alloc(48 * self.S * self.ST)
        b = self._st + p * self.S * self.ST; return b, b + S * 8192, b + S * 17408, b + S * 26624, b + S * 28672
    def gemv(self, add, name, segs, S, per): ga, grid, sm = gemv1_args(segs, S, per); add(name, self.fn("gemv1.cu", "gemv", **self.GV), grid, 4 * per, [ga], sm)
    def lg(self, S):
        """logits の置き場 [S][NV]。エンジンの場所へ直接書く (サンプラーがそのまま読む)。検証用に確保されていない構成では S > 1 だけ自前。"""
        p = int(self.lib.n2_get_logits_ptr(self.hd)); b, n = C.c_uint64(), C.c_size_t(); f = self.cu.d.cuMemGetAddressRange_v2; f.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64]
        assert f(C.byref(b), C.byref(n), p) == 0
        if p + S * NV * 4 <= b.value + n.value: return p
        if not hasattr(self, "_lg"): self._lg = self.alloc(self.S * NV * 4)
        return self._lg

    def attn_own(self, add, prog, c):
        """圧縮していないキー (環か half の置き場) + fkv5 の封印済みブロック。部分和の数と置き場を返す。"""
        at, S, L, p, V = self.at, c.S, c.L, c.p, self.e._slot0_views; R = [(o, min(8, S - o)) for o in range(0, S, 8)]      # クエリーは 8 行ずつ
        if not hasattr(self, "_acc"):
            self.nb64 = max(int(x.view(np.int32)[3]) for x in self.fk.values()); self.stag = fkv.stag(self.cu.d, int(next(iter(self.fk.values()))[19])); self.nc = min(18 if self.NCFIX else max(1, dk.SM // 4), max(1, -(-self.nb64 // 16)))        # 頭 8 個 x nc の CTA が、1 SM に 2 個ずつで 1 度に載る数
            self.ng = -(-self.stag // 32768)
            n = max(5, self.nc + self.ng); self._acc = (self.alloc(n * self.S * 12288), self.alloc(n * self.S * 96))
        acc, den = self._acc; NK = lambda n: (3 * n + 7) // 8
        com = lambda o, n: dict(q=at("q") + o * 6144, rs=at("rs") + o * 1536, rel=L["relT"], sink=at("sink") + o * 48, ppos=at("pos"), S=S, nr=n, r0=o)
        near = lambda o, n: dict(nk=c.k, nv=c.v, acc=acc + o * 12288, den=den + o * 96, **com(o, n)); fn = lambda k, m, n, **x: self.fn("attn1.cu", k, MODE=m, NQ=NK(n), **x)
        if L["is_sliding"]:
            rk, rv, n = V.slide[p]; assert n in (1024, 2048), n; ns = 4 + (S > 1)
            for o, m in R: add("near", fn("at_near", 0, m), 8 * ns, 512, [NearA(k=int(rk), v=int(rv), hs=n * 128, nseg=4, **near(o, m))], par=o > 0)
            return ns, acc, den
        s = self.fk[p]; i32 = s.view(np.int32); a = [int(x) for x in s]
        for o, m in R:
            add("near_g", fn("at_near", 1, m), 8 * self.ng, 512, [NearA(k=a[19], v=a[20], hs=self.stag, nseg=self.ng, sealed=a[21], **near(o, m))], par=o > 0)
            add("far", fn("at_far", 1, m, **({"NCFIX": 1} if self.NCFIX else {})), 8 * self.nc, 512, [FarA(k0=a[13], k1=a[14], ks=a[15], v0=a[16], v1=a[17], vs=a[18], kperm=a[7], vperm=a[8], kstd=a[6], kmean=a[9], kms=a[10], sealed=a[21],
                acc=acc + (self.ng * S + o) * 12288, den=den + (self.ng * S + o) * 96, nb64=int(i32[3]), nb16=int(i32[4]), seed_k=int(i32[8]), seed_v=int(i32[9]), nc=self.nc, eps=self.far_eps, **com(o, m))], par=True)
        c.pos0 = 0; prog.append(("kvw", lambda c=c: V.full[p].write(c.pos0, c.k, c.v, S, **({} if c.pos0 else dict(q_ptr=at("q"), q_sh=128, q_ss=3072))))); return self.ng + self.nc, acc, den
    GV = dict(DEP=1, CPS=2, EARLY=int(os.environ.get("N2_FASTDEC_EARLY", 1)))
    NCFIX = os.environ.get("N2_FASTDEC_NCFIX") == "1"              # 試験用: 全域注意の分け方を以前の版と同じにする (足す順番まで同じになる)
    far_eps = 0.0; use_graph = True; MOE = "moe5.cu"; DEPM = 3
    def items(self):
        """エキスパートの仕事の一覧の番地。"""
        if not hasattr(self, "_mw"): self._mw = (self.alloc(64 * 64), self.alloc(256 * 4608), self.alloc(256 * 1152), self.alloc(1024), self.alloc(8 * 72 * 1024 + 512) if self.S > 1 else 0)
        return self._mw[0]
    def moe_own(self, add, li, S, mo):
        """8 行ずつ: 仕事の一覧 → 入力側 → h の回転 → 出力側。"""
        g, d = self.moe[li]; J, Z = (1, 2) if S == 1 else (4, 1); at = self.at
        self.items(); it, h, hq, hs, pt = self._mw; ct = pt + 8 * 72 * 1024; fn = lambda n: self.fn(self.MOE, n, JM=J, DEP=self.DEPM, CPS=2, ZG=Z, **({} if self.MOE != "moe5.cu" else {"SB": self.sbase()} if J == 1 else dk.sb_def(self.sbase())))
        for o in range(0, S, 8):
            s = min(8, S - o); ni = 8 * s; out = mo + o * 9216
            a = MoA(SideA(*g[:6]), SideA(*d[:6]), g[6], at("xq") + o * 2304, at("sx") + o * 4, it, h, hq, hs, out, pt, ct, s, ni)
            if S > 1: add("plan", fn("mo_plan"), 1, 256 if S > 1 else 32, [at("idx") + o * 64, at("w") + o * 32, it, ct, I(s), I(ni)])
            add("gu", fn("mo_gu"), ni * 18 // Z, 512, [a], 0 if J == 1 and self.MOE == "moe5.cu" else 4352 + J * (16 + 2048 * Z + 2336) + 256); add("hrot", fn("mo_h"), ni * J, 288, [a]); add("dn", fn("mo_dn"), 72 * s, 512, [a], 0 if J == 1 and self.MOE == "moe5.cu" else 4352 + J * (2048 + 64) + 1024 + 16 + 8 * J * 1184 + 256)

    def run(self, toks, pos, prof=None, probe=None):
        """toks を位置 pos から S 行で計算する。最後の正規化済みの h (BF16 [S][2304]) の番地を返す。"""
        S = len(toks); self.h2d(self.at("tok"), np.asarray(toks, np.int32)); self.h2d(self.at("pos"), np.asarray([pos, S], np.int32)); self.lib.n2rt_pf_log_scale(pos, S, 0.1, 8192.0, self.at("ls"), None)
        if not hasattr(self, "progs"): self.progs = {}
        if S not in self.progs: self.progs[S] = self.build(S)
        for x in self.progs[S]:
            if len(x) == 2:
                if x[0] == "probe":
                    if probe: probe(self, *x[1])
                    continue
                if x[0] == "kvw": x[1].__defaults__[0].pos0 = pos
                if prof is not None: self.lib.n2rt_sync(); t = time.perf_counter()
                x[1]()
            else:
                if prof is not None: self.lib.n2rt_sync(); t = time.perf_counter()
                x[1](x[2], x[3], x[4], x[5])
            if prof is not None: self.lib.n2rt_sync(); prof.setdefault(x[0], []).append(time.perf_counter() - t)
        return self.at("xb")

    def graph(self, S, commit=True):
        """S 行の手順をグラフにする。Python の処理 (fkv5 への書き込み) は後回しの一覧へ。"""
        from . import graph
        st, after, cut, np_ = [], [], 0, 0             # cut: 1 行のときは、始めの self.cut 周回と残りの 2 本に分ける (次の歩の頭を先に走らせるため)
        for x in self.build(S, commit):
            if len(x) == 2:
                if x[0] == "kvw": after.append(x[1])
                elif x[0] == "probe":
                    np_ += 1
                    if S == 1 and commit and np_ == self.cut: cut = len(st)
                else: raise RuntimeError("グラフにできない処理: " + x[0])
            elif x[6]: st[-1].append(x)
            else: st.append([x])
        if not cut: return graph.Graph(self.cu, st), after
        a, b = graph.Graph(self.cu, st[:cut]), graph.Graph(self.cu, st[cut:]); return graph.Pair(a, b), after

    def upload(self, toks, pos, n): S = len(toks); x = self.inp; x[:S] = toks; x[64], x[65] = pos, n; x[128:128 + S] = self.ls[pos:pos + S].view(np.uint32); self.h2d(self.at("tok"), x)
    pend = None
    @property
    def pack(self):
        if not hasattr(self, "_pk"): self._pk = self.alloc(len(self.fk) * 65536)
        return self._pk
    def _tables(self):
        if not hasattr(self, "gs"):
            n = int(self.e.max_seq) if hasattr(self.e, "max_seq") else 131072; b = self.crt.CudaBuffer(self.lib, 4 * n); self.lib.n2rt_pf_log_scale(0, n, 0.1, 8192.0, b.ptr, None); self.lib.n2rt_sync()
            self.gs, self.ls, self.lsd = {}, self.d2h(b.ptr, n, np.float32), b; self.bufs.append(b); self.nls = n; self.nbytes += 4 * n; self.inp = np.zeros(192, np.uint32); assert self.off["pos"] - self.off["tok"] == 256 and self.off["ls"] - self.off["tok"] == 512
    def run_graph(self, toks, pos):
        S = len(toks); self._tables()
        if S not in self.gs: self.gs[S] = self.graph(S)
        g, after = self.gs[S]; self.ah = None; self.upload(toks, pos, S); g.launch()
        for f in after: f.__defaults__[0].pos0 = pos; f()

    def verify(self, toks):
        """続きの候補 toks (先頭は確定済みのトークン) を 1 回で計算し、各行の最大のトークンを返す。状態は進めない (commit で進める)。"""
        self.cu.d.cuCtxSetCurrent(self.cu.ctx); self.ah = None; S = len(toks); pos = int(self.lib.n2_get_pos(self.hd)); self._tables()
        if ("v", S) not in self.gs: self.gs["v", S] = self.graph(S, False)
        self.upload(toks, pos, 0); self.gs["v", S][0].launch(); self.pend = (S, pos); b = self.d2h(self.at("best"), S, np.uint64); return [0xffffffff - int(x & 0xffffffff) for x in b]
    def commit(self, n):
        """直前の verify のうち、先頭の n 行を確定する。"""
        S, pos = self.pend; self.pend = None; assert 1 <= n <= S; self.h2d(self.at("pos"), np.array([pos, n], np.int32)); f = self.fn("trunk1.cu", "commit", PLAIN=1); a = self._cm[S]
        f(a[3].value + a[4].value, 288, a[:4] + [I(S)])
        for i, x in enumerate(self.gs["v", S][1]):
            c = x.__defaults__[0]; k, v = c.k, c.v
            if n < S: k = self.pack + i * 65536; v = k + 32768; [self.lib.n2rt_copy_kv_slice(s, S, 0, d, n, 0, n, 8, 256, None) for s, d in ((c.k, k), (c.v, v))]
            self.e._slot0_views.full[c.p].write(pos, k, v, n)
        r = self.lib.n2_set_pos(self.hd, pos + n); assert r == 0, r
    # ---- 1 トークンの歩。次の歩の始めの cut 周回を、いまの最大のトークンで先に走らせておく (ホストの処理の間、GPU を空けないため)。
    # 状態 (conv、環、KV) は歩の終わりにだけ書くので、予想が外れたら捨てるだけでよい。状態を変える物は ah を None にすること
    cut, CAP, ah, sl = 6, 4096, None, None
    def _host(self):
        """GPU から直接書ける固定 RAM (結果 64 B + 候補 32 KB) と、待つための印。"""
        d, ck, P, V = self.cu.d, self.cu.ck, C.c_void_p, C.c_uint64; n = 64 + 8 * self.CAP; h, g, e = P(), V(), P()
        d.cuMemHostAlloc.argtypes = [C.POINTER(P), C.c_size_t, C.c_uint]; d.cuMemHostGetDevicePointer_v2.argtypes = [C.POINTER(V), P, C.c_uint]; d.cuEventCreate.argtypes = [C.POINTER(P), C.c_uint]; d.cuEventRecord.argtypes = [P, P]; d.cuEventSynchronize.argtypes = [P]
        ck(d.cuMemHostAlloc(C.byref(h), n, 2)); ck(d.cuMemHostGetDevicePointer_v2(C.byref(g), h, 0)); ck(d.cuEventCreate(C.byref(e), 2))      # 2 = 時刻を記録しない
        self.hmem, self.hp, self.ev = h, g.value, e; b = (C.c_char * n).from_address(h.value); self.hbest = np.frombuffer(b, np.uint64, 1); self.hmx = np.frombuffer(b, np.float32, 1, 8); self.hcnt = np.frombuffer(b, np.uint32, 1, 12)
        self.hlist = np.frombuffer(b, np.uint32, 2 * self.CAP, 64).reshape(-1, 2); self.cnt = self.alloc(256); self.h2d(self.cnt, np.zeros(1, np.uint32))
    def step(self, tok, temp=None, ahead=True):
        """1 トークン進め、次の最大のトークンを返す。logits はエンジンの場所に残る。temp: 標本化の温度 (候補を shortlist で受け取れる)。ahead: 次の歩の頭を先に走らせる。"""
        d = self.cu.d; d.cuCtxSetCurrent(self.cu.ctx); pos = int(self.lib.n2_get_pos(self.hd)); self.sl = None
        if not (self.use_graph and pos):
            self.ah = None; self.run([tok], pos); b = self.d2h(self.at("best"), 1, np.uint64); r = self.lib.n2_set_pos(self.hd, pos + 1); assert r == 0, r; return 0xffffffff - int(b[0] & 0xffffffff)
        self._tables()
        if 1 not in self.gs: self.gs[1] = self.graph(1)
        if not hasattr(self, "hmem"): self._host()
        g, after = self.gs[1]; hit = self.ah == (pos, tok); self.ah = None; at = self.at; lg = self.lg(1); self.hits += hit
        if hit: g.b.launch()
        else: self.upload([tok], pos, 1); g.launch()
        if temp: self.fn("host1.cu", "cand")(49, 256, [at("best"), lg, self.cnt, self.hp + 64, C.c_double(temp), I(self.CAP)])
        self.fn("host1.cu", "pub")(1, 1, [at("best"), lg, self.cnt, self.hp, at("tok"), at("pos"), at("ls"), int(self.lsd.ptr), I(self.nls)]); self.cu.ck(d.cuEventRecord(self.ev, None))
        for f in after: f.__defaults__[0].pos0 = pos; f()
        def adv(): r = (self.set_pos or self.lib.n2_set_pos)(self.hd, pos + 1); assert r == 0, r
        # n2_set_pos は、64 トークンごとに KV のブロックを封印する。封印は待ち合わせなしに走るので、計算と KV の書き込みが終わる前に呼ぶと、壊れたブロックが残る。
        # 封印の無い歩では GPU の仕事が無いので、計算の間に済ませてよい
        seal, go = (pos + 1) % 64 == 0, ahead and self.cut and pos + 2 < self.nls
        if seal: self.cu.ck(d.cuCtxSynchronize()); adv(); self.cu.ck(d.cuCtxSynchronize())
        else: adv()
        if go: g.a.launch()
        self.cu.ck(d.cuEventSynchronize(self.ev)); best = 0xffffffff - int(self.hbest[0] & 0xffffffff)
        if temp: self.sl = (best, temp)
        if go: self.ah = (pos + 1, best)
        return best
    hits, set_pos = 0, None
    def shortlist(self):
        """直前の歩の (最大のトークン, 標本化の候補 LogitsShortlist)。候補が多すぎたとき、温度なしの歩のときは None。"""
        if self.sl is None: return None
        (best, t), self.sl, n = self.sl, None, int(self.hcnt[0])
        if n > self.CAP: return None
        from fermion._neutrino2.runtime import LogitsShortlist
        a = self.hlist[:n]; a = a[np.argsort(a[:, 0])]; return best, LogitsShortlist(a[:, 0].astype(np.int64), a[:, 1].copy().view(np.float32), float(self.hmx[0]), float(t))
