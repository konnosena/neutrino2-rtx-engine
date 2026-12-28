"""幹 (専門家と注意以外) の速い経路。入口は install(runtime)。

1 パスの流れ (S = ブロックのトークン数、p = パス番号):
  mix (前の MoE の conv + h + 残差の合成 + 正規化 → INT8) → [gate: 周回のメッセージ] → gemm (q, o_gate, rpb, sink, k, v を 1 回で)
  → kv (conv と正規化) → 注意 → ogq (o_gate を掛けて INT8) → gemm (o_proj) → mix (注意後の conv + h + 合成) → [gate] → gemm (router、上位 8)
  → MoE。
差し込み口: Trunk.attn(t, c) と Trunk.moe(t, c)。c は Pass。既定は出荷の関数。
最後のパス (p = 23) は、KV (k, v) だけを全行計算し、残りは最後の n 行だけにする (Trunk.tail)。ブロックの後に要るのは最後の行と conv の状態だけなので。
"""
from __future__ import annotations
import ctypes as C, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for q in (str(HERE.parent),):
    if q not in sys.path: sys.path.insert(0, q)
from .tk import Cu, compile_file, bf16, unbf  # noqa: E402
from . import hw  # noqa: E402

U, F, I = C.c_uint64, C.c_float, C.c_int
D, EPS, CLIP, ISQ = 1 / 2304, 1e-6, 22.627416997969522, 128 ** -.5
# (状態の番号, 層, 周)。状態の番号は実行順ではない: 層 0-23 の 1 周目が 0-23、6-17 の 2 周目が 24-35、3 周目が 36-47
PASSES = [(l, l, 0) for l in range(6)] + [(l + (0, 18, 30)[i], l, i) for i in range(3) for l in range(6, 18)] + [(l, l, 0) for l in range(18, 24)]
PLAIN, CLIPQ, REL, ROUTER = range(4)


class MixA(C.Structure):
    _fields_ = [(n, U) for n in ("prev", "upd", "cw", "st", "st_out", "hout")] + [("bs", U * 4), ("q", U), ("nw", U * 3), ("xb", U * 3),
                ("xq", U * 3), ("xs", U * 3), ("ms", U * 2), ("mq", U), ("coef", U), ("S", I)]
class GateA(C.Structure):
    _fields_ = [("x", U * 3), ("ms", U * 2), ("coef", U), ("w1", U * 3), ("w2", U * 3), ("w3", U * 3), ("nw", U * 3), ("xq", U * 3),
                ("xs", U * 3), ("xb", U * 3), ("S", I), ("J", I), ("ncf", I)]
class Seg(C.Structure):
    _fields_ = [(n, U) for n in ("x", "xs", "w", "ws", "out", "sc", "ls")] + [("clip", F), ("K", I), ("N", I), ("ldo", I), ("op", I)]
class GemmA(C.Structure): _fields_ = [("s", Seg * 8), ("nseg", I), ("S", I), ("MC", I)]
class KvA(C.Structure):
    _fields_ = [("x", U * 2), ("w", U * 2), ("wp", U * 2), ("st", U * 2), ("st_out", U * 2), ("out", U * 2), ("hs", C.c_longlong), ("S", I), ("ldx", I), ("ldwp", I)]


# 作業領域の割り当て: 名前 -> 1 トークンあたりの (先頭, 大きさ)。寿命が重ならないものは同じ場所を使う
PLAN = dict(xq=(0, 6912), xb=(6912, 13824), kraw=(6912, 2048), vraw=(8960, 2048), q=(11008, 6144), gate=(17152, 6144), rs=(23296, 1536),
            sink=(24832, 48), kwp=(24880, 64), vwp=(24944, 64), k=(0, 2048), v=(2048, 2048), attn=(4096, 6144), gated=(11008, 3072),
            oout=(0, 4608), mlpx=(4608, 4608), mlpn=(9216, 4608), mlpq=(13824, 2304),
            moe=(25008, 4608), xs=(29616, 216), gs=(29832, 96), coef=(29928, 48), idx=(29976, 64), w=(30040, 32), ls=(30072, 4))
PER_TOK = 30080           # + h の 6 面 x 4,608
H_N = 6


class Pass:
    """1 パスぶんの番地と番号。attn / moe の差し込み口に渡す。"""
    __slots__ = ("p", "li", "it", "L", "S", "pos0", "state", "r0", "n")      # r0, n: 計算する問い合わせの範囲 (短縮した最後のパスだけ 0, S 以外)


class Trunk:
    def __init__(self, engine, max_S=1024):
        import n2int8
        from fermion._neutrino2._gpu import _cuda_rt as crt
        self.e, self.r, self.crt = engine, engine.prefill, crt
        self.lib, self.w, self.tab = self.r.lib, engine.weights, n2int8.STATE.get("table", {})      # INT8 の写し。4 ビットの射影 (p4) では使わない
        self.cu, self.fns, self.bufs = Cu(self.lib), {}, []
        self.gpu = hw.gpu(); self.nsm = self.gpu.sm     # SM の数。起動の格子はこれの倍数にする
        self.max_S, self.base = 0, 0
        self.gemm_f = self.fn("gemm.cu", "gemm"); self.gate_f = self.fn("gate.cu", "gate"); self.ogq_f = self.fn("ogq.cu", "ogq")
        self.kv_f = [self.fn("kv.cu", "kv", (f"DYN={i}",)) for i in (0, 1)]
        self._small(); self.alt = self.conv_set()
        self.p4 = None                                 # w4pf.P4 を入れると射影を 4 / 5 ビットの重みで計算する
        self.attn, self.moe, self.probe = shipped_attn, shipped_moe, None
        self.shp = {}                                  # 出荷の注意と MoE のための追加の作業領域
        if max_S: self.reserve(max_S)

    # ---- 準備
    def fn(self, file, name, defs=()):
        k = (file, name, defs)
        if k not in self.fns: self.fns[k] = self.cu.fn(self.cu.module(compile_file(file, defs)), name)
        return self.fns[k]

    def alloc(self, n):
        b = self.crt.CudaBuffer(self.lib, int(n)); self.bufs.append(b); return b.ptr

    def reserve(self, S):
        if S <= self.max_S: return
        if self.max_S: self.lib.n2rt_sync(); self.arena.free()
        S = (S + 63) // 64 * 64
        self.arena = self.crt.CudaBuffer(self.lib, S * (PER_TOK + H_N * 4608) + 4608)
        self.max_S, self.base = S, self.arena.ptr
        if getattr(self, "p4", None): self.p4.c.clear()

    def at(self, n):
        o, b = PLAN[n]; return self.base + o * self.max_S

    def h(self, i): return self.base + (PER_TOK + i * 4608) * self.max_S

    def _small(self):
        """BF16 / f32 のままの小さい射影 (sink、k_wp / v_wp、router) も 128 列ごとの INT8 にする。"""
        lib, self.sm = self.lib, {}
        blob, at = [], 0
        for li, L in enumerate(self.w.layers):
            for k, n, f32 in (("sink_w", 24, 0), ("router_w", 128, 1), ("k_wp", 32, 0), ("v_wp", 32, 0)):
                if not L[k]: continue
                a = np.empty((n, 2304), np.float32 if f32 else np.uint16); assert lib.n2rt_memcpy_d2h(a.ctypes.data, L[k], a.nbytes) == 0
                a = a if f32 else unbf(a)
                g = a.reshape(n, 18, 128); s = (np.abs(g).max(2) / 127).astype(np.float16); s[s == 0] = 1
                q = np.clip(np.rint(g / s[..., None].astype(np.float32)), -127, 127).astype(np.int8).tobytes(); st = s.tobytes()
                for b, kk in ((q, 0), (st, 1)):
                    self.sm[li, k, kk] = at; b += bytes(-len(b) % 64); blob.append(b); at += len(b)
        blob = b"".join(blob); p = self.alloc(len(blob)); buf = (C.c_char * len(blob)).from_buffer_copy(blob)
        assert lib.n2rt_memcpy_h2d(p, C.addressof(buf), len(blob)) == 0
        self.sm = {k: p + v for k, v in self.sm.items()}; lib.n2rt_sync()

    def seg(self, x, xs, w, out, N, op=PLAIN, ldo=0, sc=0, ls=0, clip=0., K=2304):
        """w: INT8 の表にある偽の番地か、(層, 名前)。"""
        if isinstance(w, tuple): q, s = self.sm[w[0], w[1], 0], self.sm[w[0], w[1], 1]
        else: _, q, s, rows, cols = self.tab[w]; q, s = getattr(q, "ptr", q), getattr(s, "ptr", s); assert (rows, cols) == (N, K)
        return Seg(x=x, xs=xs, w=q, ws=s, out=out, sc=sc, ls=ls, clip=clip, K=K, N=N, ldo=ldo or N, op=op)

    def gemm(self, S, *segs):
        a = GemmA(nseg=len(segs), S=S, MC=16)
        for i, s in enumerate(segs): a.s[i] = s
        nt = (S + 127) // 128 * sum((s.N + 127) // 128 for s in segs)
        self.gemm_f(min(self.nsm, nt), 256, [a], 100416)

    def mix(self, S, a, nb, nq=1, nm=0):
        a.S = S; self.fn("mix.cu", "mix", (f"NB={nb}", f"NQ={nq}", f"NM={nm}"))((S + 7) // 8, 288, [a])

    def conv_set(self):
        """conv の状態の 1 面: [パス][k, v, 注意後, MLP 後]。"""
        return [[self.crt.CudaBuffer(self.lib, 12288 if i < 2 else 27648) for i in range(4)] for _ in range(48)]

    def conv(self, state, p, i, out):
        """読む面は state.conv、書く面は self.alt。ブロックの終わりに入れ替える (読みながら同じ所へ書かないため)。"""
        return self.alt[p][i].ptr if out else 0 if self.first else state.conv[p][i].ptr

    # ---- 最後のパスの短縮
    short = True                                       # False = 最後のパスも全行を計算する (試験用)
    NEED = 7                                           # 最後の行 ← MoE の 4 行 ← 注意の 7 行 (長さ 4 の conv が 2 回)

    def tail(self, pos0, S):
        """最後のパスで計算し始める行。注意が問い合わせを rows 個ずつまとめる境目に合わせるので、全行を計算したときとビットまで同じになる。"""
        g = getattr(self.attn, "rows", 0)
        if not g or not self.short or self.probe: return 0
        a = pos0 % 64; return max(0, (a + S - self.NEED) // g * g - a)

    # ---- 1 ブロック
    def block(self, ids, state):
        """ids を state の続きとして処理し、最後のトークンの正規化済みの h (BF16 [2304]) の番地を返す。"""
        S, lib, w, at, pos0 = len(ids), self.lib, self.w, self.at, state.seq_len
        self.cu.d.cuCtxSetCurrent(self.cu.ctx)       # サーバーは別のスレッドから呼ぶことがある
        self.reserve(S); self.first = state.conv[0][0] is None; self.t0 = time.perf_counter()
        assert self.first == (pos0 == 0)
        if self.first: state.conv = self.conv_set()
        t = np.asarray(ids, np.int32); tok = at("idx")
        assert lib.n2rt_memcpy_h2d(tok, t.ctypes.data, t.nbytes) == 0
        free = [self.h(i) for i in range(H_N)]
        take = free.pop
        cur = take(); lib.n2rt_pf_embed_rms(tok, w.embed_ptr, w.embed_norm_w, S, D, EPS, cur, None)
        self.mark("embed")
        bs, prev, upd, pw = [], cur, 0, None        # bs = 残差ソース、prev / upd = まだ足していない更新
        saved, msg = None, None
        xq, xs = [at("xq") + j * 2304 * S for j in range(3)], [at("xs") + j * 72 * S for j in range(3)]
        xb = [at("xb") + j * 4608 * S for j in range(3)]
        c = Pass(); c.S, c.pos0, c.state, c.r0, c.n = S, pos0, state, 0, S; self.now = c
        self.has_ls = False

        def upd_args(a, hout):                       # 直前の副層の更新を h に足す分
            a.prev, a.upd, a.hout = prev, upd, hout if upd else 0
            if upd: a.cw, a.st, a.st_out = pw
        for p, li, it in PASSES:
            L = w.layers[li]; c.p, c.li, c.it, c.L = p, li, it, L; r0, n = 0, S
            if p == PASSES[-1][0]: r0 = c.r0 = self.tail(pos0, S); n = c.n = S - r0
            glob, bound = not L["is_sliding"], bool(L["is_boundary"])
            if li == 6:
                if it:                               # 前の周の結果を確定してメッセージの元にし、周の初めの状態へ戻す
                    a = MixA(); upd_args(a, prev); self.mix(S, a, 0)
                    if msg: free.append(msg[0]); free.append(msg[1])
                    msg = (bs[2], prev); bs = saved[1][:]; prev, upd = saved[0], 0
            # 注意の入力
            a = MixA(); nb = len(bs); hnew = prev; upd_args(a, hnew)
            if li == 6 and it == 0: saved = (hnew, bs[:])
            for i, b in enumerate(bs): a.bs[i] = b
            nq = 3 if glob else 1; nm = 3 if msg and L["is_loop"] else 0
            a.q = L["attn_res_q"]
            nws = [L["q_norm"], L["k_norm"], L["v_norm"]] if glob else [L["in_norm"]] * 3
            for j in range(nq):
                if nm: a.xb[j] = xb[j]
                else: a.nw[j], a.xq[j], a.xs[j] = nws[j], xq[j], xs[j]
            if nm: a.ms[0], a.ms[1] = msg; a.mq = w.message_input_q + (li - 6) * 36864; a.coef = at("coef")
            if self.p4:
                a.xq, a.xs = (U * 3)(), (U * 3)(); self.p4.side_in(S, a, nb, nq, nm, li, nws)
            else: self.mix(S, a, nb, nq, nm); self.mark("mix")
            if nm and not self.p4:
                g = GateA(coef=at("coef"), S=S, J=3, ncf=3); g.ms[0], g.ms[1] = msg
                for j in range(3):
                    g.x[j] = xb[j] if glob else xb[0]; g.w1[j], g.w2[j], g.w3[j] = L["mg"][j]; g.nw[j] = nws[j]; g.xq[j], g.xs[j] = xq[j], xs[j]
                self.gate_f((S + 63) // 64 * 3, 256, [g], 96000); self.mark("gate")
            ik, iv = (1, 2) if glob or nm else (0, 0)
            ls = 0
            if glob:
                ls = at("ls")
                if not self.has_ls: lib.n2rt_pf_log_scale(pos0, S, 0.1, 8192.0, ls, None); self.has_ls = True
            q0 = r0 if pos0 else 0                       # 先頭のブロックでは、fkv5 の最初の書き込みに q を全行渡す
            if self.p4:
                nx = 3 if glob or nm else 1
                if q0: self.p4.run_in(li, S, nx, ls, "kv"); self.p4.run_in(li, S, nx, ls, "q", q0, S - q0)
                else: self.p4.run_in(li, S, nx, ls)
                self.mark("gemm_in")
            else:
                o = lambda x, b: x and x + q0 * b        # q0 行目の番地
                qs = [self.seg(o(xq[0], 2304), o(xs[0], 72), L["q_proj"], o(at("q"), 6144), 3072, CLIPQ, sc=L["q_scale"], ls=o(ls, 4), clip=CLIP),
                      self.seg(o(xq[0], 2304), o(xs[0], 72), L["o_gate"], o(at("gate"), 6144), 3072)]
                kv = [self.seg(xq[ik], xs[ik], L["k_proj"], at("kraw"), 1024), self.seg(xq[iv], xs[iv], L["v_proj"], at("vraw"), 1024)]
                rs = [self.seg(o(xq[0], 2304), o(xs[0], 72), L["rpb_proj"], o(at("rs"), 1536), 384, REL, sc=L["rel_scale"], ls=o(ls, 4), clip=8.),
                      self.seg(o(xq[0], 2304), o(xs[0], 72), (li, "sink_w"), o(at("sink"), 48), 24)]
                wp = [self.seg(xq[1], xs[1], (li, "k_wp"), at("kwp"), 32), self.seg(xq[2], xs[2], (li, "v_wp"), at("vwp"), 32)] if glob else []
                if q0: self.gemm(S, *kv, *wp); self.gemm(S - q0, *qs, *rs)
                else: self.gemm(S, *qs, *kv, *rs, *wp)
                self.mark("gemm_in")
            k = KvA(hs=S * 128, S=S, ldx=1024, ldwp=32)
            for i, y in enumerate("kv"):
                k.x[i], k.w[i], k.out[i] = at(y + "raw"), L[y + "_sw"] if glob else L[y + "_sconv_w"], at(y)
                k.st[i], k.st_out[i] = self.conv(state, p, i, 0), self.conv(state, p, i, 1)
                if glob: k.wp[i] = at(y + "wp")
            self.kv_f[glob]((S + 7) // 8, 256, [k]); self.mark("kv")
            self.attn(self, c); self.mark("attn")
            if self.p4: self.p4.run_o(li, S, r0, n) if r0 else self.p4.run_o(li, S); self.mark("gemm_o")
            else:
                self.ogq_f(min(8 * self.nsm, (n * 24 + 15) // 16), 256, [at("attn") + r0 * 6144, at("gate") + r0 * 6144, at("gated") + r0 * 3072, at("gs") + r0 * 96, C.c_int(n)]); self.mark("ogq")
                self.gemm(n, self.seg(at("gated") + r0 * 3072, at("gs") + r0 * 96, L["o_proj"], at("oout") + r0 * 4608, 2304, K=3072)); self.mark("gemm_o")
            # MLP の入力
            if bound: bs.append(hnew); prev = 0; hmid = take()
            elif saved and hnew == saved[0]: prev = hnew; hmid = take()
            else: prev = hnew; hmid = hnew
            upd = at("oout"); pw = (L["post_attn_conv_w"], self.conv(state, p, 2, 0), self.conv(state, p, 2, 1))
            if r0:                                       # ここから先は n 行のブロックとして 0 行目から詰めて計算する。最初の 6 行は正しくないが、使うのは最後の行だけ
                d = r0 * 4608; prev, hmid, upd, bs = prev + d, hmid + d, upd + d, [b + d for b in bs]; S = c.S = n
            a = MixA(); upd_args(a, hmid); nm = 1 if msg and L["is_loop"] else 0
            for i, b in enumerate(bs): a.bs[i] = b
            a.q = L["mlp_res_q"]
            if nm:
                a.xb[0] = at("mlpn"); a.ms[0], a.ms[1] = msg; a.mq = w.message_input_q + (li - 6) * 36864 + 3 * 9216; a.coef = at("coef")
            else: a.nw[0], a.xb[0], a.xq[0], a.xs[0] = L["post_attn_norm"], at("mlpx"), at("mlpq"), xs[0]
            if self.p4: self.p4.side_mlp(S, a, len(bs), nm, li, L["post_attn_norm"], xs[0])
            else: self.mix(S, a, len(bs), 1, nm); self.mark("mix")
            if nm and not self.p4:
                g = GateA(coef=at("coef"), S=S, J=1, ncf=1); g.ms[0], g.ms[1] = msg
                g.x[0] = at("mlpn"); g.w1[0], g.w2[0], g.w3[0] = L["mg"][3]; g.nw[0], g.xq[0], g.xs[0], g.xb[0] = L["post_attn_norm"], at("mlpq"), xs[0], at("mlpx")
                self.gate_f((S + 63) // 64, 256, [g], 96000); self.mark("gate")
            self.gemm(S, self.seg(at("mlpq"), xs[0], (li, "router_w"), at("idx"), 128, ROUTER, sc=L["router_b"], ls=at("w"))); self.mark("router")
            self.moe(self, c); self.mark("moe")
            prev, upd = hmid, at("moe"); pw = (L["post_mlp_conv_w"], self.conv(state, p, 3, 0), self.conv(state, p, 3, 1))
            if self.probe: self.probe(self, c, prev, upd, pw, bs)
            if li == 17 and it == 2 and msg: free += [msg[0], msg[1]]; msg = None
        a = MixA(); upd_args(a, prev)
        for i, b in enumerate(bs): a.bs[i] = b
        a.q, a.nw[0], a.xb[0] = w.final_input_q, w.final_norm_w, at("mlpx")
        self.mix(S, a, len(bs)); self.mark("mix")
        state.conv, self.alt = self.alt, state.conv; state.seq_len = pos0 + len(ids)
        return at("mlpx") + (S - 1) * 4608

    def free(self):
        """確保した VRAM をすべて返す (差し替えをやめるとき)。"""
        self.lib.n2rt_sync(); self.keep = None
        for n in ("buf", "sums"):                    # attn の作業領域
            b = getattr(self.attn, n, None)
            if b: b.free(); setattr(self.attn, n, None)
        for b in self.bufs + [b for c in self.alt for b in c] + ([self.arena] if self.max_S else []): b.free()
        self.bufs, self.alt, self.max_S, self.shp = [], [], 0, {}

    # ---- 計時 (prof = {} のとき部分ごとに同期して足す)
    prof = None
    def mark(self, n):
        if self.prof is None: return
        self.lib.n2rt_sync(); t = time.perf_counter(); self.prof[n] = self.prof.get(n, 0) + t - self.t0; self.t0 = t


def query_rows(A, rows=128):
    """attn の注意に、問い合わせの範囲 (c.r0 から c.n 行) を付ける。カーネルは元から、問い合わせの数と先頭を、キーの範囲とは別に受け取る。
    rows = 1 つの CTA がまとめる問い合わせの数。範囲をこの境目から始めれば、近いタイルと遠いタイルの式の分かれ目も全行のときと同じになる。"""
    f = A.k.attn
    def attn(**w):
        c = A.t.now
        if c.r0:
            for k, b in (("q", 6144), ("rs", 1536), ("sink", 48), ("out", 6144)): w[k] += c.r0 * b
            w["S"], w["q0"] = c.n, w["q0"] + c.r0
        return f(**w)
    A.k.attn, A.rows = attn, rows


def shipped_moe(t, c, ws=0):
    """ws を渡すと、そこを作業領域に使う (n2pf_moe_ws_bytes(S) バイト)。"""
    lib = t.lib
    if ws:
        rc = lib.n2pf_moe(t.r.handle, c.li, t.at("mlpx"), c.S, t.at("idx"), t.at("w"), t.at("moe"), ws, int(lib.n2pf_moe_ws_bytes(c.S)), None); assert rc == 0, rc
        return
    if "moe" not in t.shp or t.shp["moe"][2] < c.S:
        n = max(int(lib.n2pf_moe_ws_bytes(c.S)), 1 << 20); t.shp["moe"] = (t.alloc(n), n, c.S)
    ws, n, _ = t.shp["moe"]
    rc = lib.n2pf_moe(t.r.handle, c.li, t.at("mlpx"), c.S, t.at("idx"), t.at("w"), t.at("moe"), ws, n, None); assert rc == 0, rc


def shipped_attn(t, c):
    """出荷の注意。1 回に 1,024 トークンまでなので、長いブロックは切り分けて呼ぶ。K/V の用意 (リングと全域の読み出し) はブロックで 1 回だけ。"""
    lib, S, L, m0 = t.lib, c.S, c.L, c.pos0; k, v = t.at("k"), t.at("v"); hs = S * 128
    v_ = t.e._slot0_views
    if "kv" not in t.shp or t.shp["kv"][1] < S:
        t.shp["kv"] = ([t.alloc(4 << 20) for _ in range(2)] + [t.alloc((1024 + max(S, t.max_S)) * 2048) for _ in range(2)], max(S, t.max_S))
    pk, pv, ck, cv = t.shp["kv"][0]
    if L["is_sliding"]:
        rk, rv, n = v_.slide[c.p]; m = min(m0, 1024); win = 1024; kk, vv = k, v
        if m:
            lib.n2rt_pf_ring_read(rk, rv, pk, pv, m0 - m, m, n, None)
            hs = (m + S) * 128; lib.n2g_cat2(pk, pv, m * 128, 128, 1, m, k, v, S * 128, 128, 1, S, ck, cv, None); kk, vv = ck, cv
        w = min(S, n)                              # リングより長いブロックは最後の n 個だけ書く
        if w == S: lib.n2rt_pf_ring_write(k, v, rk, rv, m0, S, n, None)
        else:      # 関数は頭の間隔を S x 128 と見なすので、最後の w 個を詰めてから渡す
            for a, b in ((k, pk), (v, pv)): lib.n2rt_copy_kv_slice(a, S, S - w, b, w, 0, w, 8, 256, None)
            lib.n2rt_pf_ring_write(pk, pv, rk, rv, m0 + S - w, w, n, None)
    else:
        m, win, f, kk, vv = m0, 0, v_.full[c.p], k, v
        if m:
            t.keep = None                            # 前の層の分 (130K で 512 MiB) を返してから次を読む
            bk, bv = f.read_into(m, S); t.keep = (bk, bv); kk, vv, hs = bk.ptr, bv.ptr, (m + S) * 128
            for s, d in ((k, kk), (v, vv)): lib.n2rt_copy_kv_slice(s, S, 0, d, m + S, m, S, 8, 256, None)
        # 最初の書き込みだけ q も渡す (出荷と同じ)。lib を直接呼ぶと f._cur_len が更新されないので write を通す
        # q を取るのは fkv5 だけ (4bit の QuantKVRT には無い)
        f.write(m, k, v, S, **({} if m or not hasattr(f, "kv_quant") else dict(q_ptr=t.at("q"), q_sh=128, q_ss=3072)))
    for j in range(0, S, 1024):
        n1 = min(1024, S - j); lo = max(0, m + j - 1024) if win else 0; at = lambda x: t.at(x) + j * PLAN[x][1]
        rc = t.r.attn_fn(at("q"), 3072, 128, kk + lo * 256, vv + lo * 256, hs, 128, at("rs"), L["relT"], at("sink"), 24, at("attn"), n1, m + j + n1 - lo, m + j - lo, 0, win, ISQ, None)
        assert rc == 0, rc


class BlockError(RuntimeError):
    """ブロックの途中で失敗した (幹は取り外し済み)。呼び出し側が最初から読み直す。"""


def engine_of(runtime):
    e = runtime
    while not hasattr(e, "prefill"): e = getattr(e, "engine", None) or e._eng
    return e


def install(runtime, max_S=0):
    """ColliderRuntime (またはエンジン) のプリフィルを幹の経路に差し替える。戻り値の Trunk の attn / moe を替えると部品を交換できる。
    want_taps (ドラフト用の中間値) が要る呼び出しは出荷の経路に戻す。ただしヘッドなしのコピー下書き (n2copy) は中間値を使わないので幹で処理する。
    uninstall(t) で元に戻る。"""
    e = engine_of(runtime); r = e.prefill; crt = __import__("fermion._neutrino2._gpu._cuda_rt", fromlist=["x"]); lib = r.lib
    r.release_scratch()
    t = Trunk(e, max_S); old = r.forward_block; own = "forward_block" in r.__dict__
    stub = bool(getattr(getattr(e, "_draft", None), "is_copy_stub", False))
    small = lambda: setattr(r, "_sc", crt._PrefillScratch(lib, 1, r.wt_f16, r.attn_fused))   # lm_logits だけが使う
    small()

    def forward_block(ids, state, *, want_taps=False):
        if want_taps and not stub:
            r.release_scratch(); return old(ids, state, want_taps=True)
        pos0 = state.seq_len
        try:
            p = t.block(ids, state); h = crt.CudaBuffer(lib, 4608); lib.n2rt_memcpy_d2d_async(h.ptr, p, 4608, None); t.keep = None
        except Exception as x:
            # 番地エラーなどのあとは、CUDA の何を呼んでも同じエラーになる。全部の要求がエラーになるサーバーを残さず、はっきり止める
            t.cu.d.cuCtxSetCurrent(t.cu.ctx); rc = t.cu.d.cuCtxSynchronize()
            if rc: print(f"[fastpf] GPU の状態が壊れたため (CUDA {rc}、位置 {pos0})、プロセスを終えます。起動し直してください: {x!r}", file=sys.stderr, flush=True); os._exit(70)
            # 幹を外す。途中のブロックは KV が半端なので BlockError を投げる。先頭のブロックも、読み直す人 (guarded) がいれば任せる
            print(f"[fastpf] 失敗したので外します (位置 {pos0}): {x!r}", file=sys.stderr, flush=True)
            uninstall(t)
            if pos0 or t.guarded: raise BlockError(repr(x)) from x
            if state.conv[0][0] is not None:
                for c in state.conv:
                    for b in c: b.free()
                state.conv = [[None] * 4 for _ in range(48)]
            return old(ids, state, want_taps=want_taps)
        if t.idle: t.idle()                          # GPU が計算している間に、CPU だけの仕事を済ませる (host.py)
        return h, crt.CudaBuffer(lib, 64) if want_taps else None

    def undo():
        if own: r.forward_block = old
        else: r.__dict__.pop("forward_block", None)
        r.release_scratch(); e.__dict__.pop("_trunk", None); t.free()
    r.forward_block = forward_block; e._trunk = t; t.undo = undo; t.guarded = False; t.idle = None
    return t


def uninstall(t):
    u, t.undo = getattr(t, "undo", None), None
    if u: u()
