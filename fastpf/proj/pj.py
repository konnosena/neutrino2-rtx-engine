"""射影の行列積の速い版 (入力側と o_proj)。w4pf.P4 の run_in / run_o と入れ替える。入出力の番地と形は同じ。

  attach(p4)   p4 = w4pf.P4。戻すときは detach(p4)。mixgate の attach とは別の関数を替えるので、順番は問わない。
  p4.run_in(li, S, nx, ls)                          今までと同じ
  p4.run_in(li, S, nx, ls, what, r0, n)             一部だけ。what = "q" (q / o_gate / rpb / sink)、"kv" (k / v と、全域層の k_wp / v_wp)、"all"
  p4.run_o(li, S, r0, n)                            o_proj の一部だけ
      r0, n: 行 r0 から n 行だけ計算する (n = 0 は最後の行まで)。入力も出力も、途中の値も、S 行を計算するときと同じ番地の r0 行目から。
      結果は、全行を計算したときの同じ行と全ビット同じ
カーネル:
  exp6.cu   exp5.cu と同じ展開。書く並びが [128 行の組][k 64 列の段][128 行、perm の順][64]
  pj.cu     行列積と出力。行の倍率 sw には、q と rpb の後段の倍率 sc を先に掛けておく (_sw)
小さい射影 (sink / k_wp / v_wp) の重みは、付けるときに同じ番地のまま並べ替え、外すときに戻す。増える VRAM は _sw の 332 KB だけ。
"""
from __future__ import annotations
import ctypes as C
from importlib import import_module
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
I = np.arange(128); I = (I & 0x61) | ((I >> 2) & 6) | ((I & 6) << 2)              # pj.cu の perm。2 回かけると元に戻る
KEYS = [("exp6.cu", ("LR=0",)), ("exp6.cu", ("LR=1",)), ("pj.cu", ("KK=2304",)), ("pj.cu", ("KK=3072",))]


def pack(w): return np.ascontiguousarray(w.reshape(128, -1, 64)[I].transpose(1, 0, 2))
def unpack(w): return np.ascontiguousarray(w.reshape(-1, 128, 64).transpose(1, 0, 2)[I]).reshape(128, -1)


def cubin(fn, defs):
    from ..image import load
    return load("proj", fn, defs)


class Proj:
    def __init__(self, p4):
        self.p, t = p4, p4.t; self.t, lib, cu = t, t.lib, t.cu; self.m = import_module(type(p4).side_in.__module__)
        f = lambda k, n: cu.fn(cu.module(cubin(*KEYS[k])), n); o = t.alloc(16)
        def smem(k): f(k, "smem_size")(1, 1, [o]); lib.n2rt_sync(); z = C.c_int(); assert lib.n2rt_memcpy_d2h(C.addressof(z), o, 4) == 0; return z.value
        self.ex = [(f(0, "exp6"), 0), (f(1, "exp6"), smem(1))]; self.mm = {2304: (f(2, "pj"), smem(2)), 3072: (f(3, "pj"), smem(3))}
        self.off, row = {}, 0
        for k, n in self.m.KIN: self.off[k] = row; row += n
        # 行の倍率 x 後段の倍率 (q 3,072 行 + rpb 384 行、層ごと)
        a = np.empty((len(t.w.layers), 3456), np.float32)
        for li, L in enumerate(t.w.layers):
            a[li, :3072] = self.down(p4.swp(li, self.off["q_proj"]), 3072) * self.down(L["q_scale"], 3072); a[li, 3072:] = self.down(p4.swp(li, self.off["rpb_proj"]), 384) * self.down(L["rel_scale"], 384)
        self._sw = t.alloc(a.nbytes); self.up(self._sw, a); self.small(pack)

    def down(self, p, n, dt=np.float32): a = np.empty(n, dt); assert self.t.lib.n2rt_memcpy_d2h(a.ctypes.data, p, a.nbytes) == 0; return a
    def up(self, p, a): a = np.ascontiguousarray(a); assert self.t.lib.n2rt_memcpy_h2d(p, a.ctypes.data, a.nbytes) == 0; self.t.lib.n2rt_sync()

    def small(self, f):
        """小さい射影の重みを、その場で並べ替える (pack) か、戻す (unpack)。"""
        self.t.lib.n2rt_sync()
        for li in range(len(self.t.w.layers)): p = self.p.at["w", li]; self.up(p, f(self.down(p, 128 * 2304, np.int8)))

    def expand(self, ex):
        for lr, gr, a in ex: self.ex[lr][0](gr, 256, [a], self.ex[lr][1])
        self.t.mark("exp")

    def mul(self, g): f, sm = self.mm[g.K]; f(min(self.t.nsm, (g.S + 127) // 128 * g.nt), 256, [g], sm)

    def run_in(self, li, S, nx, ls, what="all", r0=0, n=0):
        """nx = 1: q / k / v の入力が同じ。3: 別々 (全域層と、周回の 2 周目以降)。"""
        p, t, m = self.p, self.t, self.m; n = n or S - r0; key = ("pj", li, S, nx, bool(ls), what, r0, n)
        if key not in p.c:
            assert 0 <= r0 and r0 + n <= S and what in ("all", "q", "kv"); at, off, L, U = t.at, self.off, t.w.layers[li], m.Unit
            xq, xs = [at("xq") + (j * S + r0) * 2304 for j in range(3)], [at("xs") + (j * S + r0) * 4 for j in range(3)]; N = dict(m.KIN); lp = ls and ls + r0 * 4
            sm = lambda j, **o: (xq[j], xs[j], p.at["w", li], p.at["sw", li], U(op=m.SMALL, **{k: at(a) + r0 * b for k, (a, b) in o.items()}))
            def u(k, j, op, out, ld, el=2, sw=0, **o):
                sw = sw or p.swp(li, off[k]); return [(xq[j], xs[j], p.w + (off[k] + c) * 2304, sw + c * 4, U(op=op, out=at(out) + (r0 * ld + c) * el, ldo=ld, **o)) for c in range(0, N[k], 128)]
            glob = not L["is_sliding"]; k_, v_ = (1, 2) if nx == 3 else (0, 0); w = self._sw + li * 3456 * 4; z, ks = [], []
            if what != "kv":
                z += u("q_proj", 0, m.CLIPQ, "q", 3072, sw=w, ls=lp, clip=22.627416997969522) + u("o_gate", 0, m.PLAIN, "gate", 3072) + u("rpb_proj", 0, m.REL, "rs", 384, 4, sw=w + 3072 * 4, ls=lp, clip=8.) + [sm(0, out=("sink", 48))]
                ks += ["q_proj", "o_gate", "rpb_proj"]
            if what != "q":
                z += u("k_proj", k_, m.PLAIN, "kraw", 1024) + ([sm(1, out2=("kwp", 64))] if glob else []) + u("v_proj", v_, m.PLAIN, "vraw", 1024) + ([sm(2, out3=("vwp", 64))] if glob else [])
                ks += ["k_proj", "v_proj"]
            p.c[key] = list(p.expand([p.eseg(li, k, off[k]) for k in ks])), p.tiles(n, 2304, z)
        ex, g = p.c[key]; self.expand(ex); self.mul(g)

    def run_o(self, li, S, r0=0, n=0):
        """o_proj: 入力は attn x sigmoid(gate)、出力 oout。回転までは今までと同じ。"""
        p, t, m = self.p, self.t, self.m; n = n or S - r0; key = ("pj", li, S, r0, n)
        if key not in p.c:
            assert 0 <= r0 and r0 + n <= S; x, g, q, qs, o = (t.at(k) + r0 * b for k, b in (("attn", 6144), ("gate", 6144), ("gated", 3072), ("gs", 4), ("oout", 4608)))
            r = m.R3Args(n=1, S=n, sg=p.P.rot[(li, "o_in")][0], M=p.Q[li, 12]); r.s[0] = m.R3Seg(x=x, g=g, q=q, qs=qs)
            p.c[key] = r, list(p.expand([p.eseg(li, "o_proj", m.NIN)])), p.tiles(n, 3072, [(q, qs, p.w + c * 3072, p.swp(li, m.NIN + c), m.Unit(op=m.PLAIN, out=o + c * 2, ldo=2304)) for c in range(0, 2304, 128)])
        r, ex, g = p.c[key]; p.rot(12, r); t.mark("ogq")
        if p.err is not None: p.measure("o", li, r.s[0], n, Q=p.P.rot[(li, "o_in")], g=r.s[0].g)
        self.expand(ex); self.mul(g)


def attach(p4):
    if "proj" in p4.__dict__: return p4.proj       # 2 回付けると小さい射影を 2 回並べ替えてしまう
    s = Proj(p4); p4.run_in, p4.run_o, p4.proj = s.run_in, s.run_o, s; return s


def detach(p4): p4.proj.small(unpack); [p4.__dict__.pop(k, None) for k in ("run_in", "run_o", "proj")]
