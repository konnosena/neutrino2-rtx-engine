"""注意と MoE の入力 (残差の合成・ゲート・回転) の速い版。w4pf.P4 の side_in / side_mlp と入れ替える。入出力の番地と形は同じ。

  attach(p4)   p4 = w4pf.P4。side_in と side_mlp を差し替える。戻すときは detach(p4)。
カーネル:
  mix3.cu   mix2.cu と同じ式。和の取り方を短くし、レジスターを減らした。
            ROT=1 は合成の中で回転と INT8 化まで行う (ゲートのないパスの注意の入力)。
            xm[] を渡すと、混ぜたメッセージ m^ = a s0 + b s1 も BF16 で書く。
  gate4.cu  g = W1 [x^ ; m^]、y = rms_x x^ (1 - tanh W2 g) + rms_m m^ tanh W3 g。m^ を読んで同じ場所へ y を書く。
ゲートのあるパスの回転は rot3.cu (p4.rot) を呼ぶ。
"""
from __future__ import annotations
import ctypes as C, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
U, I = C.c_uint64, C.c_int


class MixA(C.Structure):
    """mix3.cu の引数。S の手前までは trunk.MixA と同じ並び。"""
    _fields_ = [(n, U) for n in ("prev", "upd", "cw", "st", "st_out", "hout")] + [("bs", U * 4), ("q", U), ("nw", U * 3), ("xb", U * 3), ("xq", U * 3), ("xs", U * 3), ("ms", U * 2), ("mq", U), ("coef", U),
                ("S", I), ("T0", I), ("E", I), ("rs", U), ("rM", U), ("rq", U * 3), ("rqs", U * 3), ("xm", U * 3)]
class GateA(C.Structure): _fields_ = [("x", U * 3), ("m", U * 3), ("coef", U), ("w1", U * 3), ("w2", U * 3), ("w3", U * 3), ("y", U * 3), ("S", I), ("J", I), ("ncf", I)]


MIXF = "mix3.cu"
TK = 8                                             # mix の 1 CTA が続けて処理するトークン数
KEYS = [(0, 1, 0, 0), (0, 1, 0, 1), *[(b, 1, 0, r) for b in range(1, 5) for r in (0, 1)], *[(b, 3, 0, 1) for b in range(1, 5)], (2, 1, 1, 0), (3, 1, 1, 0), *[(b, n, 3, 0) for b in (1, 2, 3) for n in (1, 3)]]     # 使う (NB, NQ, NM, ROT)
mix_defs = lambda nb, nq, nm, rot: (f"NB={nb}", f"NQ={nq}", f"NM={nm}", f"ROT={rot}", f"TK={TK}")
gate_defs = lambda m: (f"MT={m}", "NT=2")
mix_smem = lambda nq, rot: 2304 + rot * ((nq * 9252 + 15) // 16 * 16)      # mix3.cu の struct Sm


def cubin(fn, defs):
    from ..image import load
    return load("mixgate", fn, defs)


class Side:
    MA, MM = 64, 64                                # gate の 1 CTA の行数 (注意の側 / MLP の側)

    def __init__(self, p4):
        self.p, self.t, self.fm, self.fg = p4, p4.t, {}, {}
        # 塊のトークン数。gate の CTA (注意の側は射影が 3 つ) が SM にちょうど 1 回ずつ配られる長さ。36 SM で 768 と 2,304 になり、間の値 (21 MB) は L2 に収まる
        self.CA, self.CM = self.MA * max(1, self.t.nsm // 3), self.MM * self.t.nsm
        lib, cu = self.t.lib, self.t.cu; from importlib import import_module
        self.R3Args, self.R3Seg = (getattr(import_module(type(p4).side_in.__module__), n) for n in ("R3Args", "R3Seg"))
        o = self.t.alloc(16)
        for m in {self.MA, self.MM}:
            f = cu.module(cubin("gate4.cu", gate_defs(m))); cu.fn(f, "smem_size")(1, 1, [o]); lib.n2rt_sync(); z = C.c_int(); assert lib.n2rt_memcpy_d2h(C.addressof(z), o, 4) == 0; self.fg[m] = cu.fn(f, "gate4"), z.value

    def mix(self, a, T0, T, nb, nq=1, nm=0, rot=0):
        k = nb, nq, nm, rot
        if k not in self.fm: self.fm[k] = self.t.cu.fn(self.t.cu.module(cubin(MIXF, mix_defs(*k))), "mix")
        a.T0, a.E = T0, T0 + T; self.fm[k]((T + TK - 1) // TK, 288, [a], mix_smem(nq, rot)); self.t.mark("mix")

    def gate(self, T, x, m, li, js, M):
        """x, m は T 行だけの一時領域の番地。y は m に上書きする。js = 射影の番号 (0-2 = q, k, v、3 = MLP)。"""
        J, w, at = len(js), self.t.w.layers[li]["mg"], self.p.at; g = GateA(coef=self.t.at("coef"), S=T, J=J, ncf=J)
        for i, j in enumerate(js): g.x[i], g.m[i], g.y[i], g.w1[i], g.w2[i], g.w3[i] = x[i], m[i], m[i], w[j][0], at["g", li, j, 1], at["g", li, j, 2]
        f, sm = self.fg[M]; f((T + M - 1) // M * J, 8 * M, [g], sm); self.t.mark("gate")

    @staticmethod
    def ext(a, S): b = MixA.from_buffer_copy(bytes(a) + bytes(C.sizeof(MixA) - C.sizeof(a))); b.S = S; return b

    def side_in(self, S, a, nb, nq, nm, li, nws):
        """注意の入力を作り、回転した INT8 を xq / xs に書く。a は出力先以外を埋めた trunk.MixA。"""
        p, t, at = self.p, self.t, self.t.at; b = self.ext(a, S); s, Q = p.P.rot[(li, "attn_in")]
        if not nm:                                 # ゲートなし: 合成の中で回転まで済ませる
            b.rs, b.rM = s, Q
            for j in range(nq): b.nw[j], b.rq[j], b.rqs[j] = nws[j], at("xq") + j * S * 2304, at("xs") + j * S * 4
            return self.mix(b, 0, S, nb, nq, 0, 1)
        n = nq + 3; z = (at("moe") - at("xb")) // (n * 4608); CH = min(self.CA, S, z if z < 64 else z // 64 * 64); tmp = [at("xb") + i * 4608 * CH for i in range(n)]
        for T0 in range(0, S, CH):
            T = min(CH, S - T0)
            for j in range(nq): b.xb[j] = tmp[j] - T0 * 4608
            for j in range(3): b.xm[j] = tmp[nq + j] - T0 * 4608
            b.coef = at("coef") - T0 * 48; self.mix(b, T0, T, nb, nq, nm); self.gate(T, [tmp[j % nq] for j in range(3)], tmp[nq:], li, (0, 1, 2), self.MA)
            r = self.R3Args(n=3, S=T, sg=s, M=p.Q[li, 9])
            for j in range(3): r.s[j] = self.R3Seg(x=tmp[nq + j], q=at("xq") + (j * S + T0) * 2304, qs=at("xs") + (j * S + T0) * 4, nw=nws[j])
            p.rot(9, r); t.mark("rot")

    def side_mlp(self, S, a, nb, nm, li, nw, xs):
        """MoE の入力。mlpx (BF16) と、ルーター用の INT8 (mlpq、128 列ごとの倍率 xs) を書く。"""
        t, at = self.t, self.t.at; b = self.ext(a, S); o = MixA(S=S) if nm else b; o.nw[0], o.xb[0], o.xq[0], o.xs[0] = nw, at("mlpx"), at("mlpq"), xs
        if not nm: return self.mix(b, 0, S, nb)
        x, y = at("mlpn"), t.base + 16128 * t.max_S  # mlpq の後ろから moe の手前までは空いている
        for T0 in range(0, S, self.CM):
            T = min(self.CM, S - T0); b.xb[0], b.xm[0], b.coef = x - T0 * 4608, y - T0 * 4608, at("coef") - T0 * 16
            self.mix(b, T0, T, nb, 1, nm); self.gate(T, [x], [y], li, (3,), self.MM); o.prev = y - T0 * 4608; self.mix(o, T0, T, 0)


def attach(p4): s = Side(p4); p4.side_in, p4.side_mlp, p4.side3 = s.side_in, s.side_mlp, s; return s
def detach(p4): [p4.__dict__.pop(k, None) for k in ("side_in", "side_mlp", "side3")]
