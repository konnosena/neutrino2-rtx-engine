"""注意カーネル一式の薄い包み。ポインタはすべて int (デバイスの番地)。"""
import os, ctypes as C, numpy as np
try: from . import acu as cu
except ImportError: import acu as cu
TILE = 16896; P64, I32 = C.c_uint64, C.c_int

class GArgs(C.Structure):
    _fields_ = [(n, P64) for n in "q rs rel sink kv out sums stat bal".split()] + [(n, I32) for n in "stride tile0 S q0 t_lo t_hi k_lo window first last".split()] + [("scale", C.c_float), ("eps", C.c_float), ("nul", I32)]
class KArgs(C.Structure):
    _fields_ = [("ck", P64), ("cv", P64), ("cstride", C.c_int64), ("hk", P64), ("hv", P64), ("hstride", C.c_int64), ("bal", P64), ("dst", P64)] + [(n, I32) for n in "mod nseal q0 k_lo k_hi stride tile0 t_first".split()]
class FArgs(C.Structure):
    _fields_ = [(n, P64) for n in "k0 k1 ks v0 v1 vs kperm vperm kstd kmean kms bal dst".split()] + [(n, I32) for n in "nb64 nb16 seed_k seed_v stride tile0 t_first pad".split()]

class Kern:
    def __init__(s):
        s.g, s.g2, s.f = (cu.Module(cu.build(n)) for n in ("gattn.cu", "gattn2.cu", "fkdec.cu")); s.v = int(os.environ.get("N2_ATTN_V", "2"))
    def ringw(s, k, v, rk, rv, pos0, S, n): s.g.run("ringw", ((min(S, n) * 8 + 127) // 128, 8), 128, [P64(k), P64(v), P64(rk), P64(rv), I32(pos0), I32(S), I32(n)])
    def quant(s, t0, t1, **kw): s.g.run("kvq8", (t1 - t0, 8), 256, [KArgs(t_first=t0, **kw)])
    def decode(s, t0, t1, **kw): s.f.run("fkdec", (t1 - t0, 8), 512, [FArgs(t_first=t0, **kw)])
    def attn(s, **kw):
        a = GArgs(**kw); nq = (a.q0 + a.S - 1) // 64 - a.q0 // 64 + 1
        if a.window or s.v == 1: return s.g.run("gattn", (nq, 8), 384, [a], smem=2 * TILE)       # 窓: 1 ブロック = 3 ヘッド x 64 問い合わせ
        assert a.k_lo == 0; s.g2.run("gattn", ((nq + 1) // 2, 24), 256, [a], smem=6 * TILE)      # 全体: 1 ヘッド x 128 問い合わせ
