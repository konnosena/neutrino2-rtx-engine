"""エキスパートの差し込み口。

骨組み (trunk) に付ける:
    from <このフォルダー> import moe_slot
    t.moe = moe_slot(t)                      # 専用の作業領域は SM 1 つにつき 0.42 MiB (36 SM で約 16 MiB)。残りは mlpx と moe の間の空きを使う
単独で使う:
    ex = Experts(handle); ex.bytes(S) -> (トークン数に比例する分, 固定の分)
    ex(li, x, S, idx, w, out, tok, fix)      # x / out: BF16 [S, 2304]、idx: int64 [S, 8]、w: f32 [S, 8]。番地 (int、256 バイト境界)

S は 1-32768 の任意の値。既定ストリームに積むだけで、終わりは待たない。x と out は重なってはいけない。
"""
import ctypes as C
from ..image import load
from .run import Moe, P

class Experts:
    def __init__(s, handle, layers=24, cubin=None, sm=36):
        from fermion._neutrino2._gpu import _cuda_rt
        f = _cuda_rt.load_lib().n2_get_moe_ptrs; f.argtypes = [C.c_void_p, C.c_int, C.c_int] + [C.POINTER(P)] * 7; f.restype = C.c_int
        s.L = []; s.cubin = cubin or load("moe", "moe.cu"); s.m = {}; s.sm = sm
        for li in range(layers):
            v = []
            for side in (0, 1):
                o = [P() for _ in range(7)]; r = f(getattr(handle, "value", handle), li, side, *[C.byref(x) for x in o])
                if r: raise RuntimeError(f"層 {li} のエキスパートの重みが VRAM に無い ({r})")
                v.append(tuple(x.value for x in o))
            s.L.append((v[0][:6], v[1][:6], v[0][6]))
    def _moe(s, S):
        if S not in s.m: s.m[S] = Moe(S, mod=next(iter(s.m.values())).m if s.m else None, cubin=s.cubin, sm=s.sm)
        return s.m[S]
    def bytes(s, S): m = s._moe(S); return m.tok_bytes, m.fix_bytes
    def __call__(s, li, x, S, idx, w, out, tok, fix):
        assert not (tok | fix) & 255, "作業領域は 256 バイト境界"
        m = s._moe(S); m.place(tok, fix); g, d, lut = s.L[li]; m.run(g, d, lut, x, S, idx, w, out)

def moe_slot(t, cubin=None):
    ex = Experts(t.r.handle, cubin=cubin, sm=t.nsm); fix = (t.alloc(ex.bytes(64)[1] + 256) + 255) & ~255
    def moe(t, c):
        x = t.at("mlpx"); tok = (x + 4608 * t.max_S + 255) & ~255
        if tok + ex.bytes(c.S)[0] > t.at("moe"): raise RuntimeError("mlpx と moe の間の空きが足りない")
        ex(c.li, x, c.S, t.at("idx"), t.at("w"), t.at("moe"), tok, fix)
    moe.ex = ex
    return moe
