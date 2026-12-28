"""エキスパート用カーネルの呼び出し側。単体テストとエンジン内の両方で使う。"""
import ctypes as C, time
import numpy as np
from .cu import Buf, Mod, ck, cu, sync
P = C.c_uint64
class Side(C.Structure): _fields_ = [(n, P) for n in ("pay", "off", "bits", "rs", "sg", "q9")]
class Prm(C.Structure):
    _fields_ = [("g", Side), ("d", Side)] + [(n, P) for n in ("lut", "xq", "sx", "tok", "w", "blk", "ctl", "out", "scr")]
S_MAX = 32768                    # 1 回のトークン数の上限 (moe.cu の XC と同じ値)
class Moe:
    """T_max トークンまでの作業領域を持つ。ws を渡すと、その番地から使う。"""
    def __init__(s, T_max, cubin=None, mod=None, sm=36):
        assert 0 < T_max <= S_MAX, T_max; s.sm = sm      # sm: SM の数。mo_main は SM ごとに 1 CTA が常駐する
        s.m = mod or Mod(cubin); o = Buf(64); s.m("mo_smem", 1, 1, o); s.smem, s.scr, sz = (int(v) for v in o.get(np.int32, (3,))); o.free()
        assert sz == C.sizeof(Prm), (sz, C.sizeof(Prm)); s.T = T_max
        n = T_max * 8; al = lambda v: (v + 255) & ~255
        # トークン数に比例する領域 (tok) と固定の領域 (fix)。fix の中の scr は SM ごとの h
        s.lay, s.reg = {}, {}; z = [0, 0]
        for r, k, b in ((0, "xq", T_max * 2304), (0, "out", T_max * 9216), (0, "sx", (S_MAX + T_max) * 4), (0, "tok", n * 4), (0, "w", n * 4),
                        (1, "cnt", 1024), (1, "ctl", 256), (1, "blk", (128 + S_MAX * 8 // 128 + 8) * 12), (1, "scr", s.scr * sm)):
            s.lay[k] = z[r]; s.reg[k] = r; z[r] += al(b)
        s.tok_bytes, s.fix_bytes = z; s.bytes = sum(z); s.buf = None; s.ws = None
        for k in s.lay: s.lay[k] += z[0] * s.reg[k]
    def place(s, tok, fix): s.ws = (tok, fix - s.tok_bytes)      # 外から渡された番地を使う (どちらも 256 バイト境界)
    def ptr(s, k):
        if s.ws: return s.ws[s.reg[k]] + s.lay[k]
        if s.buf is None: s.buf = Buf(s.bytes)
        return s.buf.p + s.lay[k]
    def run(s, g, d, lut, x, T, idx, w, out, only=None):
        """g / d = (pay, off, bits, rs, sg, q9) の番地。x, idx, w, out も番地。"""
        q = s.ptr; m = s.m; n = T * 8; U = C.c_uint64; st = []
        def go(*a, **k):
            if only is not None: sync(); t0 = time.perf_counter()
            m(*a, **k)
            if only is not None: sync(); only[a[0]] = only.get(a[0], 0) + time.perf_counter() - t0
        ck(cu.cuMemsetD8Async(U(q("cnt")), 0, C.c_size_t(1024), None)); ck(cu.cuMemsetD8Async(U(q("ctl")), 0, C.c_size_t(256), None)); ck(cu.cuMemsetD8Async(U(q("out")), 0, C.c_size_t(T * 2304 * 4), None))
        go("mo_xprep", (T + 7) // 8, 256, U(x), U(g[4]), U(g[5]), U(q("xq")), U(q("sx")), T)
        go("mo_count", min(2 * s.sm, (n + 255) // 256), 256, U(idx), U(q("cnt")), n)
        go("mo_plan", 1, 128, U(q("cnt")), U(q("blk")), U(q("ctl")), s.sm)
        go("mo_fill", min(2 * s.sm, (n + 255) // 256), 256, U(idx), U(w), U(q("cnt")), U(q("tok")), U(q("w")), n)
        p = Prm(Side(*g), Side(*d), lut, q("xq"), q("sx"), q("tok"), q("w"), q("blk"), q("ctl"), q("out"), q("scr"))
        go("mo_main", s.sm, 256, p, smem=s.smem)
        go("mo_fin", 4 * s.sm, 256, U(q("out")), U(out), T * 2304)
