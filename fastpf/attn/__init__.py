"""注意の速い経路。幹 (trunk.py) の差し込み口 Trunk.attn(t, c) に入れて使う。

    import attn; attn.install(runtime)        # trunk.install(runtime, max_S) のあとに呼ぶ

- K/V は INT8 のタイル (64 トークン、1 トークン 2,112 B / パス)。QK は INT8 x INT8、PV は UINT8 x INT8。
- 全体注意の過去は、fkv5 の圧縮データから小さいバッファ (既定 64 MiB) へ区切って戻す。512 MiB の BF16 の読み出しは使わない。
- S は 1 以上なら何でもよい (pos0 が 64 の倍数でなくても動く)。KV と環への書き込みは標準と同じ形なので、デコードはそのまま続けられる。
環境変数: N2_ATTN_BUF_MIB = タイルのバッファ (64)、N2_ATTN_V=1 = 全体注意を第 1 版のカーネル (gattn.cu) に戻す。
"""
from __future__ import annotations
import ctypes as C, os, time
import numpy as np
from . import acu as cu
from .kern import Kern, TILE

ISQ = 128 ** -.5
HTILE = 8 * TILE             # 64 トークン x 8 ヘッド


class _MBI(C.Structure):
    _fields_ = [("b", C.c_void_p), ("ab", C.c_void_p), ("ap", C.c_uint32), ("p", C.c_uint16), ("sz", C.c_size_t), ("st", C.c_uint32), ("pr", C.c_uint32), ("ty", C.c_uint32)]


def _words(p, n):
    """ホストの番地 p から最大 n バイトを読む。読めない番地なら None。"""
    k = C.WinDLL("kernel32"); k.VirtualQuery.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]; m = _MBI()
    if not k.VirtualQuery(p, C.byref(m), C.sizeof(m)) or m.st != 0x1000 or m.pr not in (2, 4): return None
    n = min(n, m.b + m.sz - p) & ~7
    return np.frombuffer((C.c_char * n).from_address(p), dtype=np.uint64).copy() if n >= 0xC0 else None


def find_passes(handle, cap):
    """エンジンの中から fkv5 の 1 パス分の構造体 (0xC0 B) を探す。{パス: u64[24]}。
    形: i32 [スロット数, cap, ?, cap/64, cap/16, cap, 1, パス, K の種, V の種]、続いてデバイスの番地。"""
    seen, todo, out = set(), [(handle, 0, 1 << 18)], {}
    while todo and len(out) < 8 and len(seen) < 60000:
        p, lv, n = todo.pop(0)
        if p in seen: continue
        seen.add(p); w = _words(p, n)
        if w is None: continue
        i = w[:len(w) // 1].view(np.int32); ok = np.flatnonzero((i[:-5] == cap // 64) & (i[1:-4] == cap // 16) & (i[2:-3] == cap))
        for j in ok:
            s = _words(p + int(j) * 4 - 12, 0xC0)
            if s is None: continue
            q = s.view(np.int32)
            if q[1] == cap and 0 <= q[7] < 48 and all(int(x) > 1 << 30 for x in s[5:22]): out[int(q[7])] = s
        if lv < 2: todo += [(int(x), lv + 1, 0x4000) for x in w if 1 << 32 < int(x) < 1 << 47 and int(x) % 8 == 0]
    return out


class Attn:
    def __init__(self, t):
        self.k, self.t = Kern(), t; lib = t.lib
        self.t0 = 0.0
        b = np.load(cu.HERE / "bal_p.npy");   # 添字は KV と同じパス番号 p。実行順ではない
        self.bal = t.alloc(b.nbytes); assert lib.n2rt_memcpy_h2d(self.bal, b.ctypes.data, b.nbytes) == 0; lib.n2rt_sync()
        self.write = True      # False = 検査用 (KV と環へ書かない)
        self.nbuf = 0; self.S = 0; self.ns = 0; self.buf = self.sums = None
        self.want = int(float(os.environ.get("N2_ATTN_BUF_MIB", 64)) * 2**20) // HTILE
        full = t.e._slot0_views.full; f = next(x for x in full if x is not None)
        assert f.kv_quant == 2, "fkv5_3.48b だけに対応"
        self.fk = find_passes(t.r.handle, f.cap); need = [i for i, x in enumerate(full) if x is not None]
        assert sorted(self.fk) == need, (sorted(self.fk), need)

    def reserve(self, S):
        """S トークンのブロックに要る分を 1 回だけ確保する。スライド窓は環 1,024 + S が 1 回で載る大きさが要る。"""
        n = max(self.want, (S + 1024) // 64 + 2)
        if n > self.nbuf or S > self.S:
            self.t.lib.n2rt_sync(); A = self.t.crt.CudaBuffer
            for b in (self.buf, self.sums): b and b.free()
            self.nbuf, self.S = max(n, self.nbuf), max(S, self.S); self.buf, self.sums = A(self.t.lib, self.nbuf * HTILE), A(self.t.lib, self.S * 96)

    # 計時 (prof = {} のとき、部分ごとに同期して足す)
    prof = None
    def mark(self, n):
        if self.prof is None: return
        self.t.lib.n2rt_sync(); x = time.perf_counter(); self.prof[n] = self.prof.get(n, 0) + x - self.t0; self.t0 = x

    def __call__(self, t, c):
        S, p, q0, L, lib = c.S, c.p, c.pos0, c.L, t.lib; self.reserve(S)
        k, v, B, bal, v_ = t.at("k"), t.at("v"), self.buf.ptr, self.bal + p * 16384, t.e._slot0_views
        self.mark("-")
        com = dict(q=t.at("q"), rs=t.at("rs"), rel=L["relT"], sink=t.at("sink"), kv=B, out=t.at("attn"), sums=self.sums.ptr, stat=0, bal=bal, S=S, q0=q0, scale=ISQ, eps=0.0)
        cur = dict(ck=k, cv=v, cstride=S * 128, bal=bal, dst=B, q0=q0, k_hi=q0 + S); nt = (q0 + S + 63) // 64
        if L["is_sliding"]:
            rk, rv, n = v_.slide[p]; lo = max(0, q0 - 1023); t0 = lo // 64
            self.k.quant(t0, nt, hk=rk, hv=rv, hstride=n * 128, mod=n, nseal=0, k_lo=lo, stride=nt - t0, tile0=t0, **cur); self.mark("窓: 量子化")
            self.k.attn(stride=nt - t0, tile0=t0, t_lo=t0, t_hi=nt, k_lo=lo, window=1024, first=1, last=1, **com); self.mark("窓: 注意")
            if self.write: self.k.ringw(k, v, rk, rv, q0, S, n); self.mark("窓: 環への書き込み")
            return
        s = self.fk[p]; i32 = s.view(np.int32); a = [int(x) for x in s]
        if q0 and (p == 5 or self.ns < 0):          # 封印済みブロックの数 (全パスで同じ)
            x = C.c_int(); assert lib.n2rt_memcpy_d2h(C.addressof(x), a[21], 4) == 0; self.ns = x.value
        ns = self.ns if q0 else 0; hist = dict(hk=a[19], hv=a[20], hstride=self.stag(a[19]), mod=0, nseal=ns, k_lo=0)
        hi = nt
        while hi > 0:
            lo = max(0, hi - self.nbuf); at = dict(stride=self.nbuf, tile0=lo)
            d0, d1 = max(lo, 1), min(hi, 1 + ns)
            if d1 > d0:
                self.k.decode(d0, d1, k0=a[13], k1=a[14], ks=a[15], v0=a[16], v1=a[17], vs=a[18], kperm=a[7], vperm=a[8], kstd=a[6], kmean=a[9], kms=a[10],
                              bal=bal, dst=B, nb64=int(i32[3]), nb16=int(i32[4]), seed_k=int(i32[8]), seed_v=int(i32[9]), **at); self.mark("全体: fkv5 の復号")
            for x, y in ((lo, min(hi, 1)), (max(lo, 1 + ns), hi)):
                if y > x: self.k.quant(x, y, **hist, **at, **cur)
            self.mark("全体: 量子化")
            self.k.attn(t_lo=lo, t_hi=hi, k_lo=0, window=0, first=int(hi == nt), last=int(lo == 0), **at, **com); hi = lo; self.mark("全体: 注意")
        if not self.write: return
        # lib を直接呼ぶと Fkv5KVRT の _cur_len が更新されず、デコードが古い長さを読む。write を通す (幹と同じ)
        v_.full[p].write(q0, k, v, S, **({} if q0 else dict(q_ptr=t.at("q"), q_sh=128, q_ss=3072))); self.mark("全体: KV の書き込み")

    def stag(self, p):
        """half の置き場の、ヘッドごとの刻み (値の数)。"""
        if not hasattr(self, "_st"):
            b, m = C.c_uint64(), C.c_size_t(); cu.ck(cu.cu().cuMemGetAddressRange_v2(C.byref(b), C.byref(m), p)); assert b.value == p; self._st = m.value // 16
        return self._st


def install(runtime):
    e = runtime
    while not hasattr(e, "prefill"): e = getattr(e, "engine", None) or e._eng
    t = getattr(e, "_trunk", None); assert t is not None, "先に trunk.install(runtime) を呼ぶ"
    t.attn = Attn(t); return t.attn
