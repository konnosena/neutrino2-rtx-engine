"""fkv5 の 1 パス分の構造体を、エンジンの中から見つける (fastpf/attn と同じ方法)。"""
import ctypes as C
import numpy as np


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


def stag(d, p):
    """half の置き場の、ヘッドごとの刻み (値の数)。d = nvcuda.dll。"""
    b, m = C.c_uint64(), C.c_size_t(); r = d.cuMemGetAddressRange_v2(C.byref(b), C.byref(m), C.c_uint64(p)); assert r == 0 and b.value == p, (r, hex(p)); return m.value // 16
