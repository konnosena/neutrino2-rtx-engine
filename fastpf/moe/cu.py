"""CUDA ドライバー API の薄い包み。エンジンのコンテキストで使う。"""
import ctypes as C, os, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
cu = C.WinDLL("nvcuda.dll")
cu.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.c_void_p, C.c_void_p]
cu.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]
cu.cuMemFree_v2.argtypes = [C.c_uint64]
cu.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]
cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]
cu.cuMemsetD8_v2.argtypes = [C.c_uint64, C.c_ubyte, C.c_size_t]

def ck(r, what=""):
    if r: raise RuntimeError(f"CUDA エラー {r} {what}")

def sync(): ck(cu.cuCtxSynchronize(), "sync")

class Buf:
    def __init__(s, n):
        s.n = int(n); p = C.c_uint64(); ck(cu.cuMemAlloc_v2(C.byref(p), s.n), f"alloc {n}"); s.p = p.value
    @classmethod
    def of(cls, a): a = np.ascontiguousarray(a); b = cls(a.nbytes); b.put(a); return b
    def put(s, a): a = np.ascontiguousarray(a); ck(cu.cuMemcpyHtoD_v2(s.p, a.ctypes.data, a.nbytes))
    def get(s, dt, shape=None, off=0):
        cnt = int(np.prod(shape)) if shape is not None else (s.n - off) // np.dtype(dt).itemsize
        a = np.empty(cnt, dt); ck(cu.cuMemcpyDtoH_v2(a.ctypes.data, s.p + off, a.nbytes), "d2h")
        return a.reshape(shape) if shape is not None else a
    def zero(s, v=0): ck(cu.cuMemsetD8_v2(s.p, v, s.n)); return s
    def free(s):
        if s.p: cu.cuMemFree_v2(s.p); s.p = 0

class Mod:
    def __init__(s, path):
        s.m = C.c_void_p(); s.f = {}; ck(cu.cuModuleLoadData(C.byref(s.m), path if isinstance(path, bytes) else Path(path).read_bytes()), "エキスパートのカーネル")
    def fn(s, name):
        if name not in s.f:
            f = C.c_void_p(); ck(cu.cuModuleGetFunction(C.byref(f), s.m, name.encode()), name); s.f[name] = f
        return s.f[name]
    def __call__(s, name, grid, block, *args, smem=0):
        """引数: Buf / float (f32) / int (32 ビットに収まれば int、それ以上は番地) / ctypes の値。番地 0 は c_uint64(0) で渡す。"""
        a = [x if isinstance(x, (C._SimpleCData, C.Structure)) else C.c_uint64(x.p) if isinstance(x, Buf) else
             C.c_float(x) if isinstance(x, float) else C.c_uint64(x) if x > 0xFFFFFFFF else C.c_int(x) for x in args]
        ps = (C.c_void_p * max(1, len(a)))(*[C.cast(C.byref(x), C.c_void_p) for x in a])
        g = tuple(grid) if isinstance(grid, (tuple, list)) else (grid,); g += (1,) * (3 - len(g))
        if smem > 49152: ck(cu.cuFuncSetAttribute(s.fn(name), 8, smem), "共有メモリーの上限")   # 48 KB を超えるときに要る
        ck(cu.cuLaunchKernel(s.fn(name), *g, block, 1, 1, smem, None, ps, None), name)

def best(fn, n=5):
    t = []
    for _ in range(n): sync(); t0 = time.perf_counter(); fn(); sync(); t.append(time.perf_counter() - t0)
    return min(t) * 1e3
