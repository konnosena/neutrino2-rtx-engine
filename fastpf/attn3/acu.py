"""カーネルの読み込みと、ドライバー API での起動。エンジンと同じ CUDA コンテキストで動く。"""
from __future__ import annotations
import ctypes as C
from pathlib import Path

HERE = Path(__file__).resolve().parent
_cu = None


def cu():
    global _cu
    if _cu is None:
        _cu = C.WinDLL("nvcuda.dll")
        _cu.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.c_void_p, C.c_void_p]
        _cu.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]
        _cu.cuMemFree_v2.argtypes = [C.c_uint64]
        _cu.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]
        _cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]
        _cu.cuMemGetAddressRange_v2.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64]
        _cu.cuModuleGetGlobal_v2.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_void_p, C.c_char_p]
        _cu.cuCtxSetCurrent.argtypes = [C.c_void_p]
    return _cu


def ck(r, what=""):
    if r:
        raise RuntimeError(f"CUDA ドライバー API エラー {r} {what}")


def own_context(dev=0):
    """エンジン無しで試すとき用。"""
    c = cu(); ck(c.cuInit(0)); d = C.c_int(); ck(c.cuDeviceGet(C.byref(d), dev))
    ctx = C.c_void_p(); ck(c.cuDevicePrimaryCtxRetain(C.byref(ctx), d)); ck(c.cuCtxSetCurrent(ctx)); return ctx


class Module:
    def __init__(self, cubin: bytes):
        self.m = C.c_void_p(); ck(cu().cuModuleLoadData(C.byref(self.m), cubin), "ModuleLoad"); self.f = {}

    def fn(self, name):
        if name not in self.f:
            f = C.c_void_p(); ck(cu().cuModuleGetFunction(C.byref(f), self.m, name.encode()), name); self.f[name] = f
        return self.f[name]

    def info(self, name):
        v = C.c_int(); r = {}
        for a, k in ((0, "max_threads"), (1, "shared"), (3, "local"), (4, "regs")):
            cu().cuFuncGetAttribute(C.byref(v), a, self.fn(name)); r[k] = v.value
        return r

    def run(self, name, grid, block, args, smem=0, stream=None):
        """args: ctypes の値の並び。"""
        ps = (C.c_void_p * len(args))(*[C.cast(C.byref(x), C.c_void_p) for x in args])
        g = tuple(grid) + (1,) * (3 - len(grid)) if isinstance(grid, (tuple, list)) else (grid, 1, 1)
        if smem > 49152: ck(cu().cuFuncSetAttribute(self.fn(name), 8, smem), "smem の上限")      # 48 KiB を超える smem は、先に上限を上げておく
        ck(cu().cuLaunchKernel(self.fn(name), *g, block, 1, 1, smem, stream, ps, None), name)


class Buf:
    def __init__(self, n, data=None):
        p = C.c_uint64(); ck(cu().cuMemAlloc_v2(C.byref(p), n), "alloc"); self.ptr, self.n = p.value, n
        if data is not None: self.put(data)

    def put(self, a, off=0): ck(cu().cuMemcpyHtoD_v2(self.ptr + off, a.ctypes.data, a.nbytes))

    def get(self, shape, dt, off=0):
        import numpy as np
        a = np.empty(shape, dt); ck(cu().cuMemcpyDtoH_v2(a.ctypes.data, self.ptr + off, a.nbytes)); return a

    def free(self):
        if self.ptr: cu().cuMemFree_v2(self.ptr); self.ptr = 0


def sync(): ck(cu().cuCtxSynchronize(), "sync")
P = C.c_uint64; I = C.c_int; F = C.c_float; L = C.c_longlong


def build(name, defs=()):
    from ..image import load
    return load("attn3", name, defs)
