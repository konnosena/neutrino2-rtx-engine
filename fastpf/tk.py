"""幹の土台: カーネルの読み込みと起動。"""
from __future__ import annotations
import ctypes as C, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def compile_file(fn, defs=()):
    from .image import load
    return load("", fn, defs)


class Cu:
    """ドライバー API。エンジンの DLL が作った (主) コンテキストを使う。"""

    def __init__(self, lib):
        self.lib = lib
        self.d = C.WinDLL("nvcuda.dll")
        lib.n2rt_set_device(0)
        lib.n2rt_sync()
        ctx = C.c_void_p()
        self.ck(self.d.cuCtxGetCurrent(C.byref(ctx)))
        if not ctx.value:   # DLL がコンテキストを積んでいないときは主コンテキストを取る
            dev = C.c_int(); self.ck(self.d.cuDeviceGet(C.byref(dev), 0))
            self.ck(self.d.cuDevicePrimaryCtxRetain(C.byref(ctx), dev)); self.ck(self.d.cuCtxSetCurrent(ctx))
        self.ctx = ctx
        self.d.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.c_void_p, C.c_void_p]

    @staticmethod
    def ck(r):
        if r:
            raise RuntimeError(f"CUDA ドライバー API エラー {r}")

    def module(self, cubin: bytes):
        m = C.c_void_p(); self.ck(self.d.cuModuleLoadData(C.byref(m), cubin)); return m

    def fn(self, mod, name: str):
        f = C.c_void_p(); self.ck(self.d.cuModuleGetFunction(C.byref(f), mod, name.encode())); return Kernel(self, f, name)


class Kernel:
    def __init__(self, cu, f, name):
        self.cu, self.f, self.name = cu, f, name
        self.launch = cu.d.cuLaunchKernel

    def attr(self, i):
        v = C.c_int(); self.cu.ck(self.cu.d.cuFuncGetAttribute(C.byref(v), i, self.f)); return v.value

    def info(self):
        return dict(max_threads=self.attr(0), smem=self.attr(1), local=self.attr(3), regs=self.attr(4))

    def __call__(self, grid, block, args, smem=0):
        """args: ctypes の値か構造体の並び。int は 64 bit のポインターとして渡す。"""
        a = [C.c_uint64(x) if isinstance(x, int) else x for x in args]
        ps = (C.c_void_p * len(a))(*[C.cast(C.byref(x), C.c_void_p) for x in a])
        g = grid if isinstance(grid, tuple) else (grid, 1, 1)
        b = block if isinstance(block, tuple) else (block, 1, 1)
        if smem > 48 * 1024 and not getattr(self, "opt", 0):   # 48 KB を超える共有メモリーは明示の許可が要る (上限 99 KB)
            self.cu.ck(self.cu.d.cuFuncSetAttribute(self.f, 8, smem)); self.opt = 1
        r = self.launch(self.f, *g, *b, smem, None, ps, None)
        if r:
            raise RuntimeError(f"{self.name}: cuLaunchKernel {r}")


u32, i32, f32 = C.c_uint32, C.c_int32, C.c_float


def bf16(a):
    """float32 -> bf16 (最近接偶数)。"""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def unbf(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


