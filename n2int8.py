"""射影行列と lm_head を INT8 だけで VRAM に置き、エキスパート全層を VRAM に載せるための差し替え。

エンジンには BF16 の重みから INT8 (128 要素ごとに倍率 1 つ) の「デコード用コピー」を作る機能がある。
標準では BF16 と INT8 の両方を持つため 8 GB では作れない。ここでは
  1. エキスパートを読み込む前にコピーを作り (n2_build_dec_copies)
  2. 中身を元の BF16 と照合してから、BF16 側 (約 2.1 GB) を解放し
  3. プリフィルで行列が要るときだけ、小さな作業領域へ BF16 に戻して既存の cuBLAS に渡す。
デコードはエンジンの INT8 カーネルがそのまま使う。バイナリもパッケージも変更しない。
解放した行列のポインタは存在しない番地に置き換えるので、想定外の経路が触れば黙って壊れずエラーになる。
"""
from __future__ import annotations

import ctypes as C
import os
import sys

import numpy as np

KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "o_gate", "rpb_proj")
FAKE_BASE = 0x7E0000000000
STATE: dict = {"on": False}

_SRC = r"""
extern "C" __global__ void dq(const unsigned long long* q, const unsigned short* s, uint4* o, unsigned n8) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  unsigned h = s[i >> 4];
  float f = __uint_as_float((h & 0x7fffu) << 13) * __uint_as_float(0x77800000u);
  if (h & 0x8000u) f = -f;
  unsigned long long v = q[i];
  unsigned w[4];
  for (int j = 0; j < 4; j++) {
    unsigned r = 0;
    for (int b = 0; b < 2; b++) {
      float x = f * (float)(signed char)((v >> (16 * j + 8 * b)) & 0xff);
      unsigned u = __float_as_uint(x);
      u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
      r |= u << (16 * b);
    }
    w[j] = r;
  }
  o[i] = make_uint4(w[0], w[1], w[2], w[3]);
}
"""


class _Gpu:
    """ドライバー API で展開カーネルを 1 つだけ動かす。エンジンと同じコンテキストを使う。"""

    def __init__(self):
        self.cu = C.WinDLL("nvcuda.dll")
        ctx = C.c_void_p()
        self._ck(self.cu.cuCtxGetCurrent(C.byref(ctx)))
        if not ctx.value:
            raise RuntimeError("CUDA コンテキストがありません")
        self.ctx = ctx
        self.cu.cuMemGetAddressRange_v2.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64]
        self.cu.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.c_void_p, C.c_void_p]
        ptx = self._compile()
        mod = C.c_void_p()
        self._ck(self.cu.cuModuleLoadData(C.byref(mod), ptx))
        self.f = C.c_void_p()
        self._ck(self.cu.cuModuleGetFunction(C.byref(self.f), mod, b"dq"))

    @staticmethod
    def _ck(r):
        if r:
            raise RuntimeError(f"CUDA ドライバー API エラー {r}")

    @staticmethod
    def _compile() -> bytes:
        import nvidia
        from pathlib import Path
        dll = next(p for d in nvidia.__path__ for p in Path(d, "cuda_nvrtc", "bin").glob("nvrtc64_*_0.dll"))
        os.add_dll_directory(str(dll.parent))
        for b in dll.parent.glob("nvrtc-builtins*.dll"):
            C.WinDLL(str(b))
        rt = C.WinDLL(str(dll))
        prog = C.c_void_p()
        if rt.nvrtcCreateProgram(C.byref(prog), _SRC.encode(), b"dq.cu", 0, None, None):
            raise RuntimeError("nvrtcCreateProgram")
        opts = (C.c_char_p * 1)(b"--gpu-architecture=compute_80")
        if rt.nvrtcCompileProgram(prog, 1, opts):
            n = C.c_size_t(); rt.nvrtcGetProgramLogSize(prog, C.byref(n))
            b = C.create_string_buffer(n.value); rt.nvrtcGetProgramLog(prog, b)
            raise RuntimeError(b.value.decode())
        n = C.c_size_t(); rt.nvrtcGetPTXSize(prog, C.byref(n))
        b = C.create_string_buffer(n.value); rt.nvrtcGetPTX(prog, b)
        return b.raw

    def range(self, p: int):
        b, n = C.c_uint64(), C.c_size_t()
        return (b.value, n.value) if self.cu.cuMemGetAddressRange_v2(C.byref(b), C.byref(n), p) == 0 else None

    def dq(self, q: int, s: int, out: int, n_el: int):
        cur = C.c_void_p()
        self.cu.cuCtxGetCurrent(C.byref(cur))
        if cur.value != self.ctx.value:
            self._ck(self.cu.cuCtxSetCurrent(self.ctx))
        n8 = n_el // 8
        a = [C.c_uint64(q), C.c_uint64(s), C.c_uint64(out), C.c_uint(n8)]
        ps = (C.c_void_p * 4)(*[C.cast(C.byref(x), C.c_void_p) for x in a])
        self._ck(self.cu.cuLaunchKernel(self.f, (n8 + 255) // 256, 1, 1, 256, 1, 1, 0, None, ps, None))


def _get(o, k):
    return o[k] if isinstance(o, dict) else getattr(o, k)


def _set(o, k, v):
    if isinstance(o, dict):
        o[k] = v
    else:
        setattr(o, k, v)


def _find_copies(gpu, handle: int, want: dict) -> dict:
    """エンジン構造体の中のコピー表 {BF16, …, INT8, 倍率, …, INT8} を探し、確保サイズと並びで確かめる。"""
    class MBI(C.Structure):
        _fields_ = [("b", C.c_void_p), ("ab", C.c_void_p), ("ap", C.c_uint32), ("p", C.c_uint16), ("sz", C.c_size_t),
                    ("st", C.c_uint32), ("pr", C.c_uint32), ("ty", C.c_uint32)]
    k32 = C.WinDLL("kernel32")
    k32.VirtualQuery.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    mb = MBI()
    k32.VirtualQuery(handle, C.byref(mb), C.sizeof(mb))
    n = min(mb.b + mb.sz - handle, 1 << 20) & ~7
    raw = np.frombuffer((C.c_char * n).from_address(handle), dtype=np.uint64).copy()
    out = {}
    for w, (rows, cols, _name) in want.items():
        for i in np.flatnonzero(raw == w):
            if i + 8 >= raw.size:
                continue
            q, s, q2 = int(raw[i + 5]), int(raw[i + 6]), int(raw[i + 8])
            if q != q2 or s < q + rows * cols or s > q + rows * cols + 256:
                continue
            r = gpu.range(q)
            if r and r[0] == q and r[1] >= s - q + rows * cols // 128 * 2:
                out[w] = (q, s)
                break
    return out


def _convert(weights, handle: int, lib) -> None:
    """BF16 → INT8 への切り替え (エキスパートの読み込み直前に 1 回だけ呼ばれる)。"""
    from fermion._neutrino2._gpu import _cuda_rt as crt

    gpu = _Gpu()
    lib.n2rt_sync()
    n = lib.n2_build_dec_copies(handle, 1)
    lib.n2rt_sync()
    want = {}
    dims = {"q_proj": (3072, 2304), "k_proj": (1024, 2304), "v_proj": (1024, 2304), "o_proj": (2304, 3072),
            "o_gate": (3072, 2304), "rpb_proj": (384, 2304)}
    for i, l in enumerate(weights.layers):
        for k in KINDS:
            want[int(_get(l, k))] = (*dims[k], f"L{i}.{k}")
    head = weights.head_w
    hr = head.nbytes // 2 // 2304
    want[int(head.ptr)] = (hr, 2304, "head")
    copies = _find_copies(gpu, handle, want)
    if n <= 0 or len(copies) != len(want):
        raise SystemExit(f"[n2int8] INT8 コピーを確認できません (作成 {n}、照合 {len(copies)}/{len(want)})。中止します。")

    # 展開先は 2 枚だけ: 大きい行列 (q, o, o_gate) で 1 枚、小さい行列 (k, v, rpb) で 1 枚を使い回す
    big, small = crt.CudaBuffer(lib, 3072 * 2304 * 2), crt.CudaBuffer(lib, 1024 * 2304 * 2)
    scratch = {k: small if k in ("k_proj", "v_proj", "rpb_proj") else big for k in KINDS}
    by_ptr = {int(b.ptr): b for b in weights._bufs}
    # 照合: すべての行列を展開し、元の BF16 との差を測る
    f32 = lambda a: (a.astype(np.uint32) << 16).view(np.float32)
    worst, tot_e, tot_w = ("", 0.0), 0.0, 0.0
    full = os.environ.get("N2_INT8_CHECK", "1")
    for w, (rows, cols, name) in want.items():
        if full == "0" or (full == "1" and name.split(".")[0] not in ("L0", "L11", "L23", "head")):
            continue
        q, s = copies[w]
        buf = scratch["q_proj"]
        for r0 in range(0, rows, 3072) if name != "head" else (0, 99 * 1024, (hr - 3072) // 16 * 16):
            m = min(3072 * 2304, (rows - r0) * cols)
            gpu.dq(q + r0 * cols, s + r0 * cols // 64, int(buf.ptr), m)
            lib.n2rt_sync()
            a, b = np.empty(m, np.uint16), np.empty(m, np.uint16)
            lib.n2rt_memcpy_d2h(a.ctypes.data, int(buf.ptr), m * 2)
            lib.n2rt_memcpy_d2h(b.ctypes.data, w + r0 * cols * 2, m * 2)
            fa, fb = f32(a).astype(np.float64), f32(b).astype(np.float64)
            e, t = float(((fa - fb) ** 2).sum()), float((fb ** 2).sum())
            tot_e += e; tot_w += t
            rel = (e / max(t, 1e-30)) ** 0.5
            if rel > worst[1]:
                worst = (name, rel)
    if worst[1] > 0.02:
        raise SystemExit(f"[n2int8] INT8 コピーが元の重みと合いません ({worst})。中止します。")
    freed = 0
    table = {}
    for j, (w, (rows, cols, name)) in enumerate(want.items()):
        fake = FAKE_BASE + (j << 32)
        kind = "head" if name == "head" else name.split(".")[1]
        table[fake] = (kind, *copies[w], rows, cols)
        if name == "head":
            continue
        _set(weights.layers[int(name[1:].split(".")[0])], kind, fake)
        by_ptr[w].free()
        freed += rows * cols * 2
    head_fake = next(f for f, t in table.items() if t[0] == "head")

    class _HeadRef:
        ptr = head_fake
        nbytes = hr * 2304 * 2

        def free(self):
            pass

    STATE.update(on=True, gpu=gpu, table=table, scratch=scratch, tag={}, head_real=head, head_fake=head_fake,
                 rel=(tot_e / max(tot_w, 1e-30)) ** 0.5, worst=worst, freed=freed, n=n)
    weights.head_w = _HeadRef()
    if os.environ.get("N2_INT8_BORROW") == "1":
        q, sc = table[head_fake][1:3]
        STATE["borrow"] = _Borrow(lib, crt, q, sc - q + hr * 36, STATE["raw_alloc"])
    free_head()
    print(f"[n2int8] INT8 {n} 個、BF16 を {STATE['freed'] / 2**20:,.0f} MiB 解放。"
          f"元の重みとの相対誤差 {STATE['rel']:.2e} (最大 {worst[1]:.2e} {worst[0]})", file=sys.stderr, flush=True)


class _Borrow:
    """実験用 (N2_INT8_BORROW=1 のときだけ。既定は無効で、まだ動作確認していない)。

    長いプリフィルの間だけ、lm_head の INT8 (446 MiB) の場所を過去の KV の読み出しバッファに使う。

    lm_head はデコードと最後の 1 位置でしか使わない。中身は固定ホストメモリに 1 部持っておき、
    使う直前に、上書きした範囲だけを戻す (PCIe で最大 約 20 ms)。
    入りきらない分は、プリフィル 1 回につき 1 度だけ確保する予備バッファに置く。
    """

    def __init__(self, lib, crt, base: int, size: int, raw):
        self.lib, self.base, self.size = lib, base, size
        self.malloc, self.free_ = raw
        self.host = crt.PinnedHostBuffer(lib, size)
        lib.n2rt_sync()
        lib.n2rt_memcpy_d2h(int(self.host.ptr), base, size)
        self.live: dict[int, int] = {}      # 貸し出し中: 番地 → 大きさ
        self.dirty = 0                      # 上書きした末尾の位置
        self.spare = (0, 0)                 # 予備バッファ (番地, 大きさ)
        self.total = 0                      # このプリフィルが終わったときのトークン数
        self.active = False

    def alloc(self, n: int):
        top = max((p - self.base + z for p, z in self.live.items() if self.base <= p < self.base + self.size), default=0)
        top = (top + 0xFFFF) & ~0xFFFF
        if top + n <= self.size:
            p = self.base + top
            self.dirty = max(self.dirty, top + n)
        else:
            if self.spare[0] in self.live:
                return None
            if self.spare[1] < n:
                self.drop_spare()
                want = max(n, min(131072, self.total) * 2048)
                q = self.malloc(want)
                if not q:
                    return None
                self.spare = (int(q), want)
            p = self.spare[0]
        self.live[p] = n
        return p

    def drop_spare(self):
        if self.spare[0]:
            self.free_(self.spare[0])
            self.spare = (0, 0)

    def restore(self):
        if self.live:
            raise RuntimeError("[n2int8] 読み出しバッファが返されないまま lm_head が必要になりました")
        if self.dirty:
            self.lib.n2rt_sync()
            self.lib.n2rt_memcpy_h2d(self.base, int(self.host.ptr), self.dirty)
            self.lib.n2rt_sync()
            self.dirty = 0


def _install_borrow(lib, crt) -> None:
    """プリフィルの確保と解放を横取りして、読み出しバッファだけを _Borrow に回す。"""
    malloc, free_ = lib.n2rt_malloc, lib.n2rt_free
    val = lambda x: int(getattr(x, "value", x) or 0)
    depth = {"block": 0, "scratch": 0}

    def n2rt_malloc(n, *a):
        b = STATE.get("borrow")
        n_ = val(n)
        # 読み出しバッファ = ブロックの処理中に確保される、トークン数 × 2,048 バイトの領域
        if b and b.active and depth["block"] and not depth["scratch"] and n_ >= 64 << 20 and n_ % (2048 * 64) == 0:
            p = b.alloc(n_)
            if p:
                return p
        return malloc(n, *a)

    def n2rt_free(p, *a):
        b = STATE.get("borrow")
        if b and b.live.pop(val(p), None) is not None:
            return 0
        return free_(p, *a)

    lib.n2rt_malloc, lib.n2rt_free = n2rt_malloc, n2rt_free
    STATE["raw_alloc"] = (malloc, free_)

    def nest(cls, name, key):
        f = getattr(cls, name)

        def w(self, *a, **k):
            depth[key] += 1
            try:
                return f(self, *a, **k)
            finally:
                depth[key] -= 1
        setattr(cls, name, w)

    nest(crt.NativePrefillRunner, "_run_layer", "block")
    if hasattr(crt.NativePrefillRunner, "forward_group"):
        nest(crt.NativePrefillRunner, "forward_group", "block")
    nest(crt.NativePrefillRunner, "_get_scratch", "scratch")
    nest(crt._PrefillScratch, "ensure_moe_ws", "scratch")

    from fermion._neutrino2._gpu import backend

    prefill = backend.GpuNativeEngine.prefill_tokens

    def prefill_tokens(self, ids, need_logits=True):
        b = STATE.get("borrow")
        if not b:
            return prefill(self, ids, need_logits=need_logits)
        b.total = int(self.get_pos()) + len(ids)
        b.active = True
        try:
            return prefill(self, ids, need_logits=need_logits)
        finally:
            b.active = False
            b.live.clear()
            b.restore()
            b.drop_spare()

    backend.GpuNativeEngine.prefill_tokens = prefill_tokens


def free_head():
    h = STATE.pop("head_real", None)
    if h is not None:
        STATE["freed"] += h.nbytes
        h.free()


def install() -> None:
    """fermion のエンジンを作る前に呼ぶ。"""
    from fermion._neutrino2._gpu import _cuda_rt as crt

    if STATE.get("installed"):
        return
    STATE["installed"] = True
    lib = crt.load_lib()
    gemm = lib.n2rt_gemm_bf16
    val = lambda x: int(getattr(x, "value", x) or 0)

    def gemm_bf16(cub, op, m, n, k, x, w, out, flag=0):
        ent = STATE["table"].get(val(w)) if STATE["on"] else None
        if ent is None:
            return gemm(cub, op, m, n, k, x, w, out, flag)
        kind, q, s, rows, cols = ent
        g = STATE["gpu"]
        if kind != "head":
            buf = int(STATE["scratch"][kind].ptr)
            if STATE["tag"].get(buf) != val(w):
                g.dq(q, s, buf, rows * cols)
                STATE["tag"][buf] = val(w)
            return gemm(cub, op, m, n, k, x, buf, out, flag)
        # lm_head: 最後の 1 位置だけなので、3,072 行ずつ展開して掛ける
        if int(m) != 1:
            raise RuntimeError("[n2int8] lm_head の複数行プリフィルには対応していません")
        if STATE.get("borrow"):
            STATE["borrow"].restore()
        buf = int(STATE["scratch"]["q_proj"].ptr)
        STATE["tag"].clear()
        if "head_out" not in STATE:   # 出力の要素が 2 バイトか 4 バイトかを一度だけ確かめる
            t = int(STATE["scratch"]["k_proj"].ptr)
            g.dq(q, s, buf, 3072 * cols)
            lib.n2rt_memset(t, 0, 4096)
            gemm(cub, op, 1, 1024, k, x, buf, t, flag)
            lib.n2rt_sync()
            chk = np.zeros(4096, np.uint8)
            lib.n2rt_memcpy_d2h(chk.ctypes.data, t, 4096)
            STATE["head_out"] = 4 if chk[2048:].any() else 2
        r = 0
        for r0 in range(0, rows, 3072):
            c = min(3072, rows - r0)
            g.dq(q + r0 * cols, s + r0 * cols // 64, buf, c * cols)
            r |= gemm(cub, op, 1, c, k, x, buf, val(out) + r0 * STATE["head_out"], flag)
        return r

    lib.n2rt_gemm_bf16 = gemm_bf16

    if os.environ.get("N2_INT8_BORROW") == "1":
        _install_borrow(lib, crt)
    orig = crt.StreamingWeights.stream_upload_moe_layers

    def keep_handle(create):
        def f(*a):
            h = create(*a)
            STATE["handle"] = val(h)
            return h
        return f

    # KV の種類によって使われる関数が違う (圧縮 KV は _kv、BF16 はそれ以外)
    for name in ("n2_create_engine_kv", "n2_create_engine_ex", "n2_create_engine"):
        if hasattr(lib, name):
            setattr(lib, name, keep_handle(getattr(lib, name)))

    def upload(self, *a, **kw):
        _convert(self, STATE["handle"], lib)
        return orig(self, *a, **kw)

    crt.StreamingWeights.stream_upload_moe_layers = upload
