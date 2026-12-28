"""射影と lm_head を 4 / 5 ビットの符号だけで VRAM に置く読み込み方 (INT8 のコピーは作らない)。n2int8 の代わりに使う。

    from . import no8; no8.install()      # エンジンを作る前に 1 回。n2int8.install は呼ばない

  1. 読み込みの途中で符号を控え (w4)、エキスパートを読む前に VRAM へ置く
  2. 数個の行列を展開して元の BF16 と照合してから、BF16 (射影と lm_head) を解放する
  3. 標準のプリフィルが行列を要求したときだけ、小さな作業領域へ BF16 に戻して渡す。lm_head は自作のカーネルで計算する
標準のデコードと検証は重みを直接読むので動かない。呼ばれたら、壊れる前に理由つきのエラーにする (fastdec.install が自作の物に替える)。
"""
from __future__ import annotations
import ctypes as C, os, sys
import numpy as np
from . import w4
from .dk import I, U, Seg, compile_file, setup

STATE = {"on": False, "table": {}}
FAKE = 0x7D0000000000
BLOCK = ("n2_step_decode", "n2_step_decode_greedy", "n2_multi_step", "n2_verify", "n2_verify_batch", "n2_verify_tree", "n2_prefill_b1", "n2_bench_decode_steps")
val = lambda x: int(getattr(x, "value", x) or 0)
_get = lambda o, k: o[k] if isinstance(o, dict) else getattr(o, k)
def _set(o, k, v): o.__setitem__(k, v) if isinstance(o, dict) else setattr(o, k, v)

class DqA(C.Structure): _fields_ = [(n, U) for n in ("q", "hi", "sc", "A", "B", "cb", "sg", "Q", "out")] + [(n, I) for n in ("rows", "cols", "gs", "bn", "k")]

class Weights:
    """4 / 5 ビットの重みと、それを使う小さなカーネル。dstep.DStep(share=これ) にそのまま渡せる。"""
    def __init__(self, lib, crt):
        from .tk import Cu
        self.lib, self.cu = lib, Cu(lib); setup(self.cu.d); self.P, self.H = w4.upload(lib), w4.upload_head(lib); m = self.cu.module(compile_file("dq4.cu")); self.f, self.r, self.b = (self.cu.fn(m, n) for n in ("dq4", "hrot", "f2b")); self.hf = None
        self.big, self.small, self.tmp = crt.CudaBuffer(lib, 3072 * 2304 * 2), crt.CudaBuffer(lib, 1024 * 2304 * 2), crt.CudaBuffer(lib, 8192 + 200192 * 4); self.tag = {}
    def _ctx(self): self.cu.d.cuCtxSetCurrent(self.cu.ctx)
    def dense(self, li, k):
        """行列を BF16 [行][列] に展開した番地。大小 1 枚ずつの作業領域を使い回す。"""
        b = int((self.small if k in ("k_proj", "v_proj", "rpb_proj") else self.big).ptr)
        if self.tag.get(b) != (li, k):
            self._ctx(); p = self.P[li, k]; o = k == "o_proj"; s, Q = self.P.rot[li, "o_in" if o else "attn_in"]
            self.f(p.rows, 256, [DqA(p.q, p.hi, p.sc, p.A, p.B, self.P.cb[p.bits], s, Q, b, p.rows, p.cols, p.gsize, 1024 if o else 256, 3 if o else 9)]); self.tag[b] = (li, k)
        return b
    def head(self, x, out):
        """標準の n2rt_gemm_bf16 と同じ、30 tanh を掛ける前の logits BF16 [200058] = lm_head (x BF16 [2304])。"""
        from . import dstep as D
        self._ctx(); H, u = self.H, int(self.tmp.ptr); best = u + 7168
        if self.hf is None:
            mod = self.cu.module(compile_file("head1.cu", ["RAW"])); self.hf = {n: self.cu.fn(mod, n) for n in ("headt", "head3", "head4")}
        self.r(1, 256, [U(x), U(H.sg), U(H.Q), U(u)])
        for a in D.head_args(H, u, u + 8192, best, 1): self.hf[a[0]](*a[1:])
        self.b(64, 256, [U(u + 8192), U(out), I(200058)])

def _guard(lib, name):
    f = getattr(lib, name)
    def g(*a): raise RuntimeError(f"[no8] {name} は INT8 のコピーを使うため、この構成では動きません (fastdec が入っていないか、対象外の呼び出し)")
    g.orig = f; setattr(lib, name, g)

def _convert(weights, lib, crt):
    lib.n2rt_sync(); W = STATE["w"] = Weights(lib, crt); by = {int(b.ptr): b for b in weights._bufs}; worst = (0.0, ""); f32 = lambda a: (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64); n = 0
    d2h = lambda p, m: (lambda a: (lib.n2rt_memcpy_d2h(a.ctypes.data, int(p), a.nbytes), a)[1])(np.empty(m, np.uint16))
    for li in (0, 11, 23):                                           # 照合
        for k in w4.KINDS:
            p = W.P[li, k]; m = p.rows * p.cols; b = W.dense(li, k); lib.n2rt_sync(); x, y = f32(d2h(b, m)), f32(d2h(_get(weights.layers[li], k), m)); worst = max(worst, (float(np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())), f"L{li}.{k}"))
    if not worst[0] < 5e-3: raise SystemExit(f"[no8] 4 ビットの重みが元の BF16 と合いません {worst}。中止します。")
    for i, l in enumerate(weights.layers):
        for k in w4.KINDS: b = by[int(_get(l, k))]; f = FAKE + (len(STATE["table"]) << 32); STATE["table"][f] = (i, k); _set(l, k, f); n += W.P[i, k].rows * W.P[i, k].cols * 2; b.free()
    h = weights.head_w; f = FAKE + (len(STATE["table"]) << 32); STATE["table"][f] = "head"; hb = h.nbytes; h.free(); n += hb
    weights.head_w = type("HeadRef", (), dict(ptr=f, nbytes=hb, free=lambda self: None))()
    STATE["on"] = True; print(f"[no8] 射影と lm_head を 4 ビットで {(W.P.size + W.H.size) / 2**20:.0f} MiB、BF16 を {n / 2**20:,.0f} MiB 解放。元の重みとの相対誤差 最大 {worst[0]:.2e} ({worst[1]})", file=sys.stderr, flush=True)

def install():
    from fermion._neutrino2._gpu import _cuda_rt as crt
    if STATE.get("installed"): return
    lib = crt.load_lib(); [getattr(lib, n) for n in ("n2rt_gemm_bf16", "n2_build_dec_copies", "n2_capture_graph")]; from . import dstep, fkv, graph    # 使う物がそろっているかを先に見る
    w4.capture(); w4.capture_head(); STATE["installed"] = True; gemm = lib.n2rt_gemm_bf16; up = crt.StreamingWeights.stream_upload_moe_layers
    def gemm_bf16(cub, op, m, n, k, x, w, out, flag=0):
        t = STATE["table"].get(val(w)) if STATE["on"] else None
        if t is None: return gemm(cub, op, m, n, k, x, w, out, flag)
        W = STATE["w"]
        if t == "head":
            if int(m) != 1: raise RuntimeError("[no8] lm_head は 1 行だけに対応")
            W.head(val(x), val(out)); return 0
        return gemm(cub, op, m, n, k, x, W.dense(*t), out, flag)
    lib.n2rt_gemm_bf16 = gemm_bf16; lib.n2_build_dec_copies = lib.n2_capture_graph = lambda *a: 0    # 標準のデコードの準備。使わないので作らない
    for n in BLOCK:
        if hasattr(lib, n): _guard(lib, n)
    def upload(self, *a, **k): _convert(self, lib, crt); return up(self, *a, **k)
    crt.StreamingWeights.stream_upload_moe_layers = upload
