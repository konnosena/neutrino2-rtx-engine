"""使う GPU を決める。n2serve が CUDA に触れる前に choose() を呼ぶ (決めた番号は CUDA_VISIBLE_DEVICES に入る)。

NVML で読むだけなので、選ばない GPU の上では何も動かない。決め方:
  1. CUDA_VISIBLE_DEVICES を手で決めてあれば、何もしない
  2. 自作のカーネルがある世代 (GeForce RTX 50 / 40 / 30) で、24 SM 以上の GPU だけを候補にする。RTX 3050 (20 SM) は自動では選ばない
  3. その中で、VRAM の空きが足りるもの、SM の多いもの、画面につながっていないもの、空きの多いもの、番号の小さいものの順
  4. 空きの足りる GPU がなければ、いちばん良い候補を選び、何が足りないかを 1 行出す (起動を止めるかどうかは n2plan が決める)
"""
from __future__ import annotations
import ctypes as C, os, sys

CC, MIN_SM = {(12, 0), (8, 9), (8, 6)}, 24
NEED_MIB = 6800                  # 構成 full、128K で GPU に要る量 (実測 6,950 MiB)


def gpus():
    """NVML で見える GPU。番号は PCI バスの順 (CUDA_DEVICE_ORDER=PCI_BUS_ID と同じ)。"""
    d = C.WinDLL("nvml.dll")
    def ck(r, w):
        if r: raise RuntimeError(f"NVML {w}: {r}")
    class Mem(C.Structure): _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]
    ck(d.nvmlInit_v2(), "init"); out = []
    try:
        n = C.c_uint(); ck(d.nvmlDeviceGetCount_v2(C.byref(n)), "count")
        for i in range(n.value):
            h, m, a, b, k, s, t = C.c_void_p(), Mem(), C.c_int(), C.c_int(), C.c_uint(), C.c_int(), C.create_string_buffer(96)
            ck(d.nvmlDeviceGetHandleByIndex_v2(i, C.byref(h)), "handle"); ck(d.nvmlDeviceGetName(h, t, 96), "name"); ck(d.nvmlDeviceGetMemoryInfo(h, C.byref(m)), "memory")
            ck(d.nvmlDeviceGetCudaComputeCapability(h, C.byref(a), C.byref(b)), "cc"); ck(d.nvmlDeviceGetNumGpuCores(h, C.byref(k)), "cores"); r = d.nvmlDeviceGetDisplayActive(h, C.byref(s))
            out.append(dict(i=i, name=t.value.decode(errors="replace").replace("NVIDIA ", ""), cc=(a.value, b.value), sm=k.value // 128, free=m.free >> 20, total=m.total >> 20, display=bool(s.value) or r != 0))      # 画面かどうか分からなければ、画面とみなす
    finally: d.nvmlShutdown()
    return out


def pick(G, need=NEED_MIB):
    """(選んだ GPU か None, 理由)。G は gpus() の形。"""
    ok = [g for g in G if g["cc"] in CC and g["sm"] >= MIN_SM]
    if not ok: return None, "自動で選べる GPU がない (RTX 30 / 40 / 50 シリーズで 24 SM 以上のもの)。使うなら CUDA_VISIBLE_DEVICES で番号を決める"
    g = min(ok, key=lambda g: (g["free"] < need, -g["sm"], g["display"], -g["free"], g["i"])); t = f"{g['name']} (番号 {g['i']}、{g['sm']} SM、空き {g['free']:,} MiB)"
    return g, t + (f"。VRAM の空きが足りないかもしれない (要る量 約 {need:,} MiB)" if g["free"] < need else "")


def choose(need=NEED_MIB):
    """CUDA_VISIBLE_DEVICES が空のときだけ決める。候補がなければ起動を止める。一覧を読めないときは何も変えない (n2serve の既定の番号 0 になる)。"""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if os.environ.get("CUDA_VISIBLE_DEVICES"): return None
    try: G = gpus()
    except Exception as exc: print(f"[n2gpu] GPU の一覧を読めないので、番号 0 を使います: {exc!r}", file=sys.stderr, flush=True); return None
    g, t = pick(G, need)
    if g is None: raise SystemExit("[n2gpu] " + t)
    print("[n2gpu] 使う GPU: " + t, file=sys.stderr, flush=True); os.environ["CUDA_VISIBLE_DEVICES"] = str(g["i"]); return g


if __name__ == "__main__":
    G = gpus(); [print(g) for g in G]; print("→", pick(G)[1])
    f = lambda i, n, cc, sm, free, disp: dict(i=i, name=n, cc=cc, sm=sm, free=free, total=free, display=disp); T = [
        ("この PC で 5060 Ti が使用中、3050 が空き", [f(0, "5060 Ti", (12, 0), 36, 1000, False), f(1, "3050", (8, 6), 20, 8000, True)], 0), ("3050 だけ", [f(0, "3050", (8, 6), 20, 8000, True)], None),
        ("この PC で番号が逆", [f(0, "3050", (8, 6), 20, 8000, True), f(1, "5060 Ti", (12, 0), 36, 8000, False)], 1), ("画面の 4090 だけ", [f(0, "4090", (8, 9), 128, 22000, True)], 0),
        ("画面の 5090 と、画面のない 5070", [f(0, "5090", (12, 0), 170, 30000, True), f(1, "5070", (12, 0), 46, 12000, False)], 0), ("同じ 5080 が 2 枚", [f(0, "5080", (12, 0), 84, 15000, True), f(1, "5080", (12, 0), 84, 14000, False)], 1), ("画面のない 2 枚、大きい方が使用中", [f(0, "4090", (8, 9), 128, 2000, False), f(1, "3080", (8, 6), 68, 10000, False)], 1),
        ("対象外の世代だけ", [f(0, "2080", (7, 5), 46, 8000, False)], None)]
    for n, G, w in T: g, t = pick(G); r = g["i"] if g else None; print("ok" if r == w else "違う", n, "→", t)
