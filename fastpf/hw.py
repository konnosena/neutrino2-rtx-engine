"""使っている GPU に合わせて、起動の格子 (SM の数) とブロックの長さを決める。数値は差し込むときにドライバーから 1 回だけ読む。

  g = gpu()        使っている GPU (現在のコンテキスト)。g.name / cc / real_sm / sm (起動の格子に使う数)
  g.why()          fastpf のカーネルが動かない GPU なら理由、動くなら None
  g.block(need, free, base)   ブロックの長さ。need(S) = 要る VRAM、free = 空き (バイト)

環境変数 (どれも省略できる): N2_FASTPF_SM = SM の数、N2_FASTPF_BLOCK = ブロックの長さ (64 の倍数、32,768 まで)。
SM の数は速さだけに効く。どの値でも計算結果は全ビット同じ。
"""
from __future__ import annotations
import ctypes as C, os

ARCHS = {(12, 0): "sm_120", (8, 9): "sm_89", (8, 6): "sm_86"}      # カーネルのある世代: GeForce RTX 50 / 40 / 30 シリーズ
BASE_SM, BASE = 36, 8192                    # RTX 5060 Ti で測って決めた長さ
SMALL_L2 = {(8, 6)}      # L2 が 2-6 MB の世代。RTX 3050 (2 MB) では、エキスパートの 1 トークンあたりの時間が 2,048 より長くしても縮まない (実測)
AUTO, S_MAX = 16384, 32768                  # 自動で選ぶ上限 (答えの揺れが標準と同じくらいに収まる長さ) / 手で決めるときの上限 (moe.cu の XC)
MARGIN, SLACK = 512 << 20, 4 << 20      # 残す VRAM: 基準より長くするとき / 基準の長さのとき


class Gpu:
    def __init__(s, d=None):
        d = d or C.WinDLL("nvcuda.dll"); dev = C.c_int()
        if d.cuCtxGetDevice(C.byref(dev)):      # コンテキストがまだ無い: 見えている最初の GPU (エンジンと同じ)
            for r in (d.cuInit(0), d.cuDeviceGet(C.byref(dev), 0)):
                if r: raise RuntimeError(f"CUDA ドライバー API エラー {r}")
        def attr(i):
            v = C.c_int(); r = d.cuDeviceGetAttribute(C.byref(v), i, dev)
            if r: raise RuntimeError(f"cuDeviceGetAttribute({i}): {r}")
            return v.value
        n = C.create_string_buffer(128); d.cuDeviceGetName(n, 128, dev); s.d, s.name = d, n.value.decode(errors="replace").replace("NVIDIA ", "")
        s.cc, s.real_sm = (attr(75), attr(76)), attr(16); v = int(os.environ.get("N2_FASTPF_SM") or 0)
        if not 0 <= v <= 1024: raise ValueError(f"N2_FASTPF_SM={v}")
        s.sm = v or s.real_sm

    def why(s): return None if s.cc in ARCHS else f"{s.name} (sm_{s.cc[0]}{s.cc[1]}) 用のカーネルが無い (対象は GeForce RTX 30 / 40 / 50 シリーズ)"

    def free(s):
        f, t = C.c_size_t(), C.c_size_t(); r = s.d.cuMemGetInfo_v2(C.byref(f), C.byref(t))
        if r: raise RuntimeError(f"cuMemGetInfo {r}")
        return f.value

    def block(s, need, free, base=BASE):
        """base の長さから始めて、SM が多く (1 つあたりの仕事を 36 SM のときと同じくらいにする)、VRAM も余る間は 2 倍にする。
        L2 が小さい世代 (SMALL_L2) では base より長くしない。ほかの世代では L2 を見ない: 射影は 1,024 行ずつ全部の重みと掛けるので、L2 に要る量はブロックの長さによらない
        (32 MB の RTX 5060 Ti で、x だけで 38 MB になる 16,384 にしても射影は遅くならない。実測)。
        base も載らないときは、載る長さまで半分にする (1,024 まで)。Windows では、載らない分も確保はできてしまい、RAM との入れ替えで何倍も遅くなるので、確保の失敗は当てにできない。"""
        S = base
        while S > 1024 and need(S) + SLACK > free: S //= 2
        if S < base: return S
        top = base if s.cc in SMALL_L2 else AUTO
        while S < top and s.sm * BASE >= 1.42 * BASE_SM * S and need(2 * S) + MARGIN <= free: S *= 2
        return S


def gpu(): return Gpu()
