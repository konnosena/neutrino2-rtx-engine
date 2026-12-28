"""デコード用カーネルのコンパイルと起動 (fastpf/tk.py と同じ作り)。"""
import ctypes as C, hashlib, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
U, F, I = C.c_uint64, C.c_float, C.c_int
USED = set()                 # 使った cubin の名前 (固める版に入れる物を決めるため)

# 動くカード: 世代 → (コンパイルの対象, 静的な共有変数が始まる番地としてあり得る値)。番地は moe5.cu が命令に埋める。
# sm_120 と sm_86 は実機で確かめた値。sm_89 は実機で未確認なので、どちらでも動くように両方のカーネルを用意してある
CARDS = {(12, 0): ("sm_120", (1024,)), (8, 9): ("sm_89", (0, 1024)), (8, 6): ("sm_86", (0,))}
ARCH, SM, SB, SB_OK = "sm_120", 36, None, (1024,)      # setup() と check() がドライバーから決める。SM は起動の分け方だけに使う (答えの正しさには関係しない)
class Unsupported(RuntimeError): pass                  # このカードでは使わない (理由を言って標準のデコードに戻る)

def _card(d, dev):
    global ARCH, SM, SB_OK
    v, n = C.c_int(), C.create_string_buffer(128)
    def at(i):
        r = d.cuDeviceGetAttribute(C.byref(v), i, dev)
        if r: raise Unsupported(f"GPU の情報を読めません (cuDeviceGetAttribute {i}: {r})")
        return v.value
    d.cuDeviceGetName(n, 128, dev); cc = (at(75), at(76)); sm = at(16)
    if cc not in CARDS: raise Unsupported(f"{n.value.decode(errors='replace')} (sm_{cc[0]}{cc[1]}) 用のカーネルがありません。対象は GeForce RTX 50 / 40 / 30 シリーズ (sm_120、sm_89、sm_86) です")
    ARCH, SB_OK = CARDS[cc]; ARCH = os.environ.get("N2_FASTDEC_ARCH") or ARCH; SM = int(os.environ.get("N2_FASTDEC_SM") or sm); return ARCH, SM
def setup(d):
    """カードの世代と SM の数を、いまのコンテキストの GPU から読む。d: ドライバー API。N2_FASTDEC_SM と N2_FASTDEC_ARCH (例 sm_86) で上書きできる (試験用)。"""
    dev = C.c_int()
    if d.cuCtxGetDevice(C.byref(dev)): raise RuntimeError("cuCtxGetDevice")
    return _card(d, dev)
def sb_ok(v):
    """調べた番地が、このカードであり得る値かを確かめる。違えば、間違った番地のカーネルを起動する前に止める。"""
    if v not in SB_OK or SB not in (None, v): raise Unsupported(f"共有変数の番地が想定と違います ({v:#x}。想定 {SB_OK if SB is None else SB})")
    return v

def _key(fn, defs):
    src = (HERE / fn).read_text(encoding="utf-8")
    for inc in HERE.glob("*.cuh"): src = src.replace(f'#include "{inc.name}"', inc.read_text(encoding="utf-8").replace("#pragma once", ""))
    opts = [f"--gpu-architecture={ARCH}", "--std=c++17", "-default-device", "-ftz=true", "-w", *[f"-D{d}" for d in defs]]
    return src, opts, HERE / "build" / f"{Path(fn).stem}_{hashlib.sha256((chr(10).join(opts) + src).encode()).hexdigest()[:16]}.cubin"
def sb_def(sb):
    """trellis5.cuh の決め打ち (sm_120 は 1024、ほかは 0) と違うときだけ、番地を渡す (同じなら定義を足さず、sm_120 の cubin の名前を変えない)。"""
    return {} if sb == (1024 if ARCH == "sm_120" else 0) else {"SB": sb}
def defaults(sb):
    """既定の構成が使うカーネルの一覧 [(ファイル, 定義)]。"""
    return [(f, tuple(x.replace("SB=?", f"SB={sb}") for x in k if x != "SB=*") + tuple(f"{a}={b}" for a, b in sb_def(sb).items() if "SB=*" in k)) for f, k in json.loads((HERE / "kernels.json").read_text(encoding="utf-8"))]

def check(dev=0):
    """モデルを読み込む前に、このカードで動くかを確かめる。だめなら理由つきの Unsupported。GPU には何も残さない (自分のコンテキストを作って、最後に消す)。
    世代 → 静的な共有変数の番地 (カーネルを 1 本走らせて実際に調べる) → 既定のカーネルが全部あるか (無ければここで作る。NVRTC が要る)。"""
    global SB
    SB = None; d = C.WinDLL("nvcuda.dll"); P = C.c_void_p
    def ck(r, what):
        if r: raise Unsupported(f"{what}に失敗しました (CUDA {r})")
    ck(d.cuInit(0), "GPU の初期化"); h = C.c_int(); ck(d.cuDeviceGet(C.byref(h), dev), "GPU の選択"); _card(d, h)
    ctx, m, f, p, o = P(), P(), P(), U(), np.full(1, 0xFFFFFFFF, np.uint32); d.cuCtxCreate_v2.argtypes = [C.POINTER(P), C.c_uint, C.c_int]; d.cuCtxDestroy_v2.argtypes = [P]
    d.cuModuleLoadData.argtypes = [C.POINTER(P), C.c_char_p]; d.cuModuleGetFunction.argtypes = [C.POINTER(P), P, C.c_char_p]; d.cuMemAlloc_v2.argtypes = [C.POINTER(U), C.c_size_t]; d.cuMemcpyHtoD_v2.argtypes = [U, P, C.c_size_t]; d.cuMemcpyDtoH_v2.argtypes = [P, U, C.c_size_t]
    d.cuLaunchKernel.argtypes = [P] + [C.c_uint] * 7 + [P, P, P]; code = _get("host1.cu"); ck(d.cuCtxCreate_v2(C.byref(ctx), 0, h), "コンテキストの作成")
    try:
        ck(d.cuModuleLoadData(C.byref(m), code), "カーネルの読み込み"); ck(d.cuModuleGetFunction(C.byref(f), m, b"sbase"), "カーネルの読み込み"); ck(d.cuMemAlloc_v2(C.byref(p), 256), "メモリーの確保")
        ck(d.cuMemcpyHtoD_v2(p, o.ctypes.data, 4), "転送")                    # 先に印を書く。カーネルが何も書かなかったときに、0 と見間違えないため
        ck(d.cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, None, (P * 1)(C.cast(C.byref(p), P)), None), "カーネルの起動"); ck(d.cuCtxSynchronize(), "カーネルの実行"); ck(d.cuMemcpyDtoH_v2(o.ctypes.data, p, 4), "転送")
    finally: d.cuCtxDestroy_v2(ctx)
    SB = sb_ok(int(o[0])); [_get(*x) for x in defaults(SB)]
def _get(fn, defs=()):
    try: return compile_file(fn, defs)
    except Exception as x: raise Unsupported(f"{ARCH} 用のカーネル {fn} {' '.join(defs)} が build にありません。NVRTC で作ることもできませんでした: {x!r:.300}") from x

def compile_file(fn, defs=()):
    """cubin を返す。build/ に無ければ NVRTC で作って置く。名前はソースとオプションのハッシュ。"""
    src, opts, out = _key(fn, defs)
    USED.add(out.name)
    if out.exists(): return out.read_bytes()
    import nvidia
    dll = next(p for d in nvidia.__path__ for p in Path(d, "cuda_nvrtc", "bin").glob("nvrtc64_*_0.dll")); os.add_dll_directory(str(dll.parent))
    for b in dll.parent.glob("nvrtc-builtins*.dll"): C.WinDLL(str(b))
    rt = C.WinDLL(str(dll)); prog = C.c_void_p()
    if rt.nvrtcCreateProgram(C.byref(prog), src.encode(), fn.encode(), 0, None, None): raise RuntimeError("nvrtcCreateProgram")
    rc = rt.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*[x.encode() for x in opts]))
    n = C.c_size_t(); rt.nvrtcGetProgramLogSize(prog, C.byref(n)); log = C.create_string_buffer(max(n.value, 1)); rt.nvrtcGetProgramLog(prog, log)
    if rc: raise RuntimeError(log.value.decode(errors="replace")[:6000])
    if log.value.strip(): print(log.value.decode(errors="replace")[:1500], file=sys.stderr)
    rt.nvrtcGetCUBINSize(prog, C.byref(n)); b = C.create_string_buffer(n.value); rt.nvrtcGetCUBIN(prog, b)
    out.parent.mkdir(exist_ok=True); out.write_bytes(b.raw); return b.raw

def regs(cub):
    """cubin の中のカーネルごとのレジスター数 (.nv.info の EIATTR_REGCOUNT)。"""
    import struct
    o, n, ns, x = *struct.unpack_from("<Q", cub, 40), *struct.unpack_from("<HHH", cub, 58); S = [struct.unpack_from("<IIQQQQIIQQ", cub, o + i * n) for i in range(ns)]; z = lambda b, i: cub[S[b][4] + i:cub.index(b"\0", S[b][4] + i)].decode()
    nm = {z(x, s[0]): s for s in S}; sy = nm[".symtab"]; R = {}; p, e = nm[".nv.info"][4], nm[".nv.info"][4] + nm[".nv.info"][5]
    while p < e:
        f, a, m = struct.unpack_from("<BBH", cub, p); p += 4
        if f == 4:
            if a in (0x2f, 0x11):
                k, c = struct.unpack_from("<II", cub, p); k = z(sy[6], struct.unpack_from("<I", cub, sy[4] + k * 24)[0])
                if a == 0x2f: R[k] = c
                elif c: R[k + " スタック"] = c
            p += m
    return R

class Seg(C.Structure):
    _fields_ = [(n, U) for n in ("q", "hi", "sc", "A", "u", "out")] + [(n, I) for n in ("rows", "cols", "bits", "ldu", "ldo", "pad")]
class GemvA(C.Structure): _fields_ = [("s", Seg * 8), ("S", I), ("nb", I), ("blk", C.c_uint16 * 64)]
LDU = 3136

def gemv_args(segs, S, per=256):
    """per: 1 CTA の行数 (スレッド数はその 2 倍)。"""
    a = GemvA(S=S); n = 0
    for i, s in enumerate(segs):
        a.s[i] = s
        for r in range(0, s.rows, per): a.blk[n] = i << 12 | r // 16; n += 1
    a.nb = n; return a, n * ((S + 7) // 8), 4096 + 8 * LDU * 2

class GemvB(C.Structure): _fields_ = [("s", Seg * 8), ("S", I), ("nb", I), ("blk", C.c_uint16 * 160)]
def gemv1_args(segs, S, per=128):
    """gemv1.cu 用。per: 1 CTA の行数 (スレッド数はその 4 倍)。"""
    a = GemvB(S=S); b = []
    for i, s in enumerate(segs): a.s[i] = s; b += [i << 12 | r // 16 for r in range(0, s.rows, per)]
    a.nb = len(b); a.blk[:len(b)] = b; return a, len(b) * ((S + 7) // 8), 4096 + 8192 + min(S, 8) * LDU * 2
