"""VRAM の空きに合わせて文脈の長さを決め、VRAM からあふれたまま黙って動かない (あふれると RAM と入れ替えながら動き、98 MiB でもプリフィルが 6,000 → 2,400 tok/s になった)。

  choose(...)   読み込みの前 (n2serve)。ほかのプログラムの分を引いた空き (NVML) に載る、いちばん長い文脈を選ぶ
  check()       読み込みの後 (n2plan.after_load の最後)。あふれていれば、理由を出して起動を止める。N2P_FORCE=1 なら 1 行出して続ける
  watch()       動いている間。ほかのプログラムが後から VRAM を使ってあふれたら 1 行出す

CUDA の言う空きは OS の予算の残りで、実際に使える量より約 750 MiB 少ない (RTX 5060 Ti) ので、ここでは使わない。
あふれた量 = OS が数えるこのプロセスの使用量 (DXGI。追い出された分も入る) - 実際に VRAM にある量 (性能カウンターの専用メモリー)。
"""
from __future__ import annotations
import ctypes as C, os, sys, threading, time, uuid

STEPS = (131072, 98304, 65536, 32768)
KV = {"vram": "fkv5", "full": "fkv5", "copy": "4bit"}      # 下の表を測ったときの KV
# 構成 → (文脈によらない分、文脈 32,768 トークンあたり) MiB。RTX 5060 Ti で、ブロック 1,024、文脈の 95 % の文章を読んでいる間の最大から。
# 空きがもっとあれば、fastpf が自分でブロックを長くする (16,384 でも、伸ばした後に 512 MiB 残る)
NEED = {
    "full": (5692, 215), "full、標準のデコード": (6284, 215), "vram": (6080, 215), "copy": (6264, 390),
    # 標準のプリフィルは、長い文章を読むときに作業領域が 0.6-1 GB 増える (読み込んだ直後には見えない)。full の 128K は、空の 8 GB にも載らない
    "full、標準のプリフィル、標準のデコード": (6580, 338), "vram、標準のプリフィル": (6394, 338), "copy、標準のプリフィル": (6550, 390),
}
# 残しておく量 MiB。OS は、最後の数百 MiB を使い切る前に追い出し始める。RTX 5060 Ti の実測:
#   ほかのプログラムがカードを使っているとき: 自作のデコードの full は、残り 238 なら入り、108 では 119 あふれた。
#                                            INT8 の重みの構成は、残り 438 なら入り、258 では 119 (vram) と 116 (copy) あふれた
#   使っていないとき: どの構成も、残り 141 で入る
ROOM, ROOM_INT8, ROOM_ALONE = 250, 450, 100
_card = None


class Card:
    """使う GPU (CUDA の番号 0)。コンテキストは作らない。"""
    def __init__(s):
        d, s.n, dev = C.WinDLL("nvcuda.dll"), C.WinDLL("nvml.dll"), C.c_int(); luid, m, bus = C.create_string_buffer(8), C.c_uint(), C.create_string_buffer(32); s.h = C.c_void_p()
        for r in (d.cuInit(0), d.cuDeviceGet(C.byref(dev), 0), d.cuDeviceGetLuid(luid, C.byref(m), dev), d.cuDeviceGetPCIBusId(bus, 32, dev), s.n.nvmlInit_v2(), s.n.nvmlDeviceGetHandleByPciBusId_v2(bus, C.byref(s.h))):
            if r: raise RuntimeError(f"GPU を調べられない ({r})")
        lo, hi = (int.from_bytes(luid.raw[i:i + 4], "little") for i in (0, 4)); s.tag = f"pid_{os.getpid()}_luid_0x{hi:08x}_0x{lo:08x}"; s.q = _adapter(luid.raw); s.pdh = s.cnt = None

    def mem(s):
        """(空き, 使用中) MiB。ほかのプログラムの分も入る。"""
        m = (C.c_ulonglong * 3)(); r = s.n.nvmlDeviceGetMemoryInfo(s.h, m)
        if r: raise RuntimeError(f"NVML {r}")
        return m[1] >> 20, m[2] >> 20

    def free(s): return s.mem()[0]

    def own(s):
        """このプロセスの使用量 (MiB)。RAM に追い出された分も入る。"""
        v = (C.c_ulonglong * 4)(); r = _com(s.q, 14, C.c_uint, C.c_uint, C.c_void_p)(s.q, 0, 0, v)
        if r: raise RuntimeError(f"DXGI {r & 0xffffffff:#x}")
        return v[1] >> 20

    def resident(s):
        """このプロセスの分で、いま VRAM にある量 (MiB)。"""
        class Item(C.Structure): _fields_ = [("name", C.c_wchar_p), ("st", C.c_uint32), ("v", C.c_longlong)]
        if s.pdh is None:
            s.pdh, s.qh, s.cnt = C.WinDLL("pdh.dll"), C.c_void_p(), C.c_void_p(); s.pdh.PdhOpenQueryW(None, 0, C.byref(s.qh)); r = s.pdh.PdhAddEnglishCounterW(s.qh, r"\GPU Process Memory(*)\Dedicated Usage", 0, C.byref(s.cnt))
            if r: raise RuntimeError(f"PDH {r & 0xffffffff:#x}")
        s.pdh.PdhCollectQueryData(s.qh); size, n = C.c_uint32(), C.c_uint32(); s.pdh.PdhGetFormattedCounterArrayW(s.cnt, 0x400, C.byref(size), C.byref(n), None); buf = C.create_string_buffer(max(size.value, 1)); r = s.pdh.PdhGetFormattedCounterArrayW(s.cnt, 0x400, C.byref(size), C.byref(n), buf)
        it = C.cast(buf, C.POINTER(Item)); v = [it[i].v for i in range(n.value) if (it[i].name or "").lower().startswith(s.tag)] if not r else []
        if not v: raise RuntimeError(f"PDH に自分の行がない ({r & 0xffffffff:#x})")
        return sum(v) >> 20

    def short(s):
        """RAM に追い出されている量 (MiB)。空きに余裕があるときは、次に使うときに戻るので数えない。
        余裕がないと、空きに入る量でも戻らない (119 MiB あふれ、空き 236 MiB のまま、デコードが 142 → 83 tok/s になった)。"""
        out = s.own() - s.resident(); return out if out > 16 and s.free() < out + 500 else 0


def _com(o, i, *t): return C.WINFUNCTYPE(C.c_long, C.c_void_p, *t)(C.cast(C.cast(o, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))[i])


def _adapter(luid):
    g = lambda s: (C.c_ubyte * 16).from_buffer_copy(uuid.UUID(s).bytes_le); f = C.c_void_p()
    if C.WinDLL("dxgi.dll").CreateDXGIFactory1(g("770aae78-f26f-4dba-a829-253c83d1b387"), C.byref(f)): raise RuntimeError("DXGI")
    for i in range(64):
        a, d, q = C.c_void_p(), C.create_string_buffer(312), C.c_void_p()      # d: DXGI_ADAPTER_DESC1。LUID は 296 バイト目
        if _com(f, 12, C.c_uint, C.c_void_p)(f, i, C.byref(a)): break
        _com(a, 10, C.c_void_p)(a, d)
        if d.raw[296:304] == luid and not _com(a, 0, C.c_void_p, C.c_void_p)(a, g("645967a4-1392-4310-a798-8053ce3e93fd"), C.byref(q)): return q
    raise RuntimeError("DXGI に同じ GPU がない")


def card():
    global _card
    if _card is None: _card = Card()
    return _card


def variant(plan):
    """要る量の表の見出し。n2plan.install() の後に呼ぶ (自作のプリフィルとデコードを使うかが決まっている)。"""
    on = lambda k: os.environ.get(k, "0") not in ("", "0"); return plan + ("" if on("N2_FASTPF") else "、標準のプリフィル") + ("、標準のデコード" if plan == "full" and not on("N2_FASTDEC") else "")


def need(var, ctx): b, k = NEED[var]; return b + k * ctx // 32768


def choose(plan, kv, top, floor=0, hand=None):
    """文脈の長さを決める。top = 構成の上限、floor = 手で決めた下限 (N2P_CTX_MIN)、hand = 手で決めた長さ (--ctx)。どれも載らなければ起動を止める。
    n2plan.install() の後、エンジンが GPU に触れる前に呼ぶ。"""
    global fits, total
    fits, total, want = None, 0, hand or top; var = variant(plan); say = lambda t: print("[n2mem] " + t, file=sys.stderr, flush=True)
    if var not in NEED or kv != KV[plan] or os.environ.get("N2P_HOST", "0") != "0": return want      # 要る量を測っていない構成。読み込んだ後の check だけ
    total = need(var, want)
    try: free, used = card().mem()
    except Exception as x: say(f"VRAM の空きを読めないので、文脈は {want:,} のままにします: {x!r}"); return want
    room = ROOM_ALONE if used <= 50 else ROOM if var == "full" else ROOM_INT8; use = lambda c: need(var, c) + room; n = use(want)
    if n <= free: fits = True; return want
    if hand: say(f"手で決めた文脈 {hand:,} は、VRAM が約 {n - free:,} MiB 足りない見込みです (空き {free:,} MiB)。読み込んだ後に、あふれていないかを確かめます。"); return hand
    for c in STEPS:
        if c < want and c >= floor and use(c) <= free:
            fits, total = True, need(var, c); say(f"VRAM の空きが {free:,} MiB なので、文脈を {want:,} から {c:,} トークンに縮めて起動します ({want:,} には {n:,} MiB 要る)。手で決めるときは --ctx {want}"); return c
    c = min([c for c in STEPS if floor <= c <= want] or [want]); n = use(c)
    raise SystemExit(f"[n2mem] VRAM が {n - free:,} MiB 足りないので起動しません (空き {free:,} MiB。いちばん短い文脈 {c:,} でも {n:,} MiB 要る)。ほかのプログラムが GPU を使っているなら、閉じてからもう一度起動してください。手で決めるときは --ctx {c}")


total = 0        # 決めた文脈で要る量 (MiB)。0 = 分からない
fits = None      # True: 決めた文脈が載ると分かっている (n2plan は、控えめすぎる予算での判断を飛ばす)


def lack():
    """足りない量 (MiB)。いまあふれている分と、これから確保する分 (total まで) のうち、空きに入らない分。"""
    c = card(); return max(c.short(), total - c.own() - c.free())


def check():
    """読み込みの後。あふれているか、これから確保する作業領域が載らなければ、起動を止める。"""
    try:
        for _ in range(12):              # 性能カウンターは少し遅れて変わるので、足りないように見えたら 3 秒まで待つ
            s = lack()
            if s <= 0: return
            time.sleep(.25)
    except Exception as x: print(f"[n2mem] VRAM からあふれていないかを確かめられません: {x!r}", file=sys.stderr, flush=True); return
    t = f"[n2mem] VRAM が約 {s:,} MiB 足りず、RAM にあふれます (このプロセス {max(card().own(), total):,} MiB)。このまま動かすと大幅に遅くなります"
    if os.environ.get("N2P_FORCE", "") != "1": raise SystemExit(t + "。ほかのプログラムを閉じるか、--ctx で文脈を短くしてください。それでも動かすなら N2P_FORCE=1")
    print(t + " (N2P_FORCE=1 なので続けます)", file=sys.stderr, flush=True)


def watch(sec=10):
    """sec 秒ごとに見て、あふれ始めたときだけ 1 行出す。空きが十分なら 0.002 ms の読み取り 1 回で終わる。"""
    def run():
        bad = False
        while True:
            time.sleep(sec)
            try:
                s = card().short() if card().free() < 800 else 0
                if s and not bad: time.sleep(2); s = min(s, card().short())      # 確保の途中を数えないように、もう一度見る
                if s and not bad: print(f"[n2mem] VRAM が約 {s:,} MiB 足りず、RAM にあふれ始めました。遅くなります。GPU を使っているほかのプログラムを閉じてください。", file=sys.stderr, flush=True)
                bad = bool(s)
            except Exception: return
    try: card()
    except Exception: return
    threading.Thread(target=run, name="n2mem", daemon=True).start()
