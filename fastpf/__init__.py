"""速いプリフィル。

    import fastpf; fastpf.install(rt)        # n2plan.after_load の最後で呼ぶ

N2_FASTPF = 0 / 未設定: 何もしない。
  1: 残差の合成・射影・conv・ルーターを替える。
  2: さらに注意 (fkv5 のときだけ。ほかの KV では標準のまま) とエキスパートを替える。
  3: さらにブロックを長くする。4,096 トークン (INT8 の写しなしの構成では 8,192) を基準に、SM と VRAM が多い GPU では 16,384 まで延ばす (hw.py)。
     手で決めるなら N2_FASTPF_BLOCK (64 の倍数、32,768 まで)。
対象は GeForce RTX 50 / 40 / 30 シリーズ (sm_120、sm_89、sm_86)。ほかの GPU では 1 行だけ理由を書いて、標準の経路のまま続ける。
差し込めない構成では 1 つ下の段階を試し、だめなら標準の経路のまま続ける (install は False を返し、理由を stderr に書く)。
動いている途中で失敗したら 1 つ下の段階 (最後は標準の経路) に替え、その要求は最初から読み直す。
"""
from __future__ import annotations
import importlib, os, sys, time

BLOCK_W4 = 8192      # INT8 の写しなし (no8) のときの段階 3 の基準のブロック。130K で 6.9 GiB。写しがある構成では 8 GB に載らないので 4,096


def _mod(n):
    return importlib.import_module("." + n, __package__)


def _w4():
    """射影を 4 / 5 ビットの重みのまま計算するか。INT8 の写しを作らない読み込み (no8) なら必ずそうする。"""
    return _mod("w4pf").no8() is not None


def _why_not(e):
    """使えない構成なら理由を返す。"""
    import n2int8
    if type(e).__name__ != "GpuNativeEngine" or int(getattr(e, "slots", 1)) != 1: return "CUDA・スロット 1 以外"
    if not n2int8.STATE["on"] and not _w4(): return "INT8 の射影 (N2P_INT8=1) か、4 ビットの読み込み (no8) が要る"
    if os.environ.get("N2P_HOST", "0") not in ("", "0"): return "RAM に置いたエキスパートには未対応"
    d = getattr(e, "_draft", None)
    if d is not None and not getattr(d, "is_copy_stub", False): return "ドラフトヘッド用の中間値を作れない"


def _attrs(t, o, **kv):
    """o の属性を替え、取り外すときに元へ戻す。"""
    old, undo = {k: o.__dict__.get(k, _attrs) for k in kv}, t.undo
    for k, v in kv.items(): setattr(o, k, v)

    def back():
        for k, v in old.items():
            if v is _attrs: o.__dict__.pop(k, None)
            else: setattr(o, k, v)
        undo()
    t.undo = back


def _experts(t):
    """どの長さのブロックも自作のエキスパートで計算する。作業領域は幹の空きに置く。
    標準の関数は、それまでに読んだ長さで結果が変わることがあるので、短いブロックにも使わない。"""
    t.moe = _mod("moe").moe_slot(t); t.moe.slot = t.moe


def _guard(rt, e, t, trunk, level):
    """ブロックの境目で取り消しを見る。ブロックが失敗したら 1 つ下の段階を差し込み、要求を最初から読み直す。"""
    r, fb, pt, st = e.prefill, e.prefill.forward_block, e.prefill_tokens, {"n": 0}

    def forward_block(ids, state, **k):
        if st["n"] and getattr(rt, "_cancel", None) is not None and rt._cancelled():
            from fermion._neutrino2.runtime import RequestCancelled
            raise RequestCancelled(f"the client disconnected while its prompt was read ({state.seq_len:,} tokens done)")
        st["n"] += 1
        return fb(ids, state, **k)

    def prefill_tokens(ids, *a, **k):
        st["n"] = 0
        try: return pt(ids, *a, **k)
        except trunk.BlockError: pass                # 幹は取り外し済み
        install(rt, level - 1)                       # 使えなければさらに下、最後は標準の経路
        print("[fastpf] この要求を最初から読み直します", file=sys.stderr, flush=True)
        return e.prefill_tokens(ids, *a, **k)
    _attrs(t, r, forward_block=forward_block); _attrs(t, e, prefill_tokens=prefill_tokens); t.guarded = True


def why_not_gpu():
    """この GPU で動かない理由。動くなら None。モデルを読み込む前にも呼べる (見えている最初の GPU を調べる)。"""
    try: return _mod("hw").gpu().why()
    except Exception as x: return f"GPU を調べられない: {x!r}"


def gpu_arch():
    """使っている GPU の世代の名前 (sm_120 / sm_89 / sm_86)。対象でなければ None。読み込みの前にも呼べる。n2plan が fastdec と fastpf を別々に決めるために使う。"""
    hw = _mod("hw"); return hw.ARCHS.get(hw.gpu().cc)


def _need(S, sm):
    """S トークンのブロックにしたときに fastpf が使う VRAM (バイト)。幹の作業領域、注意のタイルと和、エキスパートの h (SM ごと)、長さによらない分 (実測で合わせた。4 ビットの射影は、重みを展開する領域が余分に要る)。"""
    t, a = _mod("trunk"), _mod("attn"); return S * (t.PER_TOK + t.H_N * 4608 + 96) + max(64 << 20, ((S + 1024) // 64 + 2) * a.HTILE) + sm * 442368 + ((86 if _w4() else 26) << 20)


def _block(level, e):
    """ブロックの長さと、その決め方。"""
    hw = _mod("hw"); g = hw.gpu(); b = int(os.environ.get("N2_FASTPF_BLOCK") or 0)
    if level < 3: return 1024, "この段階の固定値"
    if b: return min(max(b, 64), hw.S_MAX) // 64 * 64, "手で指定"
    e.prefill.release_scratch(); e.prefill.lib.n2rt_sync(); f = g.free()      # 標準の作業領域は、幹を入れるときに返す物
    base = BLOCK_W4 if _w4() else 4096; S = g.block(lambda S: _need(S, g.sm), f, base)
    if os.environ.get("N2_FASTPF_DEBUG"): print(f"[fastpf] 空き {f / 2**20:,.0f} MiB、要る量 " + "、".join(f"{x:,}: {_need(x, g.sm) / 2**20:,.0f}" for x in (1024, 2048, 4096, 8192, 16384, 32768)) + " MiB", file=sys.stderr, flush=True)
    return S, "自動" if S >= base else f"自動。VRAM の空きが {f / 2**20:,.0f} MiB なので短くした"


def _install(rt, level):
    trunk = _mod("trunk"); e = trunk.engine_of(rt); why = _why_not(e)
    if why: raise RuntimeError(why)
    block, how = _block(level, e)
    t = trunk.install(rt, block)
    try:
        if level >= 2:
            try:
                a = _mod("attn").install(rt); a.reserve(block)
                if os.environ.get("N2_FASTPF_A3", "1") == "1": _mod("attn3").attach(a)      # 注意のカーネルの速い版 (結果はビットまで同じ)。0 で前の版
                else: trunk.query_rows(a)                            # 最後のパスの短縮のため
            except Exception as x: print(f"[fastpf] 注意は標準のまま使います: {x!r}", file=sys.stderr, flush=True); t.attn = trunk.shipped_attn
        if level >= 2: _experts(t)
        if level >= 3:
            _attrs(t, e, _pf_block=block, _auto_prefill_block=lambda *a, **k: block)
        if _w4():
            t.p4 = _mod("w4pf").P4(t)
            if os.environ.get("N2_FASTPF_MG", "1") == "1": _mod("mixgate.mg").attach(t.p4)      # 合成・ゲート・回転の速い版。0 で前の版
            if os.environ.get("N2_FASTPF_PJ", "1") == "1": _mod("proj.pj").attach(t.p4)         # 射影の行列積の速い版。0 で前の版
        _guard(rt, e, t, trunk, level)
        if os.environ.get("N2_FASTPF_HOST", "1") == "1": _mod("host").install(rt, e, t)      # 要求ごとの CPU の仕事を減らす。0 で前のまま
    except Exception:
        trunk.uninstall(t); raise
    t.level, t.how = level, how
    return t


def install(runtime, level=None) -> bool:
    level = int(os.environ.get("N2_FASTPF", "0") if level is None else level); why = why_not_gpu() if level > 0 else None
    if why: print(f"[fastpf] 標準のプリフィルのまま続けます: {why}", file=sys.stderr, flush=True); return False
    for lv in range(min(level, 3), 0, -1):
        t0 = time.perf_counter()
        try: t = _install(runtime, lv)
        except Exception as x:
            print(f"[fastpf] 段階 {lv} は使えません: {x!r}", file=sys.stderr, flush=True); continue
        own = getattr(t.attn, "__name__", "") != "shipped_attn"
        g = t.gpu; print(f"[fastpf] 有効 ({g.name}、{g.sm} SM{' (手で指定)' if g.sm != g.real_sm else ''}、ブロック {t.max_S:,} ({t.how})、段階 {lv}、注意 {'fastpf' if own else '標準'}{'、4 ビットの射影' if t.p4 else ''}、{time.perf_counter() - t0:.1f} s)", file=sys.stderr, flush=True)
        if os.environ.get("N2_FASTPF_DEBUG"): print(f"[fastpf] 入れた後の空き {g.free() / 2**20:,.0f} MiB", file=sys.stderr, flush=True)
        return True
    if level > 0: print("[fastpf] 標準のプリフィルのまま続けます", file=sys.stderr, flush=True)
    return False
