"""自作のデコード (4 / 5 ビットの重みのまま計算する CUDA グラフ) を、出荷のデコード関数と差し替える。

    fastdec.prepare(int8=False)   # モデルを読み込む前。INT8 のコピーを作らない読み込み (no8) にする。n2int8.install は呼ばない。
                                  # False が返ったら何も変えていないので、n2int8.install() で今までどおり起動できる
    fastdec.install(rt)           # 読み込んだ後、n2copy と n2rewind のあと (fastpf との順番は自由)。できなければ False
    fastdec.uninstall(d)
    prepare() (int8=True) なら INT8 のコピーも残す。このときは失敗しても標準のデコードで続けられる。

差し替えるのは n2_step_decode_greedy、n2_step_decode (logits が要るとき)、下書きの検証 n2_verify と確定 n2_commit (16 行まで)。
KV、環、conv の状態、logits はエンジンの場所をそのまま使うので、プリフィル、n2rewind、n2copy はそのまま動く。

失敗したとき (int8=False の構成):
  起動時に prepare が失敗: False。INT8 の構成で起動できる。
  起動時に install が失敗: False。標準のデコードも動かない構成なので、呼び出し側は起動を中止すること。
  答えの途中で 1 歩が失敗: その要求だけをエラーにし、KV を空にする (次の要求は最初から読む)。サーバーは動き続ける。
  失敗のあと GPU のコンテキストが使えない (cuCtxSynchronize が 0 でない): 理由を出してプロセスを終える (終了コード 70、fastpf と同じ)。
環境変数: N2_FASTDEC_DEBUG=1 で、入らなかった理由の詳しい記録を出す。N2_FASTDEC_VERIFY=0 で検証だけ出荷の物を使う (int8=True のときだけ)。
"""
from __future__ import annotations
import os, sys, time

NAMES = ("n2_step_decode_greedy", "n2_step_decode", "n2_verify", "n2_commit")
ARCHS = ("sm_120", "sm_89", "sm_86")          # カーネルのある世代 (RTX 50 / 40 / 30)。n2plan が読む
STATE = ("n2_set_pos", "n2_set_slot_pos", "n2_prefill_b1", "n2_reset_cache", "n2_commit_tree", "n2_commit_batch", "n2_fkv5_snapshot_slot_load", "n2fkv5_snapshot_load")      # 状態を変える関数
SAVED_B = 1.58e9      # int8=False で、BF16 のまま持つときより空く量 (BF16 2.21e9 - 4 / 5 ビット 0.51e9 - 展開用 0.02e9 - 1 歩の作業領域 0.11e9)
COST = {1: 7.7, 2: 9.8, 3: 11.3, 4: 12.9, 5: 14.7, 6: 16.5, 7: 18.4, 8: 20.2, 12: 29.0, 16: 36.0}      # 行数 → ms (短い文脈の実測。使いながら直す)

def prepare(int8=True):
    """このカードで動くかを先に確かめる (dk.check)。False のときは、読み込み方も GPU も元のまま。"""
    try:
        from . import dk
        from fermion._neutrino2._gpu import _cuda_rt as crt
        try: dk.check(int(crt.current_device()))
        except dk.Unsupported as x: print(f"[fastdec] このカードでは自作のデコードを使いません: {x}", file=sys.stderr, flush=True); return False
        if not int8:
            from . import no8
            no8.install()
        else:
            from . import w4
            w4.capture(); w4.capture_head()
        return True
    except Exception as x:
        print(f"[fastdec] 準備できません (読み込み方は変えていません): {x!r}", file=sys.stderr, flush=True); return False

def _why_not(e, share):
    if type(e).__name__ != "GpuNativeEngine" or int(getattr(e, "slots", 1)) != 1: return "CUDA・スロット 1 以外"
    if os.environ.get("N2P_HOST", "0") not in ("", "0"): return "RAM に置いたエキスパートには未対応"
    f = next((x for x in e._slot0_views.full if x is not None), None)
    if getattr(f, "kv_quant", None) != 2: return "fkv5_3.48b 以外の KV には未対応"
    from . import w4
    if not share and (not w4.HOST or not w4.HEAD): return "読み込みの前に fastdec.prepare() が呼ばれていない"

def install(runtime, share=None):
    d = None
    try:
        e = runtime; t0 = time.perf_counter()
        while not hasattr(e, "prefill"): e = getattr(e, "engine", None) or e._eng
        if share is None: share = getattr(sys.modules.get(__package__ + ".no8" if __package__ else "no8"), "STATE", {}).get("w")
        why = _why_not(e, share)
        if why: raise RuntimeError(why)
        from . import dstep
        sl = next(x for x in e._slot0_views.slide if x); wide = hasattr(e.prefill.lib.n2_verify, "orig") or int(sl[2]) == 2048 and os.environ.get("N2_FASTDEC_VERIFY") != "0"        # 環が 2048 = 下書きあり。INT8 のコピーが無ければ、短いプリフィルのためにいつも要る
        d = dstep.DStep(e, 16 if wide else 1, share); d.warm([m for m in COST if m > 1] if wide else ()); L = d.lib; h = int(d.hd.value); old = d.old = {n: getattr(L, n) for n in NAMES}
        tmp = [None]; d.cut = int(os.environ.get("N2_FASTDEC_AHEAD", d.cut)); mine = lambda x, n: n == 1 and int(getattr(x, "value", x) or 0) == h
        pol = getattr(e, "copy_policy", None); cost = dict(COST) if wide else None
        if wide and pol is not None: pol.cost = cost            # 下書きの長さを、検証の実測の時間で決めさせる
        def timed(m, f, *a):
            t = time.perf_counter(); r = f(*a); t = (time.perf_counter() - t) * 1e3
            if wide and t < 3 * cost.get(m, t): cost[m] = 0.95 * cost.get(m, t) + 0.05 * t          # 初回の準備などの外れ値は数えない
            return r
        def guard(f, *a):
            try: return f(*a)
            except Exception as x:
                d.cu.d.cuCtxSetCurrent(d.cu.ctx); rc = d.cu.d.cuCtxSynchronize()
                if rc: print(f"[fastdec] GPU の状態が壊れたため (CUDA {rc})、プロセスを終えます。起動し直してください: {x!r}", file=sys.stderr, flush=True); os._exit(70)
                d.pend = None; alone = hasattr(old[NAMES[0]], "orig")        # alone: 戻れる標準のデコードが無い (INT8 のコピーなし)
                print(f"[fastdec] 1 歩が失敗しました。この要求はエラーにします{'' if alone else '。次からは標準のデコードを使います'}: {x!r}", file=sys.stderr, flush=True)
                if not alone: uninstall(d)
                getattr(runtime, "_reset_cache_unlocked", e.reset_cache)(); raise
        def greedy(x, n, toks, out):
            if not mine(x, n): return old[NAMES[0]](x, n, toks, out)
            out[0] = guard(timed, 1, d.step, int(toks[0])); return 0
        def decode(x, n, toks, need):
            if not mine(x, n): return old[NAMES[1]](x, n, toks, need)
            t = tmp[0]; guard(timed, 1, d.step, int(toks[0]), t, t is not None); return 0          # logits を全部読まれるときは、先に走らせない (読み出しが待たされる)
        def verify(x, m, toks, out):
            if not (2 <= m <= 16 and int(getattr(x, "value", x) or 0) == h): return old["n2_verify"](x, m, toks, out)
            r = guard(timed, m, d.verify, [int(toks[i]) for i in range(m)])
            for i in range(m if out else 0): out[i] = r[i]          # 16 トークンまでの短いプリフィルは、out なしで verify + commit として来る
            return 0
        def commit(x, n): return guard(d.commit, int(n)) or 0 if d.pend else old["n2_commit"](x, n)
        L.n2_step_decode_greedy, L.n2_step_decode = greedy, decode
        if wide: L.n2_verify, L.n2_commit = verify, commit
        _ahead(e, d, tmp)
    except Exception as x:
        print(f"[fastdec] 標準のデコードのまま続けます: {x!r}", file=sys.stderr, flush=True)
        if os.environ.get("N2_FASTDEC_DEBUG"): import traceback; traceback.print_exc()
        if d: uninstall(d); d.free()           # 途中まで差し込んだ物を先に戻す
        return False
    print(f"[fastdec] 有効 ({d.nbytes / 2**20:.0f} MiB、{time.perf_counter() - t0:.1f} s)", file=sys.stderr, flush=True)
    e._fastdec = d; return d

def _ahead(e, d, tmp):
    """次の歩を先に走らせるための差し込み。状態を変える物が呼ばれたら、先に走らせた分を無効にする。温度があるときは、標本化の候補だけを GPU から受け取る。"""
    L, old = d.lib, d.old
    def drop(f):
        def g(*a, **k): d.ah = None; return f(*a, **k)
        return g
    step0, d.set_pos = e.step_token, L.n2_set_pos
    for n in STATE:
        if n not in old and hasattr(L, n): old[n] = getattr(L, n); setattr(L, n, drop(old[n]))
    def step_token(tok, need_logits=True, sample_t=None):
        tmp[0] = float(sample_t) if need_logits and sample_t and sample_t > 1e-5 else None
        try: return step0(tok, need_logits=need_logits)
        finally: tmp[0] = None
    row0 = e._read_logits_row0
    def read(need_logits): r = d.shortlist() if need_logits else None; return r or row0(need_logits)
    d.attrs = dict(step_token=step_token, _read_logits_row0=read, prefill_tokens=drop(e.prefill_tokens), reset_cache=drop(e.reset_cache)); d.attrs0 = {n: e.__dict__.get(n) for n in d.attrs}
    for n, f in d.attrs.items(): setattr(e, n, f)
    G, k = type(e), "supports_shortlist"; p0 = next((c.__dict__[k] for c in G.__mro__ if k in c.__dict__), None); own = k in G.__dict__        # 代入できないプロパティなので、クラスの側で差し替える
    setattr(G, k, property(lambda x: x is e or bool(p0.__get__(x, G) if hasattr(p0, "__get__") else p0))); d.prop = lambda: setattr(G, k, p0) if own else delattr(G, k)

def uninstall(d):
    for n, f in (getattr(d, "old", None) or {}).items(): setattr(d.lib, n, f)
    for n, f in getattr(d, "attrs", {}).items():
        if d.e.__dict__.get(n) is f:                       # あとから別の部品が包んだ物はそのままにする (中で呼ばれても害はない)
            if d.attrs0[n] is None: delattr(d.e, n)
            else: setattr(d.e, n, d.attrs0[n])
    if getattr(d, "prop", None): d.prop(); d.prop = None
    d.old, d.attrs, d.ah = None, {}, None
