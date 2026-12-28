"""Neutrino-2 の GPU メモリ計画を、パッケージの外から明示的に指定するためのモジュール。

使い方: fermion のバックエンドを import する前に n2plan.install() を呼ぶ。
標準の plan_gpu_memory は安全側に見積もるため、8 GB カードでは VRAM を約 1.5 GB 余らせる。
ここでは「システム RAM に置くエキスパートの層」などを環境変数で直接決める。

環境変数 (どれも省略可):
  N2P_HOST        RAM に置く層。数 ("7" = 標準の順番で 7 層) か、層番号のリスト ("0-5,18")
  N2P_CTX_MIN     これより小さい ctx になる計画は起動を拒否する (既定 131072)
  N2P_RESERVE_GB  計算に使う作業用メモリ (既定 0.75)
  N2P_DRAFT_GB    ドラフトヘッドの見積もり (既定 0.8)
  N2P_PF_BLOCK    プリフィルのブロック 512 / 1024 (既定 1024)
  N2P_INT8        1 = 射影と lm_head を INT8 だけで持つ (n2int8.py)。約 0.9 GB 空くので 0 層にできる
  N2_COPY         headless = コピー下書きだけを使う (ドラフトヘッドは読まない) / 1 = ドラフトヘッドと併用
  N2_COPY_SAMPLE  0 = コピー下書きを温度 0 のときだけ使う / 1 = 常に使う (既定)
  N2_ONCE         1 = 思考なしのとき、答えが 2 回続けて出るのを止める (n2once.py、n2serve の既定) / 0 = 標準のまま (既定)
  N2_FRONT        1 = 要求が届いてから GPU が動くまでを短くする (n2front.py、既定) / 0 = 標準のまま
  N2_FASTDEC      1 = 射影と lm_head を 4 / 5 ビットのまま持ち、デコードも自作の物にする (fastdec)。約 1.6 GB 空く。N2P_INT8 より優先し、
                  準備に失敗したら N2P_INT8 の構成で続ける。読み込んだ後に失敗したら起動を中止する
  N2_FASTPF_NEED  この段階の fastpf が有効にならなければ起動を中止する (既定 0 = 確かめない)
  N2P_FORCE       1 = VRAM が足りなくても起動する (あふれると大幅に遅い)
  N2P_SPEC        1 = ドラフトを使う / 0 = 使わない (既定: 呼び出し側の指定どおり)
N2P_HOST が無いときは標準の計画をそのまま使い、ctx の縮小だけを拒否する。
"""
from __future__ import annotations

import json
import os
import sys

LAST: dict = {}
INT8_SAVED_B = 0.84e9   # BF16 の解放 2.21e9 - INT8 コピー 1.31e9 - 展開用の作業領域 0.054e9
_ORIG = None


def parse_layers(spec: str, order) -> list[int]:
    spec = spec.strip()
    if spec.isdigit() and "," not in spec and "-" not in spec and not spec.startswith("L"):
        return list(order)[: int(spec)]
    out: list[int] = []
    for part in spec.lstrip("L").split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part.strip():
            out.append(int(part))
    if len(set(out)) != len(out) or any(not 0 <= i < 24 for i in out):
        raise SystemExit(f"[n2plan] N2P_HOST の指定が不正です: {spec!r}")
    return out


def _refuse(plan: dict, floor: int) -> None:
    if plan.get("error"):
        raise SystemExit(f"[n2plan] 計画エラー: {plan['error']}")
    if int(plan["max_seq"]) < floor:
        raise SystemExit(
            f"[n2plan] ctx が {plan['max_seq']:,} に縮むため中止しました (下限 {floor:,})。"
            "N2P_HOST を増やすか、他の GPU 利用を止めてください。")


def planned(**kw) -> dict:
    from fermion._neutrino2 import platform_check as pc

    floor = int(os.environ.get("N2P_CTX_MIN", "131072"))
    floor = min(floor, int(kw["max_seq"])) if os.environ.get("N2P_ALLOW_SMALL_ASK") else floor
    if int(kw["max_seq"]) < floor:
        raise SystemExit(f"[n2plan] 要求 ctx {kw['max_seq']:,} が下限 {floor:,} より小さいため中止しました。")
    host = os.environ.get("N2P_HOST", "").strip()
    if not host:
        plan = _ORIG(**kw)
        _refuse(plan, floor)
        LAST.clear(); LAST.update(plan, inputs=kw)
        return plan

    layers = parse_layers(host, pc.MOE_HOST_ORDER)
    lay_b = list(kw["lay_b"])
    # 残量を大きく見せて標準の計画を呼び、構造 (KV の種類など) だけを作らせてから、実際の値で上書きする
    big = dict(kw)
    for k in ("real_free_b", "free_b_raw"):
        big[k] = float(kw[k]) + 16e9
    if kw.get("commit_after_a") is not None:
        big["commit_after_a"] = float(kw["commit_after_a"]) + 16e9
    saved = os.environ.get("N2_MOE_HOST_LAYERS")
    os.environ["N2_MOE_HOST_LAYERS"] = str(len(layers))
    try:
        plan = _ORIG(**big)
    finally:
        if saved is None:
            os.environ.pop("N2_MOE_HOST_LAYERS", None)
        else:
            os.environ["N2_MOE_HOST_LAYERS"] = saved

    host_b = float(sum(lay_b[i] for i in layers))
    dup = float(sum(lay_b)) + pc.ENGINE_FIXED_OVERHEAD_BYTES - host_b
    reserve = float(os.environ.get("N2P_RESERVE_GB", "0.75")) * 1e9
    draft_b = float(os.environ.get("N2P_DRAFT_GB", "0.8")) * 1e9
    spec = plan["want_spec"]
    if os.environ.get("N2P_SPEC", "") in ("0", "1"):
        spec = bool(kw["has_spec"]) and os.environ["N2P_SPEC"] == "1"
    ctx = int(kw["max_seq"])
    import n2mem

    fits = n2mem.fits is True             # 起動の前に、実際の空き (NVML) で載ると分かっている。下の left は控えめな予算からの値
    free_b = float(kw["real_free_b"])
    if kw.get("commit_after_a") is not None:
        free_b = min(free_b, float(kw["commit_after_a"]) - host_b)
    cache_b = ctx * plan["per_tok"] + 40 * (2048 if spec else 1024) * 4096
    # left = 重み・KV を置いた後に残る量 (ドラフトと作業用メモリはここから出る)
    left = free_b - dup - cache_b + _saved_b()
    plan.update(
        moe_host_mask=sum(1 << i for i in layers), moe_host_layers=len(layers), host_moe_bytes=host_b, dup=dup,
        free_b=free_b, reserve=reserve, want_spec=spec, slots=1, slots_plan=1, max_seq=ctx, asked=ctx,
        fit=max(ctx, int(plan["fit"])) if left > 0 or fits else 0, error=None,
        pf_block=int(os.environ.get("N2P_PF_BLOCK", "1024")),
        slack=left - reserve - (draft_b if spec else 0.0))
    if left < 0.25e9 and not fits and os.environ.get("N2P_FORCE", "") != "1":
        raise SystemExit(f"[n2plan] 重みと KV を置くと残りが {left/1e9:.2f} GB しかありません。N2P_HOST を増やしてください。")
    _refuse(plan, floor)
    LAST.clear(); LAST.update(plan, inputs=kw, left=left, host_list=layers)
    print("[n2plan] " + summary(), file=sys.stderr, flush=True)
    return plan


def summary() -> str:
    p = LAST
    if not p:
        return "計画はまだ作られていません"
    d = {k: p.get(k) for k in ("max_seq", "kv_label", "want_spec", "pf_block", "moe_host_layers", "host_list", "slots")}
    for k in ("reserve", "dup", "host_moe_bytes", "free_b", "slack", "left"):
        if p.get(k) is not None:
            d[k + "_gb"] = round(float(p[k]) / 1e9, 3)
    d["free_after_load_gb"] = round(float(p["inputs"]["real_free_b"]) / 1e9, 3)
    return json.dumps(d, ensure_ascii=False)


def _fastdec():
    import fastdec
    return fastdec


def _saved_b() -> float:
    if os.environ.get("N2_FASTDEC") == "1":
        return _fastdec().SAVED_B
    return INT8_SAVED_B if os.environ.get("N2P_INT8") == "1" else 0.0


def install() -> None:
    """platform_check.plan_gpu_memory を差し替える (パッケージのファイルは変更しない)。"""
    global _ORIG
    from fermion._neutrino2 import platform_check as pc

    if _ORIG is None:
        _ORIG = pc.plan_gpu_memory
        pc.plan_gpu_memory = planned
    os.environ.setdefault("N2_MOE_HOST_CTX", "131072")
    if os.environ.get("N2_FASTPF", "0") != "0":
        try:
            import fastpf
            why = fastpf.why_not_gpu()
        except Exception as exc:
            why = repr(exc)
        if why:                          # 自作のカーネルが動かない GPU: 標準のプリフィルとデコード、INT8 の重みで起動する
            os.environ.update(N2_FASTPF="0", N2_FASTPF_NEED="0", N2_FASTDEC="0")
            print(f"[n2plan] この GPU では標準の経路で起動します (遅くなります): {why}", file=sys.stderr, flush=True)
    if os.environ.get("N2_FASTDEC") == "1":
        try:
            ok = _fastdec().prepare(int8=False)
        except Exception as exc:         # フォルダーがない、壊れているなど
            print(f"[n2plan] fastdec を読み込めません: {exc!r}", file=sys.stderr, flush=True)
            ok = False
        if not ok:
            os.environ["N2_FASTDEC"] = "0"
            print("[n2plan] 標準のデコードと INT8 の重みで起動します (デコードは遅くなります)。", file=sys.stderr, flush=True)
    if os.environ.get("N2P_INT8") == "1" and os.environ.get("N2_FASTDEC") != "1":
        import n2int8
        n2int8.install()
    if os.environ.get("N2_COPY") == "headless":
        import n2copy
        n2copy.prepare()     # N2P_SPEC=1 と N2P_DRAFT_GB=0 もここで決まる


def _copy_greedy_only(e):
    """標本化 (温度 > 0) のステップではコピー下書きを出さない。確率の行を求めるステップ (need_logits) がそれにあたる。"""
    p, step, propose, sampling = e.copy_policy, e.step_token, e.copy_policy.propose, [False]

    def step_token(tok, *a, **k):
        sampling[0] = bool(k["need_logits"] if "need_logits" in k else a[0] if a else True)
        return step(tok, *a, **k)

    e.step_token = step_token
    p.propose = lambda *a: None if sampling[0] else propose(*a)
    print("[n2plan] コピー下書き: 温度 0 のときだけ使います (N2_COPY_SAMPLE=1 で常に使う)", flush=True)


def after_load(rt):
    """読み込み後の拡張フック。N2_COPY (1 / headless) でコピー下書き、N2RW=1 で会話の巻き戻し、N2_FASTPF で速いプリフィルを有効にする。"""
    if os.environ.get("N2_COPY", "0") in ("1", "headless"):
        try:
            import n2copy
        except ImportError as exc:
            raise SystemExit(f"[n2plan] N2_COPY が指定されていますが n2copy.py を読み込めません: {exc}")
        if not n2copy.install(rt):
            raise SystemExit("[n2plan] コピー下書きを有効にできませんでした。ドラフトを使う設定で起動してください。")
        if os.environ.get("N2_COPY_SAMPLE", "1") == "0":
            _copy_greedy_only(rt.engine)
    if os.environ.get("N2RW", "0") == "1":
        import n2rewind

        if not n2rewind.install(rt):  # 失敗しても標準の動作で続ける
            print("[n2plan] 会話の巻き戻しを有効にできませんでした。毎ターン読み直します。", file=sys.stderr, flush=True)
    if os.environ.get("N2_FASTDEC") == "1" and not _fastdec().install(rt):     # INT8 のコピーがないので、標準のデコードには戻れない
        raise SystemExit("[n2plan] 自作のデコードを有効にできませんでした。N2_FASTDEC=0 を付けて起動してください。")
    if os.environ.get("N2_FASTPF", "0") != "0":
        import fastpf

        fastpf.install(rt)  # 失敗しても標準の動作で続ける
    need = int(os.environ.get("N2_FASTPF_NEED", "0"))
    if need:
        e = rt.engine
        while not hasattr(e, "prefill"):
            e = e._eng
        if getattr(getattr(e, "_trunk", None), "level", 0) < need:
            raise SystemExit(f"[n2plan] この構成は fastpf の段階 {need} が必要ですが、有効になりませんでした。N2_PLAN=vram か copy を使ってください。")
    if os.environ.get("N2_ONCE", "0") == "1":
        import n2once

        n2once.install(rt)  # 失敗しても標準の動作で続ける
    import n2front

    n2front.install(rt)  # 失敗しても標準の動作で続ける。N2_FRONT=0 で無効。n2rewind と n2once の後に呼ぶ
    import n2mem

    n2mem.check()        # VRAM からあふれていれば、ここで止める (N2P_FORCE=1 なら 1 行出して続ける)
    n2mem.watch()        # 後からあふれたら 1 行出す
    return rt


def hook_server() -> None:
    """サーバーが作る ColliderRuntime にも after_load を適用する。"""
    from fermion._neutrino2 import runtime

    if getattr(runtime.ColliderRuntime, "_n2_hooked", False):
        return
    orig = runtime.ColliderRuntime.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        after_load(self)

    runtime.ColliderRuntime.__init__ = init
    runtime.ColliderRuntime._n2_hooked = True
