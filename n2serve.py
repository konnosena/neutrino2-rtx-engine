"""Neutrino-2 の公式サーバーを、計測で選んだ設定で起動する (1 人用、127.0.0.1)。

使い方:  n2serve.cmd [fermion serve の追加引数]      例: n2serve.cmd --port 8010 --effort none

構成は環境変数 N2_PLAN で選ぶ:
  vram          エキスパート 24 層すべてを VRAM に置く。KV は fkv5、ドラフトなし
  full  (既定)  vram と同じ配置と KV に、過去の文章からの下書き (n2copy) を足す。ctx は 131,072
                デコードも自作 (fastdec)。N2_FASTDEC=0 で標準のデコードと INT8 の重みに戻る
  copy          vram と同じ配置に、過去の文章からの下書き (n2copy) を足す。KV は 4bit、ctx は 98,304
  ram12         エキスパート 12 層を RAM に置く。KV は 4bit、ドラフトあり
vram、full、copy は自作の速いプリフィル (fastpf) を使う。vram と copy は N2_FASTPF=0 で標準に戻る (full は起動しない)。
個々の値は N2P_* で上書きできる (n2plan.py を参照)。

文脈の長さ: 読み込みの前に VRAM の空きを見て、131,072 / 98,304 / 65,536 / 32,768 から載るいちばん長いものを選ぶ (n2mem.py)。どれも載らなければ起動しない。
  --ctx 65536       手で決める (自動より優先)
  N2P_CTX_MIN=値    自動で縮める下限
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CTX = {"copy": "98304"}      # 書いていない構成は 131072
PLANS = {
    "vram": ({"N2P_INT8": "1", "N2P_HOST": "0", "N2P_SPEC": "0", "N2P_PF_BLOCK": "1024", "N2_FASTPF": "3"}, ["--kv", "fkv5", "--no-spec"]),
    # 標準の注意に戻ると読み出しバッファ (512 MiB) が載らないので、段階 2 が使えないときは起動しない
    "full": ({"N2P_INT8": "1", "N2P_HOST": "0", "N2_COPY": "headless", "N2P_PF_BLOCK": "1024", "N2_FASTPF": "3", "N2_FASTPF_NEED": "2", "N2_FASTDEC": "1"},
             ["--kv", "fkv5"]),
    "copy": ({"N2P_INT8": "1", "N2P_HOST": "0", "N2_COPY": "headless", "N2P_PF_BLOCK": "1024", "N2P_CTX_MIN": "98304", "N2_FASTPF": "1"},
             ["--kv-mode", "4bit"]),      # fkv5 だと下書きの有無で出力が変わるので 4bit を使う
    "ram12": ({"N2P_HOST": "12", "N2P_SPEC": "1", "N2P_PF_BLOCK": "1024"}, ["--kv-mode", "4bit"]),
}

ENV = {
    "FERMION_MODEL_DIR": str(HERE / "models"),
    "HF_HOME": str(HERE / "hf"),
    "HF_HUB_OFFLINE": "1",
    "PYTHONUTF8": "1",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "CUDA_VISIBLE_DEVICES": "0",
    "N2P_CTX_MIN": "131072",
    # 状態・ログ・キャッシュを C: に置かない
    "FERMION_HOME": str(HERE / "home"),
    "COLLIDER_PREFIX_CACHE_DIR": str(HERE / "cache" / "prefix"),
    # 長文を 8K で分割せず 1 回で読む (分割すると読み直しが入る)
    "FERMION_PREFILL_CANCEL_FIRST_NV": "131072",
    # 思考ありの会話で履歴を毎ターン読み直さない (n2rewind.py、控えは RAM)
    "N2RW": "1",
    # 思考なしで答えが 2 回出るのを止める (n2once.py)。N2_ONCE=0 で標準に戻る
    "N2_ONCE": "1",
}


def hand_ctx(extra):
    """追加引数から --ctx を抜き出す。(残りの引数, トークン数か None)"""
    out, hand = [], None
    it = iter(extra)
    for x in it:
        if x == "--ctx" or x.startswith("--ctx="):
            from fermion._neutrino2.profiles import parse_ctx_tokens

            try:
                hand = parse_ctx_tokens(x[6:] if "=" in x else next(it, ""))
            except ValueError:
                hand = 0
            if not hand or not 8192 <= hand <= 131072:
                raise SystemExit("--ctx は 8192 から 131072 までの数で決めてください (例: --ctx 65536)。")
        else:
            out.append(x)
    return out, hand


def main() -> None:
    name = os.environ.get("N2_PLAN", "full")
    if name not in PLANS:
        raise SystemExit(f"N2_PLAN は {' / '.join(PLANS)} のどれかです: {name!r}")
    plan, args = PLANS[name]
    import n2gpu

    n2gpu.choose()                       # CUDA_VISIBLE_DEVICES が空のときだけ、使う GPU を決める
    floor = int(os.environ.get("N2P_CTX_MIN") or 0)      # 手で決めた下限
    for k, v in {**ENV, **plan}.items():
        os.environ.setdefault(k, v)
    extra = sys.argv[1:]
    has = lambda *f: any(x == n or x.startswith(n + "=") for x in extra for n in f)
    if has("--parallel"):
        raise SystemExit("並列数は 1 に決まっています。")
    import n2mem
    import n2plan

    extra, hand = hand_ctx(extra)
    n2plan.install()
    n2plan.hook_server()
    kv = next((x.split("=")[-1] if "=" in x else (extra + [""])[i + 1] for i, x in enumerate(extra) if x.split("=")[0] in ("--kv", "--kv-mode")), args[1] if len(args) > 1 else "")
    ctx = n2mem.choose(name, kv, int(CTX.get(name, "131072")), floor, hand)      # VRAM の空きに載る長さ
    os.environ["N2P_CTX_MIN"] = str(ctx)                                        # エンジンが、これより勝手に縮めないように
    argv = ["fermion", "serve", "neutrino-2", "--parallel", "1", "--ctx", str(ctx)]
    if not has("--host"):
        argv += ["--host", "127.0.0.1"]
    if has("--kv", "--kv-mode"):
        args = [x for x in args if x not in ("--kv", "--kv-mode", "fkv5", "4bit")]
    sys.argv = argv + args + extra
    from fermion.cli import main as fermion_main

    fermion_main()


if __name__ == "__main__":
    main()
