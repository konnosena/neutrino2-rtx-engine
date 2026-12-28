"""思考なし (effort none) のとき、答えが 2 回続けて出るのを止めるモジュール。

使い方: モデルの読み込み後に n2once.install(rt) を 1 回呼ぶ (n2plan.after_load から、環境変数 N2_ONCE=1 のとき)。

原因: モデルは答えのメッセージを閉じた後、終わりの印 (200006) ではなく、次のメッセージの見出し (200001) を出すことがある。
  思考の予算が 0 だと、標準の check_thinking_budget がその思考を閉じて本文を始めさせるので、同じ答えがもう 1 回出る。
対策: rt.generate_stream だけを包む。中身のある本文が <|end_message|> で閉じ、次が <|message_model|> なら、そこで終える。
  - この時点で <|message_model|> はまだ KV に入っていない。終わりの印が出たときと同じ状態になる。
  - 止めるときも、利用者が途中で切ったときも、標準のジェネレーターを close() する (サーバーが停止文字列で止めるときと同じ)。
  - 本文が空 (空白だけ) のメッセージでは止めない。
  - 思考あり、またはツール付きの要求は、標準のジェネレーターをそのまま返す。
止めた回数は rt._n2once["stops"] で見られる。
"""
from __future__ import annotations

import functools
import inspect
import sys

MODEL, TEXT, THINK, END = 200001, 200004, 200008, 200010
NAMES = {MODEL: "<|message_model|>", TEXT: "<|content_text|>", THINK: "<|content_thinking|>", END: "<|end_message|>"}
ARGS = ("prompt_ids", "max_tokens", "temperature", "top_p", "thinking_budget")


def _open_text(tok, ids):
    """プロンプトの終わりが本文の途中か、その本文にもう中身があるか。"""
    i = next((i for i in range(len(ids) - 1, -1, -1) if ids[i] >= 200000), -1)
    if i < 0 or ids[i] != TEXT:
        return False, False
    rest = list(ids[i + 1:])
    return True, bool(rest and tok.decode(rest).strip())


def _once(stream, in_text, full, stat):
    """stream をそのまま流し、2 つ目のメッセージが始まる所で終える。in_text = 本文の中、full = その本文に中身がある。"""
    closed = False              # 直前のトークンが、中身のある本文を閉じた
    try:
        for item in stream:
            t = int(item[0])
            if closed and t == MODEL:
                stat["stops"] += 1
                return
            closed = t == END and in_text and full
            if t == TEXT:
                in_text, full = True, False
            elif t in stat["heads"]:
                in_text = False
            elif in_text and not full:
                full = bool(item[1].strip())
            yield item
    finally:
        stream.close()          # ロックを放し、エンジンの記録を <|end_message|> までにそろえる


def install(rt) -> bool:
    """rt (ColliderRuntime) の generate_stream を包む。想定と違うときは何も変えず False を返す。"""
    try:
        if getattr(rt, "_n2once", None) is not None:
            return True
        orig, tid = rt.generate_stream, rt.tok.tok.token_to_id
        sig = inspect.signature(orig)
        if tuple(sig.parameters)[:5] != ARGS or "tools_present" not in sig.parameters or not inspect.isgeneratorfunction(orig):
            raise RuntimeError(f"generate_stream の形が違います {sig}")
        bad = {n: tid(n) for i, n in NAMES.items() if tid(n) != i}
        if bad or MODEL in rt.tok.eos_ids or END in rt.tok.eos_ids:
            raise RuntimeError(f"トークンの番号が違います {bad or rt.tok.eos_ids}")
        # 本文を終わらせる見出し (StreamParser と同じ)
        stat = {"stops": 0, "heads": frozenset({MODEL, THINK, END, tid("<|content_invoke_tool_json|>")} - {None})}

        @functools.wraps(orig)
        def generate_stream(*a, **k):
            stream = orig(*a, **k)
            p = sig.bind(*a, **k).arguments
            budget = p.get("thinking_budget")
            if budget is None or budget > 0 or p.get("tools_present"):
                return stream
            return _once(stream, *_open_text(rt.tok, p["prompt_ids"]), stat)

        rt.generate_stream, rt._n2once = generate_stream, stat
    except Exception as exc:
        print(f"[n2once] 使わずに続行します: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return False
    print("[n2once] 有効: 思考なしの答えは 1 回で終えます", file=sys.stderr, flush=True)
    return True
