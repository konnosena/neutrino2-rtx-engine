"""サーバーで要求が届いてから GPU が動き始めるまでの時間を縮めるモジュール。結果 (トークン列、答え) は変わらない。

使い方: モデルの読み込み後に n2front.install(rt) を 1 回呼ぶ (n2plan.after_load の最後、n2rewind と n2once の後)。N2_FRONT=0 で何もしない。

1. トークン化 (N2_FRONT_TOK=0 で標準に戻る)
   長い文章を、結果が変わらない場所で区切り、並列に数える (8K トークンで 6.5 → 1 ms、32K で 25 → 4 ms)。
   数えた区切りは覚えておき、次のターンで同じ前半が来たら使い回す。
   区切ってよいのは「改行の直後で、次が空白でも / でもない文字」の前だけ。tokenizer.json の Split の正規表現で、改行を含む一致は
     ` ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*`、`\\s*[\\r\\n]+`、`\\s+(?!\\S)`、`\\s+` の 4 つで、どれも改行の後に続けられるのは空白か / だけ。
     空白の並びが改行で終わるときは `\\s*[\\r\\n]+` が先に全体と一致するので、`(?!\\S)` の先読みも結果に関わらない。
     特別なトークン (<|...|>) は改行を含まない。正規化はなし。前提が違う tokenizer なら使わない。
2. 巻き戻し点の転送 (N2_FRONT_GO=0 で標準に戻る)
   n2rewind は、答えが終わってから 15 ms の見回り 2 回分だけ待って RAM への転送を始める。続けて次の要求が来ると、その終わりを待つ。
   答えの終わりは generate_stream の終わりで分かるので、そこですぐ始めさせる。
3. 巻き戻し点の RAM の用意 (N2_FRONT_RAM=0 で標準に戻る)
   1 点に 194 MB + 8,192 トークンごとに 57 MB の固定 RAM が要る。新しく確保すると約 25 ms かかり、続けて来た次の要求がそれを待つ。
   GPU の計算中に確保すると、計算がその分だけ止まる (Windows、実測で 23 ms)。だから、答えが終わって 0.3 秒以上、次の要求が来ないときに、
   SPARE 件分を先に確保しておく (N2_FRONT_SPARE、既定 4 件で約 1.2 GB。上限は n2rewind の N2RW_RAM_GB のまま)。
   上限の近くでは確保しない (n2rewind の動作のまま)。捨てる会話を選ぶ計算 (約 5 ms) を GPU の計算中に移す案は、全体が縮まなかったので入れていない。
"""
from __future__ import annotations

import functools
import os
import re
import sys
import threading
from collections import OrderedDict

ON = {"tok": True, "go": True, "ram": True}      # 個々の切り替え (N2_FRONT_TOK / GO / RAM)
CUT = re.compile("(?<=\\n)(?=[!-.0-~\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fa5])")      # 区切ってよい場所。/ と空白は除く
SPLIT = "2d1b8dc11e89af71459b36004f698ab3693f59fd84f63e8ec2b49564ab857420"      # tokenizer.json の Split の正規表現の SHA-256 (上の説明が成り立つ物だけを通す)
STEP, MIN = 1500, 3000             # 区切りの長さと、区切り始める長さ (文字)
KEEP = 4 << 20                     # 覚えておく文字数の合計
SPARE = int(os.environ.get("N2_FRONT_SPARE", "4"))
IDLE = 0.3                         # 答えが終わってから、固定 RAM の確保を始めるまでの秒数


class _Ids:
    __slots__ = ("ids",)

    def __init__(self, ids):
        self.ids = ids


class Tok:
    """tokenizers.Tokenizer の代わり。encode の長い文章だけを速くし、ほかはそのまま渡す。"""

    def __init__(self, tok):
        self._t, self._c, self._n, self._lk = tok, OrderedDict(), 0, threading.Lock()

    def __getattr__(self, k):
        return getattr(self._t, k)

    def encode(self, text, *a, **k):
        if not ON["tok"] or a or not isinstance(text, str) or len(text) < MIN or set(k) - {"add_special_tokens"}:
            return self._t.encode(text, *a, **k)
        return _Ids(self.fast(text))

    def fast(self, text):
        parts, a, n = [], 0, len(text)
        while n - a > STEP:
            m = CUT.search(text, a + STEP)
            if m is None:
                break
            parts.append(text[a:m.start()])
            a = m.start()
        parts.append(text[a:])
        c = self._c
        with self._lk:
            got = [c.get(p) for p in parts]
            for p, g in zip(parts, got):
                if g is not None:
                    c.move_to_end(p)
        new = [i for i, g in enumerate(got) if g is None]
        if new:
            for i, e in zip(new, self._t.encode_batch_fast([parts[i] for i in new], add_special_tokens=False)):
                got[i] = e.ids
            with self._lk:
                for i in new[:-1] if new[-1] == len(parts) - 1 else new:      # 最後の区切りは、次のターンで伸びるので覚えない
                    if parts[i] not in c:
                        c[parts[i]] = got[i]
                        self._n += len(parts[i])
                while self._n > KEEP:
                    self._n -= len(c.popitem(last=False)[0])
        out = []
        for g in got:
            out += g
        return out


def _why_not(tok):
    """前提が違えば理由を返す。"""
    import hashlib
    import json

    j = json.loads(tok.to_str())
    ps = (j.get("pre_tokenizer") or {}).get("pretokenizers") or [{}]
    if j.get("normalizer") or j.get("truncation") or j.get("padding"):
        return "正規化・切り詰め・詰め物がある"
    if [p.get("type") for p in ps] != ["Split", "ByteLevel"] or hashlib.sha256(str((ps[0].get("pattern") or {}).get("Regex")).encode()).hexdigest() != SPLIT or ps[1].get("use_regex") or ps[1].get("add_prefix_space"):
        return "区切りの正規表現が違う"
    if any("\n" in t["content"] or t["lstrip"] or t["rstrip"] or t["single_word"] or t["normalized"] for t in j["added_tokens"]):
        return "特別なトークンの形が違う"
    if (j.get("post_processor") or {}).get("type") != "ByteLevel" or j["model"].get("dropout"):
        return "後処理かモデルが違う"


def _flush(rt):
    """GPU が空いていれば、待っている巻き戻し点の転送をすぐ始めさせる。"""
    j = getattr(getattr(rt, "_n2rewind", None), "job", None)
    if ON["go"] and j is not None:
        j.go.set()


class _Ram:
    """n2rewind の固定 RAM の先回り。"""

    def __init__(self, rw):
        self.rw, self.busy, self.lk, self.ev = rw, False, threading.Lock(), threading.Event()
        threading.Thread(target=self._run, name="n2front", daemon=True).start()

    def _off(self, exc):
        ON["ram"] = False
        print(f"[n2front] 固定 RAM の用意をやめます: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def begin(self):
        with self.lk:                             # 確保の途中なら、その 1 個が終わるのを待つ
            self.busy = True

    def end(self):
        self.busy = False
        self.ev.set()

    def _run(self):
        while True:
            self.ev.wait()
            self.ev.clear()
            if self.ev.wait(IDLE):                # その間に別の要求が終わった: 数え直す
                self.ev.set()
                continue
            try:
                while ON["ram"] and self._one():
                    pass
            except Exception as exc:
                self._off(exc)

    def _one(self):
        """足りない大きさを 1 個だけ確保する。もう要らないか、要求が来ていれば False。"""
        rw = self.rw
        with self.lk:
            j, pool = rw.job, rw.pool
            if self.busy or pool.closed or rw.stage is None or not rw.glob:
                return False
            if j is not None and j.th.is_alive():      # まだ送っている
                self.ev.set()
                return False
            room = rw.max_ram - 2 * (rw.point_b + rw.chunk_b)      # 上限いっぱいまで埋めると、大きさが合わないときに空きを全部解放することになる (遅い)
            for k, n in ((rw.point_b, SPARE), (rw.chunk_b, 2 * SPARE)):
                if len(pool.free.get(k, ())) < n and pool.total + k <= room:
                    rw.gpu.bind()
                    b = rw.R.PinnedHostBuffer(rw.lib, k)
                    pool.total += k
                    pool.free.setdefault(k, []).append(b)
                    return True
        return False


def install(rt) -> bool:
    if os.environ.get("N2_FRONT", "1") == "0" or getattr(rt, "_n2front", None):
        return bool(getattr(rt, "_n2front", None))
    ON.update({k: os.environ.get("N2_FRONT_" + k.upper(), "1") != "0" for k in ON})
    try:
        why = _why_not(rt.tok.tok)
        if why:
            print(f"[n2front] トークン化は標準のまま使います: {why}", file=sys.stderr, flush=True)
        else:
            rt.tok.tok = Tok(rt.tok.tok)
        rw = getattr(rt, "_n2rewind", None)
        ram = _Ram(rw) if getattr(rw, "gpu", None) is not None else None
        orig = rt.generate_stream

        @functools.wraps(orig)
        def generate_stream(*a, **k):
            it = orig(*a, **k)
            if ram is not None:
                ram.begin()
            try:
                yield from it
            finally:
                it.close()
                _flush(rt)
                if ram is not None:
                    ram.end()

        rt.generate_stream, rt._n2front = generate_stream, True
    except Exception as exc:
        print(f"[n2front] 使わずに続行します: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return False
    print(f"[n2front] 有効 {ON}", file=sys.stderr, flush=True)
    return True
