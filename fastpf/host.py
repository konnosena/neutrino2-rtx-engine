"""1 要求ごとに 1 回かかる CPU の仕事を減らす (GPU の計算には触らない)。_install の最後で install(rt, e, t) を呼ぶ。

1. quiet: runtime の suffix_drafter は、文章の最後の 16,384 トークンの索引を Python で作る (8K で約 20 ms、16K 以上で約 50 ms)。
   これを使うのは runtime 自身の下書きの経路 (use_spec) だけで、CUDA のエンジンでは通らない (has_spec() が偽)。使わない間は作らない。
   使う状態になったら、runtime が自分で作り直す (_generate_stream_impl の "Ensure suffix index is synced")。
2. lazy: コピー下書き (n2copy) の履歴の索引を、読み込みの前ではなく、GPU がブロックを計算している間に作る (Trunk.idle)。
   前の文章と先頭が同じなら、その分の索引は作り直さない。中身は元の History とまったく同じになる。
"""
from __future__ import annotations


def lazy(h):
    """n2copy.History の代わり。トークン列 t はすぐ足し、索引 (last / prev) は sync() まで遅らせる。"""
    H = type(h)
    if getattr(H, "sync", None): return h

    class Lazy(H):
        def __init__(s, sizes): s.base, s.done = None, 0; H.__init__(s, sizes)

        def clear(s):
            """索引は捨てず、どのトークン列の物か (base の先頭 done 個) だけ覚える。"""
            if not hasattr(s, "t"): return H.clear(s)
            if s.base is None: s.base = s.t           # まだ反映していない clear が続いたときは、索引の元の列を残す
            s.t = []

        def extend(s, toks):
            e = len(s.t); s.t.extend(map(int, toks))
            if s.base is None and s.done == e and len(s.t) - e <= 64: s.index()       # 生成中の 1 個ずつは、その場で

        def index(s):
            t, a = s.t, s.done
            for n, last, prev in zip(s.sizes, s.last, s.prev):
                for e in range(a + 1, len(t) + 1):
                    if e < n: prev.append(-1); continue
                    k = hash(tuple(t[e - n:e])); prev.append(last.get(k, -1)); last[k] = e
            s.done = len(t)

        def sync(s):
            """索引を t に合わせる。前の列と違う所から後ろだけを、足した順と逆に取り消してから作る。"""
            b = s.base
            if b is not None:
                t, m, L = s.t, 0, min(s.done, len(s.t))
                while m < L and b[m:m + 4096] == t[m:m + 4096][:len(b) - m] and m + 4096 <= L: m += 4096
                while m < L and b[m] == t[m]: m += 1
                if s.done - m > m + 4096:             # 取り消すほうが多い: 初めから作る
                    s.last, s.prev = [{} for _ in s.sizes], [[] for _ in s.sizes]
                else:
                    for n, last, prev in zip(s.sizes, s.last, s.prev):
                        for e in range(s.done, m, -1):
                            p = prev.pop()
                            if e < n: continue
                            k = hash(tuple(b[e - n:e]))
                            if p < 0: del last[k]
                            else: last[k] = p
                s.done, s.base = (0 if not s.prev[0] else m), None
            if s.done < len(s.t): s.index()

        def find(s): s.sync(); return H.find(s)

    x = Lazy(h.sizes); x.extend(h.t); return x


def quiet(rt):
    d = getattr(rt, "suffix_drafter", None)
    if d is None or "extend" in d.__dict__ or not hasattr(rt.engine, "has_spec"): return
    used = lambda: bool(getattr(rt, "spec_enabled", True) and rt.engine.has_spec()); ex, st = d.extend, d.set_static_prefix
    d.extend = lambda toks: ex(toks) if used() else None
    d.set_static_prefix = lambda toks: st(toks) if used() or not toks else None


def install(rt, e, t):
    quiet(rt); p = getattr(e, "copy_policy", None)
    if p is not None and hasattr(p, "h"): p.h = lazy(p.h); t.idle = p.h.sync
