"""Neutrino-2 (NVIDIA エンジン) に、過去の文章からの「コピー下書き」を外から足すモジュール。

会話 (プロンプト + 出力) に同じトークン列が前にあれば、その続きを下書きとして出す。
採否はエンジンの検証 (n2_verify) が決めるので、出力は変わらない。

使い方
  1) ヘッドなし (VRAM 節約): モデルを読む前に prepare()、読んだ後に install(rt)
       エンジンには従来どおり spec_path を渡す (ヘッドの重みは読まない)。
  2) ニューラルヘッドと併用: 読んだ後に install(rt) だけ
状態は engine.copy_stats で見られる。`python n2copy.py` で CPU だけの自己テスト。
"""
from __future__ import annotations

import os
import time

# 検証の行数は 4 / 8 / 12 / 16 だけ使う (幅ごとに GPU メモリを 4-6 MiB 使うため)。下書きは行数 - 1
LEVELS = (3, 7, 11, 15)


class History:
    """トークン履歴と n-gram の逆引き。1 トークンずつ足せる。"""

    CHAIN = 8    # 調べる候補の数
    BACK = 48    # 一致の長さを数える上限

    def __init__(self, sizes=(8, 4)):
        self.sizes = tuple(sorted(sizes, reverse=True))
        self.clear()

    def clear(self):
        self.t = []
        self.last = [{} for _ in self.sizes]   # n-gram -> 最後に現れた終わりの位置
        self.prev = [[] for _ in self.sizes]   # 位置ごとの、1 つ前の出現 (-1 = なし)

    def __len__(self):
        return len(self.t)

    def extend(self, toks):
        t = self.t
        e0 = len(t)
        t.extend(int(x) for x in toks)
        for n, last, prev in zip(self.sizes, self.last, self.prev):
            for e in range(e0 + 1, len(t) + 1):
                if e < n:
                    prev.append(-1)
                    continue
                key = hash(tuple(t[e - n:e]))
                prev.append(last.get(key, -1))
                last[key] = e

    def match_len(self, src: int) -> int:
        """src の直前と末尾が、何トークン一致しているか。"""
        t, e, m = self.t, len(self.t), 0
        lim = min(self.BACK, src)
        while m < lim and t[src - 1 - m] == t[e - 1 - m]:
            m += 1
        return m

    def find(self):
        """末尾と最も長く一致する過去の位置 (続きの先頭, 一致長)。無ければ (-1, 0)。"""
        e = len(self.t)
        best, bm = -1, 0
        for n, prev in zip(self.sizes, self.prev):
            c, i = (prev[e - 1] if e else -1), 0
            while c > 0 and i < self.CHAIN:
                m = self.match_len(c)
                if m >= n and m > bm:
                    best, bm = c, m
                    if bm >= self.BACK:
                        break
                c, i = prev[c - 1], i + 1
            if best >= 0:
                break
        return best, bm

    def near(self, pos: int, need: int, back: int = 8, ahead: int = 40):
        """pos の近くで、末尾の need トークン以上と一致する位置。編集で外れた後の復帰に使う。"""
        e = len(self.t)
        best, bm, bd = -1, 0, 1 << 30
        for s in range(max(need, pos - back), min(e, pos + ahead)):
            m = self.match_len(s)
            if m >= need and (m > bm or (m == bm and abs(s - pos) < bd)):
                best, bm, bd = s, m, abs(s - pos)
        return best, bm

    def take(self, src: int, k: int):
        """src から k トークン。履歴の端を越えたら、写した分をさらに写す (繰り返し)。"""
        t, e = self.t, len(self.t)
        d = t[src:src + k]
        while len(d) < k:
            d.append(d[src + len(d) - e])
        return d


class CopyPolicy:
    """いつ、何トークン写すかを決める。"""

    def __init__(self, headless: bool):
        self.h = History((8, 4) if headless else (8,))
        self.headless = headless
        self.near_need = 2 if headless else 3
        self.enabled = True    # False で一時的に止められる
        self.valid = True
        self.stats = {"blocks": 0, "drafted": 0, "accepted": 0, "first_miss": 0, "near": 0, "lookups": 0, "lookup_ms": 0.0}
        self.reset()

    def reset(self):
        self.h.clear()
        self.prompt_end = 0
        self.valid = True
        self.cur = None        # 結果待ちの下書き (位置, 下書き, src, 段, 種類)
        self.follow = -1       # 前回が全部当たったときの続きの位置
        self.level = 0
        self.lost, self.lost_ttl, self.run = -1, 0, 0
        self.pause = {}        # 種類 -> (残り, 次の長さ)
        self.hit = 1.0         # 当たった割合の移動平均 (ヘッド併用時だけ使う)

    def settle(self):
        """前回の下書きの結果を履歴と照らす。"""
        if self.cur is None:
            return
        pos, d, src, lev, kind = self.cur
        self.cur = None
        got = self.h.t[pos + 1:pos + 1 + len(d)]
        ok = 0
        while ok < len(got) and got[ok] == d[ok]:
            ok += 1
        s = self.stats
        s["blocks"] += 1
        s["drafted"] += len(d)
        s["accepted"] += ok
        self.run += ok
        self.hit += 0.2 * (ok / len(d) - self.hit)
        if ok == len(d):
            self.pause.pop(kind, None)
            self.level = min(lev + 1, len(LEVELS) - 1)
            self.follow = src + ok + 1
            return
        self.follow = -1
        self.level = 0
        if self.run >= 12:      # 長く写せていた: 外れた場所の近くで復帰を狙う
            self.lost, self.lost_ttl = src + ok, 24
        self.run = 0
        if ok == 0:             # 1 個目から外れ: 1, 2, 4 ... 64 回休む
            s["first_miss"] += 1
            n = self.pause.get(kind, (0, 1))[1]
            self.pause[kind] = (n, min(64, n * 2))
        else:
            self.pause.pop(kind, None)

    def _resting(self, kind) -> bool:
        left, nxt = self.pause.get(kind, (0, 1))
        if left <= 0:
            return False
        self.pause[kind] = (left - 1, nxt)
        return True

    def propose(self, room: int = 1 << 30):
        """次に写すトークン列。写さないときは None。"""
        h = self.h
        e = len(h)
        if not self.enabled or not self.valid or e < 4:
            return None
        if not self.headless and self.hit < 0.65:       # 当たりが悪い間はヘッドに任せ、時々試す
            self.hit += 0.01
            self.follow = -1
            return None
        src, lev, kind = -1, 0, "long"
        f, self.follow = self.follow, -1
        if 0 < f < e and h.t[f - 1] == h.t[e - 1]:      # 前回の続き
            src, lev = f, self.level
        if src < 0:
            self.run = 0
            if self.lost_ttl > 0:
                self.lost_ttl -= 1
                c, m = h.near(self.lost, self.near_need)
                if c >= 0 and not self._resting("near"):
                    src, lev, kind = c, (0 if m < 4 else 1 if m < 12 else 2), "near"
                    self.stats["near"] += 1
        if src < 0:
            c, m = h.find()
            if c >= 0:
                need = 8 if c <= self.prompt_end else 12
                if m >= need:
                    kind, lev = "long", (1 if m < 16 else 2 if m < 32 else 3)
                elif self.headless:
                    kind, lev = "short", 0
                else:
                    c = -1
                if c >= 0 and not self._resting(kind):
                    src = c
        if src < 0:
            return None
        k = LEVELS[lev]
        while k > room and lev > 0:
            lev -= 1
            k = LEVELS[lev]
        if k > room:
            return None
        d = h.take(src, k)
        self.cur = (e - 1, d, src, lev, kind)
        return d


class NoHead:
    """ドラフトヘッドの代わり。重みを読まず、GPU メモリも使わない。"""

    is_copy_stub = True
    windows = [0]
    ctx_len = 0
    _tree_ready = True

    def __init__(self, path, weights, max_steps=8, sub_vocab=None, turing=False, **_):
        self.K = int(max_steps)

    def _capture(self, *a, **k):
        pass

    _capture_tree = _tree_setup = reset = restore = append_ctx_ptr = close = _capture

    def snapshot(self):
        return {}

    def draft(self, tok, pos, k):
        return [int(tok)] * k

    def tree_step_w(self, toks, *a):
        import numpy as np
        return np.zeros((len(toks), 8), np.int32), np.full((len(toks), 8), 0.01, np.float32)


def prepare() -> None:
    """ヘッドなしで使う準備。エンジンを作る前に 1 回呼ぶ。"""
    from fermion._neutrino2._gpu import _draft
    from fermion._neutrino2._gpu.backend import GpuNativeEngine as G

    os.environ["N2P_SPEC"] = "1"       # リング 2048 を確保させる (検証に必要)
    os.environ["N2P_DRAFT_GB"] = "0"   # ヘッドの見積もりは 0
    if getattr(G, "_n2copy_ready", False):
        return
    _draft.DraftHead = NoHead
    orig = G._spec_setup

    def setup(self, path):
        # 起動時の計測は幅ごとに検証グラフを作り約 170 MiB 使う。呼び出しだけ素通りさせる
        lib = self.lib
        keep = {n: getattr(lib, n) for n in ("n2_verify", "n2_verify_tree")}
        try:
            for n in keep:
                setattr(lib, n, lambda *a: 0)
            orig(self, path)
        finally:
            for n, f in keep.items():
                setattr(lib, n, f)

    G._spec_setup = setup
    G._n2copy_ready = True


def install(target) -> bool:
    """コピー下書きを有効にする。target は ColliderRuntime か GpuNativeEngine。"""
    e = getattr(target, "engine", target)
    if getattr(e, "copy_policy", None) is not None:
        return True
    head = getattr(e, "_draft", None)
    if head is None or not hasattr(e, "_choose_k"):
        print("[n2copy] 下書きの検証が使えない構成です (prepare() か、ヘッドの読み込みが必要)。コピー下書きは無効です。", flush=True)
        return False
    headless = bool(getattr(head, "is_copy_stub", False))
    p = CopyPolicy(headless)
    e.copy_policy, e.copy_stats = p, p.stats
    o_step, o_pre, o_reset, o_choose, o_draft = e.step_token, e.prefill_tokens, e.reset_cache, e._choose_k, head.draft
    nest = [0]
    max_seq = int(e.max_seq)
    # コピーの結果でヘッドの学習値を汚さない
    KEEP = ("_acc_d", "_alpha", "_t_draft", "_last_k", "_full_acc", "_low_gain_streak", "_since_probe", "_skip_cd", "_skip_streak",
            "_cal_acc", "_cal_pred", "_cal_hi_acc", "_cal_hi_pred")
    saved: dict = {}

    def track(fn, toks, prompt, a, k):
        if nest[0]:
            return fn(*a, **k)
        if prompt and p.valid and int(e.get_pos()) != len(p.h):
            p.valid = False
        p.h.extend(toks)
        nest[0] = 1
        try:
            return fn(*a, **k)
        except BaseException:
            p.valid = False
            raise
        finally:
            nest[0] = 0

    def step_token(tok, *a, **k):
        return track(o_step, (tok,), False, (tok, *a), k)

    def prefill_tokens(ids, *a, **k):
        p.settle()
        p.follow = -1
        r = track(o_pre, ids, True, (ids, *a), k)
        if p.valid and int(e.get_pos()) != len(p.h):
            p.valid = False
        p.prompt_end = len(p.h)
        return r

    def reset_cache(*a, **k):
        r = o_reset(*a, **k)
        if not nest[0]:
            p.reset()
        return r

    def choose_k():
        t0 = time.perf_counter()
        p.settle()
        if saved:
            for n, v in saved.items():
                setattr(e, n, v)
            saved.clear()
        d = p.propose(max_seq - len(p.h) - 1)
        s = p.stats
        s["lookups"] += 1
        s["lookup_ms"] += (time.perf_counter() - t0) * 1e3
        if d is None:
            return 0 if headless else o_choose()
        if not headless:
            for n in KEEP:
                if hasattr(e, n):
                    v = getattr(e, n)
                    saved[n] = list(v) if isinstance(v, list) else v
        return len(d)

    def draft(tok, pos, k):
        c = p.cur
        if c is not None:
            if c[0] == int(pos) and p.h.t[-1] == int(tok) and len(p.h) == int(pos) + 1:
                return list(c[1][:k])
            p.cur, p.valid = None, False      # 位置がずれた: 次の reset まで使わない
        return o_draft(tok, pos, k)

    e.step_token, e.prefill_tokens, e.reset_cache, e._choose_k = step_token, prefill_tokens, reset_cache, choose_k
    head.draft = draft
    if headless:
        # ヘッド用の中間値の保存は要らない
        e._ctx_add_ptr = lambda *a: None
        e._ctx_flush = lambda: None
    if hasattr(e, "snapshot_save"):
        slots: dict = {}
        o_save, o_rest = e.snapshot_save, e.snapshot_restore

        def snapshot_save(slot, *a, **k):
            r = o_save(slot, *a, **k)
            if r:
                slots[slot] = (list(p.h.t), p.valid)
            return r

        def snapshot_restore(slot):
            r = o_rest(slot)
            if r:
                p.reset()
                t, ok = slots.get(slot, ([], False))
                p.h.extend(t)
                p.prompt_end = len(t)
                p.valid = ok and int(e.get_pos()) == len(t)
            return r

        e.snapshot_save, e.snapshot_restore = snapshot_save, snapshot_restore
    if int(e.get_pos()) != 0:
        p.valid = False       # 途中からの取り付け: 次の reset から有効
    print(f"[n2copy] コピー下書き: 有効 ({'ヘッドなし' if headless else 'ヘッド併用'})", flush=True)
    return True


# ---------- 自己テスト (CPU のみ) ----------
class _FakeEngine:
    """本物と同じ順番で _choose_k → draft → 検証 → commit を行う模型。正解の列は script。"""

    class Head:
        is_copy_stub = True

        def draft(self, tok, pos, k):
            raise AssertionError("ヘッドなしで draft が呼ばれた")

    def __init__(self, script):
        self.script, self.max_seq, self._draft = script, 100000, self.Head()
        self.pos, self.pend, self.steps = 0, None, 0

    def get_pos(self):
        return self.pos

    def reset_cache(self):
        self.pos, self.pend = 0, None

    def prefill_tokens(self, ids, need_logits=True):
        self.pos += len(ids)
        self.pend = None
        return self.script[self.pos], None

    def _choose_k(self):
        return 0

    def step_token(self, tok, need_logits=True, sample_t=None):
        assert tok == self.script[self.pos]
        if self.pend and self.pend[0] == tok:
            self.pend.pop(0)
        else:
            self.pend = None
            self.steps += 1
            k = self._choose_k()
            if k:
                d = self._draft.draft(tok, self.pos, k)
                assert len(d) == k
                self.pend = [x for x in d]
        self.pos += 1
        nxt = self.script[self.pos]
        if self.pend and self.pend[0] != nxt:
            self.pend = None
        return nxt, None


def _selftest():
    import random

    rnd = random.Random(1)
    # 索引: 総当たりと同じ答えになるか
    h = History((8, 4))
    seq = [rnd.randrange(6) for _ in range(3000)]
    for i, x in enumerate(seq):
        h.extend((x,))
        s, m = h.find()
        if s >= 0:
            assert s <= i and h.t[s - 4:s] == h.t[-4:] and m == h.match_len(s)
        elif i > 8:
            tail = seq[i - 3:i + 1]
            assert not any(seq[j:j + 4] == tail for j in range(i - 3))
    a, b = History(), History()
    a.extend(seq)
    for x in seq:
        b.extend((x,))
    assert a.prev == b.prev and a.last == b.last
    h = History(); h.extend([1, 2, 3, 1, 2, 3])
    assert h.take(3, 7) == [1, 2, 3, 1, 2, 3, 1]

    # ファイル全体の編集: 1,500 トークンを数か所だけ変えて写す
    src = [rnd.randrange(50, 5000) for _ in range(1500)]
    out = list(src)
    out[300] = 7
    del out[700:705]
    out[1100:1100] = [8, 9, 10, 11]
    prompt = [1] + src + [2, 3]
    e = _FakeEngine(prompt + out + [4, 5, 6])
    assert install(e) and install(e)
    for _ in range(2):          # 2 回目は reset 後も正しいか
        e.reset_cache(); e.steps = 0
        tok, _x = e.prefill_tokens(prompt)
        n = 0
        while n < len(out) + 1:
            tok, _x = e.step_token(tok); n += 1
        assert e.copy_policy.valid and len(e.copy_policy.h) == e.pos
    tau = n / e.steps
    print(f"編集: {n} トークン / {e.steps} ステップ = {tau:.1f}", e.copy_stats)
    assert tau > 9

    # 繰り返しのない文章: ほとんど無駄打ちしない
    pr = [rnd.randrange(200000) for _ in range(500)]
    e = _FakeEngine(pr + [rnd.randrange(200000) for _ in range(1001)]); install(e)
    tok, _x = e.prefill_tokens(pr)
    for _ in range(1000):
        tok, _x = e.step_token(tok)
    assert e.copy_stats["blocks"] == 0

    # 紛らわしい短い一致ばかり: 休みの規則で無駄打ちが減るか
    e = _FakeEngine([rnd.randrange(5) for _ in range(4001)]); install(e)
    tok, _x = e.prefill_tokens(e.script[:2000])
    for _ in range(2000):
        tok, _x = e.step_token(tok)
    print("雑音:", e.steps, "ステップ / 2000 トークン", e.copy_stats)

    # 途中の prefill (2 ターン目) と、位置のずれ
    e = _FakeEngine(prompt + out + [4, 5, 6]); install(e)
    e.prefill_tokens(prompt[:100]); e.prefill_tokens(prompt[100:])
    assert e.copy_policy.valid and len(e.copy_policy.h) == len(prompt)
    e.pos += 1
    e.prefill_tokens([1])
    assert not e.copy_policy.valid and e.copy_policy.propose() is None

    # 速さ: 128K の履歴
    h = History()
    big = [rnd.randrange(3000) for _ in range(131072)]
    big[70000:80000] = big[10000:20000]
    t = time.perf_counter(); h.extend(big); t1 = time.perf_counter()
    worst = tot = 0.0
    for i in range(2000):
        q = time.perf_counter(); h.extend((big[10000 + i],)); h.find(); q = time.perf_counter() - q
        worst, tot = max(worst, q), tot + q
    print(f"128K の登録 {t1 - t:.2f} s、1 ステップの検索 平均 {tot / 2000 * 1e6:.0f} us / 最大 {worst * 1e6:.0f} us")
    assert tot / 2000 < 1e-4
    print("自己テスト OK")


if __name__ == "__main__":
    _selftest()
