"""注意のカーネルの速い版。fastpf/attn の Attn に付けて使う。入出力の番地と形、計算結果のビットは attn と同じ。

  attach(t.attn)      attn.install(rt) のあとに呼ぶ。t.attn の物はそのままで、カーネルの呼び出し (Attn.k.attn) だけを差し替える。
  detach(t.attn)      attn に戻す。相対位置の表も返す。
問い合わせを一部の行だけにする形 (docs/ENGINE.md の Last pass): c.r0 行目から c.n 行だけを計算する (無ければ全部)。
  q、rs、sink は r0 行目から読み、attn の r0 行目から書く。K と V の量子化と、環・fkv5 への書き込みは全行のまま (attn のコード)。
  属性 rows = 128: pos0 + r0 を、ブロックの先頭のタイルから 128 行ごとの境目に置けば、全行のときと同じビットになる。
カーネル (attn3.cu):
  attn3     1 ブロック = 3 ヘッド x 64 問い合わせ。スライド窓も全体もこれ 1 つ
  relfrag   相対位置の表 [1024, 16] を行列演算の断片の並びに直す。層ごとに 1 回、attach のとき
VRAM: 層の数 x 38,912 B (24 層で 0.9 MiB)。
"""
from __future__ import annotations
import ctypes as C
try: from . import acu as cu
except ImportError: import acu as cu
P64, I32, F32 = C.c_uint64, C.c_int, C.c_float
RF = 76 * 512          # 相対位置の表 1 層分 (断片の並び)
def old_wins(nq, sm):
    """全体の注意で、64 問い合わせのまとまりが nq 個のとき、attn のカーネル (1 ヘッド x 128 問い合わせずつ配る) のほうが速いか。
    ここの版は 3 ヘッド x 64 問い合わせずつなので、短いブロックでは SM が余る。SM に何巡で配り終わるかで決める。36 SM では、測って決めた 1、2、5、6 になる。"""
    r = -(-8 * nq // sm); return r <= 2 and 2 * -(-24 * ((nq + 1) // 2) // sm) < 3 * r
ROW = dict(q=6144, rs=1536, sink=48, out=6144)          # 1 行のバイト数


class Args(C.Structure):
    _fields_ = [(n, P64) for n in "q rs rel sink kv out sums bal".split()] + [(n, I32) for n in "stride tile0 S q0 t_lo t_hi window first last nq qb".split()] + [("scale", F32), ("nul", I32)]


def groups(q0, S): return (q0 + S - 1) // 64 - q0 // 64 + 1


class Kern3:
    def __init__(s, defs=(), sm=36): s.m, s.sm = cu.Module(cu.build("attn3.cu", defs)), sm
    def relfrag(s, rel, dst): s.m.run("relfrag", (RF // 512, 1), 32, [P64(rel), P64(dst)])

    def attn(s, rel, rows=None, old=None, k_lo=0, stat=0, eps=0., **kw):
        """引数は attn の Kern.attn と同じ。rel は (元の表, relfrag が作った表)、rows = (先頭の行, 行数)、old = attn の Kern.attn。"""
        qb = kw["q0"] // 64
        if rows:
            i, n = rows; assert 0 <= i and 0 < n and i + n <= kw["S"], (rows, kw["S"]); kw.update({k: kw[k] + i * b for k, b in ROW.items()}, S=n, q0=kw["q0"] + i)
        nq = groups(kw["q0"], kw["S"])
        if old and not kw["window"] and old_wins(nq, s.sm) and not (kw["q0"] // 64 - qb) & 1: return old(rel=rel[0], k_lo=k_lo, stat=stat, eps=eps, **kw)      # 組の境目が全行のときと合うときだけ
        s.m.run("attn3", (nq, 8), 384, [Args(rel=rel[1], nq=nq, qb=qb, **kw)])


class Fast:
    def __init__(s, A):
        s.k, s.old, s.rows, s.cls, t = Kern3(sm=A.t.nsm), A.k.attn, None, type(A), A.t
        L = sorted({int(x["relT"]) for x in t.w.layers}); p = t.alloc(len(L) * RF); s.buf = t.bufs[-1]; s.tab = {r: p + i * RF for i, r in enumerate(L)}
        for r, d in s.tab.items(): s.k.relfrag(r, d)
        t.lib.n2rt_sync()
    def attn(s, rel, **kw): s.k.attn(rel=(rel, s.tab[int(rel)]), rows=s.rows, old=s.old, **kw)


def attach(A):
    assert "fast3" not in A.__dict__, "もう付いている"; f = Fast(A)

    class Attn3(f.cls):
        rows = 128          # まとめて計算する問い合わせの数 (幹が短縮した最後のパスの境目を決めるのに使う)

        def __call__(s, t, c):
            r0, n = getattr(c, "r0", 0), getattr(c, "n", c.S); f.rows = None if (r0, n) == (0, c.S) else (r0, n)
            try: super().__call__(t, c)
            finally: f.rows = None
    A.fast3, A.k.attn, A.__class__ = f, f.attn, Attn3; return f


def detach(A):
    f = A.__dict__.pop("fast3"); A.k.attn, A.__class__ = f.old, f.cls; A.t.lib.n2rt_sync()
    if f.buf in A.t.bufs: A.t.bufs.remove(f.buf); f.buf.free()
