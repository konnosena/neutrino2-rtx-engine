"""会話の「巻き戻し点」。思考ありでも、毎ターン履歴を読み直さないようにする。

使い方: モデルの読み込み後に n2rewind.install(rt) を 1 回呼ぶ。

原因: エンジンの再利用は 2 通りしかない。
  - 直前の続きそのもの (追加が 40 トークン程度まで) は 1 トークンずつ進める経路で再利用される。
  - それ以外は engine.model.prefix_cache の写しから再開する。写しは KV 全体を VRAM に置く作りで、
    1 件が約 170 MB + 8.4 KB/トークン。8 GB カードの上限 (0 から 190 MB) には入らず、毎回最初から読み直す。
    思考ありでは前ターンの思考が履歴から消えるため、必ずこちらになる。

対策: キャッシュの置き場所だけを差し替える。エンジンの計算には触らない。
  - 後のトークンに上書きされるもの (スライド窓のリング、畳み込みの状態、ドラフトの文脈、logits) を固定 RAM に写す。
  - 全域 KV は 1 トークン単位の追記なので VRAM に残し、差分だけを RAM にも写す。
    別の会話 (タイトル生成など) が VRAM を上書きしても、元の会話へ戻れる。
  - fkv5 (圧縮 KV) は、64 トークンごとに封印されたブロックが追記だけなので、同じように差分だけを RAM に写し、会話の点で共有する。
    点ごとに持つのは、まだ封印されていない生の行 (最大 656 行) と、会話ごとの係数だけ。
    番地はエンジンの構造体から探すので、最初の保存で標準の書き出しと 1 回照合する。合わなければ、全体を書き出す方式に切り替える。
  - RAM への転送は、最初のトークンを待たせないように裏のスレッドで行う (N2RW_ASYNC=0 で、従来どおり終わるまで待つ)。
    すぐ上書きされるもの (conv の状態、fkv5 の生の行、logits。約 25 MB) は、先に VRAM 内の置き場へ退避する。
    環は 2,048 あるので、必要な最後の 1,024 個は 1,024 トークン先まで上書きされない。封印済みブロックは追記だけ。どちらも直接送る。
    送るのは、答えが終わったときか、256 トークン進んだとき。別ストリームで少しずつ送り、デコードの読み出しを待たせない。次の lookup、put、reset、終了は、転送の終わりを待ってから進む。
    点は転送が成功した後に初めて使えるようになり、失敗したら捨てる。環が 1,024 の構成 (vram) と読み込みの途中の点は、従来どおり待つ。
VRAM の増加は約 25 MB (N2RW_ASYNC=0 なら 0)。対応: CUDA・スロット 1・KV が 4bit / fp16 / fkv5。

環境変数: N2RW=0 無効 / N2RW_LOG=1 記録を表示 / N2RW_POINTS 会話ごとの点の数 (既定 6、fkv5 は 4) / N2RW_FKV5=full 共有しない方式
          N2RW_RAM_GB 固定 RAM の上限 (既定 10)。足りなくなると、安く読み直せる短い会話から捨てる
          N2RW_CONVS 会話の数の上限 (既定 64) / N2RW_ASYNC=0 RAM への転送を裏で行わない
"""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

CHUNK = 8192                       # 全域 KV の RAM 側の区切り (トークン数)
FK_ROWS = 656                      # fkv5 の生の行の置き場 (ヘッドごと)
WINDOW = 1024                      # スライド窓の長さ。環がこれより長くても、必要なのは最後のこの数だけ
PACE = 8 << 20                     # 裏の転送の 1 回分。一度に全部送ると、その間の読み出しが転送の後ろで待たされる
HOLD = 256                         # 裏の転送を始めるまでに進めるトークン数。答えがこれより短ければ、終わってから送る
AHEAD = 256                        # デコードが確定位置より先に書き得るトークン数 (下書きの検証は 16 まで)
TOK_TOOL, TOK_MODEL, TOK_TEXT = 200003, 200001, 200004


def _find_fkv5(handle: int, cap: int) -> dict:
    """エンジンの中から fkv5 の 1 パス分の構造体 (24 語) を探す。{パス: u64[24]}。fastpf/attn と同じ探し方。
    並び: i32 [スロット数, cap, ?, cap/64, cap/16, cap, 1, パス, K の種, V の種]、語 5 から GPU の番地。"""
    import ctypes as C

    class MBI(C.Structure):
        _fields_ = [("b", C.c_void_p), ("ab", C.c_void_p), ("ap", C.c_uint32), ("p", C.c_uint16), ("sz", C.c_size_t),
                    ("st", C.c_uint32), ("pr", C.c_uint32), ("ty", C.c_uint32)]

    k = C.WinDLL("kernel32")
    k.VirtualQuery.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]

    def words(p, n):
        m = MBI()
        if not k.VirtualQuery(p, C.byref(m), C.sizeof(m)) or m.st != 0x1000 or m.pr not in (2, 4):
            return None
        n = min(n, m.b + m.sz - p) & ~7
        return np.frombuffer((C.c_char * n).from_address(p), dtype=np.uint64).copy() if n >= 0xC0 else None

    seen, todo, out = set(), [(handle, 0, 1 << 18)], {}
    while todo and len(out) < 8 and len(seen) < 60000:
        p, lv, n = todo.pop(0)
        if p in seen:
            continue
        seen.add(p)
        w = words(p, n)
        if w is None:
            continue
        i = w.view(np.int32)
        for j in np.flatnonzero((i[:-5] == cap // 64) & (i[1:-4] == cap // 16) & (i[2:-3] == cap)):
            a = words(p + int(j) * 4 - 12, 0xC0)
            if a is not None and a.view(np.int32)[1] == cap and 0 <= a.view(np.int32)[7] < 48 and all(int(x) > 1 << 30 for x in a[5:23]):
                out[int(a.view(np.int32)[7])] = a
        if lv < 2:
            todo += [(int(x), lv + 1, 0x4000) for x in w if 1 << 32 < int(x) < 1 << 47 and int(x) % 8 == 0]
    return out


class _Gpu:
    """ドライバー API の小さな包み: 2D コピー、別ストリーム、離れた領域をまとめて VRAM 内へ写すカーネル。"""
    PTX = b""".version 7.0
.target sm_75
.address_size 64
.visible .entry gather(.param .u64 tab) {
  .reg .u32 %r<4>; .reg .u64 %d<5>; .reg .pred %p;
  ld.param.u64 %d0, [tab]; mov.u32 %r0, %ctaid.x; mul.wide.u32 %d1, %r0, 24; add.u64 %d0, %d0, %d1;
  ld.global.u32 %r1, [%d0+16]; mov.u32 %r2, %tid.x; setp.ge.u32 %p, %r2, %r1; @%p bra END;
  ld.global.u64 %d2, [%d0]; ld.global.u64 %d3, [%d0+8]; mul.wide.u32 %d4, %r2, 4; add.u64 %d2, %d2, %d4; add.u64 %d3, %d3, %d4;
  ld.global.u32 %r3, [%d2]; st.global.u32 [%d3], %r3;
END: ret;
}
"""

    def __init__(self):
        import ctypes as C

        class M2(C.Structure):       # CUDA_MEMCPY2D
            _fields_ = [("sx", C.c_size_t), ("sy", C.c_size_t), ("st", C.c_uint), ("sh", C.c_void_p), ("sd", C.c_uint64), ("sa", C.c_void_p), ("sp", C.c_size_t),
                        ("dx", C.c_size_t), ("dy", C.c_size_t), ("dt", C.c_uint), ("dh", C.c_void_p), ("dd", C.c_uint64), ("da", C.c_void_p), ("dp", C.c_size_t),
                        ("w", C.c_size_t), ("h", C.c_size_t)]
        u, vp, u64, sz = C.c_uint, C.c_void_p, C.c_uint64, C.c_size_t
        self.C, self.M2, d = C, M2, C.WinDLL("nvcuda.dll")
        for n, a in dict(cuCtxGetCurrent=[vp], cuCtxSetCurrent=[vp], cuStreamCreate=[vp, u], cuStreamSynchronize=[vp], cuStreamDestroy_v2=[vp], cuMemcpy2DAsync_v2=[vp, vp],
                         cuMemcpyDtoHAsync_v2=[vp, u64, sz, vp], cuModuleLoadData=[vp, C.c_char_p], cuModuleGetFunction=[vp, vp, C.c_char_p], cuModuleUnload=[vp],
                         cuLaunchKernel=[vp] + [u] * 7 + [vp, vp, vp]).items():
            f = getattr(d, n)
            f.argtypes, f.restype = a, C.c_int
        self.d, self.ctx, self.sm, self.mod, self.fn = d, vp(), vp(), vp(), vp()
        self.ck(d.cuCtxGetCurrent(C.byref(self.ctx)), "コンテキスト")
        if not self.ctx.value:
            raise RuntimeError("CUDA のコンテキストがない")
        self.ck(d.cuStreamCreate(C.byref(self.sm), 1), "ストリーム")       # 1 = 既定のストリームと待ち合わせない
        self.ck(d.cuModuleLoadData(C.byref(self.mod), self.PTX), "カーネル")
        self.ck(d.cuModuleGetFunction(C.byref(self.fn), self.mod, b"gather"), "カーネル")

    @staticmethod
    def ck(rc, what):
        if rc:
            raise RuntimeError(f"CUDA のエラー {rc} ({what})")

    def bind(self):
        self.ck(self.d.cuCtxSetCurrent(self.ctx), "コンテキスト")

    def copy(self, up, dev, dp, host, hp, w, stream=None):
        """8 行 (ヘッド) x w バイト。up = RAM から VRAM へ。dp と hp は行の刻み。"""
        a = (dict(st=1, sh=host, sp=hp, dt=2, dd=dev, dp=dp) if up else dict(st=2, sd=dev, sp=dp, dt=1, dh=host, dp=hp))
        self.ck(self.d.cuMemcpy2DAsync_v2(self.C.byref(self.M2(w=w, h=8, **a)), stream), "2D コピー")

    def gather(self, tab, n):
        """表 (元、先、4 バイト単位の長さ。1 件 4 KB まで) のとおりに写す。既定のストリームで順番に並ぶ。"""
        a = self.C.c_uint64(tab)
        self.ck(self.d.cuLaunchKernel(self.fn, n, 1, 1, 1024, 1, 1, 0, None, (self.C.c_void_p * 1)(self.C.addressof(a)), None), "退避")

    def close(self):
        self.d.cuStreamDestroy_v2(self.sm)
        self.d.cuModuleUnload(self.mod)


class _Job:
    """裏で送っている 1 点分。"""
    __slots__ = ("conv", "n", "draft", "th", "go", "point", "err", "ms")


class _Pool:
    """固定 RAM の使い回し。確保は遅いので、返却されたものを大きさ別に取っておく。"""

    def __init__(self, R, lib):
        self.R, self.lib, self.free, self.total, self.closed = R, lib, {}, 0, False

    def get(self, n: int) -> "_Block":
        lst = self.free.get(n)
        if lst:
            return _Block(self, lst.pop())
        b = self.R.PinnedHostBuffer(self.lib, n)
        self.total += n
        return _Block(self, b)

    def drop(self, n: int) -> None:
        """大きさ n の空きを解放する (二度と使わない大きさ用)。"""
        for b in self.free.pop(n, ()):
            self.total -= b.nbytes
            b.free()

    def trim(self) -> None:
        for lst in self.free.values():
            for b in lst:
                self.total -= b.nbytes
                b.free()
        self.free = {}


class _Block:
    """参照が無くなると自動で _Pool に戻る固定 RAM。会話どうしで共有できる。"""
    __slots__ = ("pool", "b", "ptr")

    def __init__(self, pool, b):
        self.pool, self.b, self.ptr = pool, b, int(b.host_ptr)

    def __del__(self):
        p = self.pool
        if p.closed:
            self.b.free()
        else:
            p.free.setdefault(self.b.nbytes, []).append(self.b)


class _Conv:
    """1 つの会話: トークン列、巻き戻し点、全域 KV の RAM 側の写し。"""

    def __init__(self):
        self.ids = np.zeros(0, np.int32)
        self.points: dict = {}     # 位置 -> _Point
        self.chunks: list = []
        self.mirrored = 0          # RAM に写してある単位の数 (4bit / fp16 はトークン、fkv5 は封印済みブロック)
        self.used = 0.0            # 破棄の順位の土台 (使うたびに Store.age になる)


class _Point:
    __slots__ = ("pos", "blk", "draft", "units", "fk")

    def __init__(self, pos, blk, draft, units, fk=None):
        self.pos, self.blk, self.draft, self.units, self.fk = pos, blk, draft, units, fk


class _HostDraft(dict):
    """ドラフトヘッドの文脈の写し (RAM)。標準の dict of CudaBuffer の代わり (エンジンは ctx_len だけを読む)。"""

    def __init__(self, blk, ctx_len):
        super().__init__(ctx_len=ctx_len)
        self.blk = blk


class _HostPtr:
    """Fkv5KVRT.restore に CudaBuffer の代わりに渡す、固定 RAM の一部分。"""
    __slots__ = ("ptr", "nbytes")

    def __init__(self, ptr, nbytes):
        self.ptr, self.nbytes = ptr, nbytes


class _Snap:
    """backend._PrefixSnap の代わり。作成時は受け取るだけで、写すのは Store.put。"""

    def __init__(self, lib, views, seq_len, logits, draft_state=None):
        self.views, self.seq_len, self.logits, self.draft_state = views, int(seq_len), logits, draft_state

    def nbytes(self):
        return 0

    def free(self):
        self.logits = self.draft_state = None


class _Resume:
    """lookup_longest が返す再開点。"""

    def __init__(self, store, conv, pos, point, draft_state):
        self.store, self.conv, self.seq_len, self.point, self.draft_state = store, conv, pos, point, draft_state
        self._lg = None

    @property
    def logits(self):
        # まったく同じプロンプトの再送のときだけ使われる
        if self._lg is None and self.point is not None:
            s = self.store
            a = np.empty(s.lg_n // 4, np.float32)
            s.C.memmove(a.ctypes.data, self.point.blk.ptr + s.lg_off, s.lg_n)
            self._lg = s.R.CudaBuffer.from_numpy(s.lib, a)
        return self._lg

    def restore_into_slot(self, views):
        return self.store.restore(self, views)

    def nbytes(self):
        return 0

    def free(self):
        self._lg = None


class Store:
    """engine.model.prefix_cache の代わり (lookup_longest / put / clear / max_bytes)。"""

    def __init__(self, rt, R):
        import ctypes

        self.C, self.R, self.rt = ctypes, R, rt
        e = self.e = rt.engine
        self.lib, self.dr = e.lib, getattr(e, "_draft", None)
        self.stub = bool(getattr(self.dr, "is_copy_stub", False))   # n2copy のヘッドなし: 文脈を持たない
        if self.stub:
            self.dr = None
        self.pool = _Pool(R, e.lib)
        self.log = os.environ.get("N2RW_LOG", "0") == "1"
        self.max_convs = max(1, int(os.environ.get("N2RW_CONVS", "64")))
        self.check_all = os.environ.get("N2RW_CHECK", "0") == "1"      # 検査用: 毎回、標準の書き出しと照合する
        self.age = 0.0             # 破棄が進むほど上がる。長く使っていない会話を少しずつ不利にする
        self.max_ram = float(os.environ.get("N2RW_RAM_GB", "10")) * 1e9
        self.convs: list = []
        self.vram = (None, 0)      # VRAM の全域 KV が、どの会話の何トークン目まで正しいか
        self.dirty = False         # 読み込みの途中 (失敗すると True のまま残る)
        self.target = 0            # 読み終える位置
        self.seen = True           # 直前の reset の後に lookup を通ったか
        self.stats = {"points": 0, "rewinds": 0, "live": 0, "errors": 0, "evicted": 0, "save_ms": 0.0, "send_ms": 0.0, "restore_ms": 0.0, "last": {}}
        v = e._slot0_views
        # 全域 KV: (先頭アドレス, 1 単位のバイト数)。並びは [8 ヘッド][cap][..] なので、ヘッドごとに分けて持つ
        self.glob, self.fk, self.fkd = [], [], []       # fk = 全体を書き出す方式、fkd = 封印済みブロックを共有する方式
        heads = lambda p, cap, b: [(int(p) + h * int(cap) * b, b) for h in range(8)]
        for x in v.full:
            if x is None:
                continue
            if hasattr(x, "kq"):
                self.glob += heads(x.kq, x.cap, 64) + heads(x.vq, x.cap, 64) + heads(x.ks, x.cap, 2) + heads(x.vs, x.cap, 2)
            elif hasattr(x, "snapshot_nbytes"):
                self.fk.append(x)
            elif isinstance(x, tuple):
                self.glob += heads(x[0], x[2], 256) + heads(x[1], x[2], 256)
            else:
                raise RuntimeError(f"未対応の KV 形式: {type(x).__name__}")
        if self.fk and self.glob:
            raise RuntimeError("全域 KV の形式が混在しています")
        cap, self.counts = int(e.max_seq), set()
        raw = self._fk_direct(cap) if self.fk else []
        self.unit = 64 if self.fkd else 1
        self.per = CHUNK // self.unit                   # 1 区切りの単位数
        self.tok_b = sum(b for _, b in self.glob) / self.unit
        self.chunk_b = int(self.tok_b * CHUNK)
        self.max_points = max(2, int(os.environ.get("N2RW_POINTS", "4" if self.fk or self.fkd else "6")))
        # 全体を書き出す方式の置き場は 4 段階の大きさに揃えて使い回す
        self.fk_cls = [self._fk_layout(min(n, cap))[1] + (4 << 20) for n in (16384, 32768, 65536, cap)] if self.fk else []
        # 上書きされる部分。環は (アドレス, 環の長さ, 写しの中の位置)、ほかは (アドレス, バイト数, 写しの中の位置)
        # 確保領域をまたぐ転送はできないので 1 つずつ写す
        self.rings, self.segs, off = [], [], 0
        for x in v.slide:
            for p in (x[:2] if x is not None else ()):
                self.rings.append((int(p), int(x[2]), off))
                off += 8 * min(WINDOW, int(x[2])) * 256
        for p, n in [(int(p), n) for c in v.conv for p, n in zip(c, (12288, 12288, 27648, 27648))] + raw:
            self.segs.append((p, n, off))
            off += (n + 63) & ~63
        self.ring_b = self.segs[0][2] if self.segs else off                    # 点の中で、環の後ろ (退避するもの) が始まる位置
        self.count_off = [o for (p, n, o) in self.segs if p in self.counts]
        self.lg_off, self.lg_n = off, 200058 * 4
        off += self.lg_n
        self.point_b = off
        self.dr_segs, n0 = [], 0
        if self.dr is not None:
            d = self.dr
            for b in (*d.ck, *d.cv, *d.mask, d.last_tap):
                self.dr_segs.append((int(b.ptr), int(b.nbytes), n0))
                n0 += int(b.nbytes)
        self.dr_n = n0
        # 固定 RAM の確保は遅い (383 MB で約 80 ms) ので、1 会話分を先に用意しておく
        k = self.max_points + 1
        keep = [self.pool.get(self.point_b) for _ in range(k)]
        if n0:
            keep += [self.pool.get(n0) for _ in range(k)]
        if self.fk:
            keep += [self.pool.get(self.fk_cls[-1]) for _ in range(2)]
        if self.glob:
            keep += [self.pool.get(self.chunk_b) for _ in range(-(-cap // CHUNK) if self.fkd else 2)]
        del keep
        self.gpu = self.stage = self.tab = self.job = None                     # stage = VRAM 内の退避先。None なら転送の終わりを待つ方式
        if os.environ.get("N2RW_ASYNC", "1") != "0":
            self._bg_init()

    def _bg_init(self):
        """裏で送る準備。できなければ従来の方式のまま使う。"""
        try:
            self.gpu = _Gpu()
            if self.fk or any(R < 2 * WINDOW for _, R, _ in self.rings):
                return                       # 環がすぐ上書きされる構成、全体を書き出す方式。2D コピーだけを使う
            self.stage = self.R.CudaBuffer(self.lib, self.point_b - self.ring_b)
            t = [(p + a, self.stage.ptr + o - self.ring_b + a, min(4096, n - a) // 4) for p, n, o in self.segs for a in range(0, n, 4096)]
            self.tab_n, self.tab = len(t), self.R.CudaBuffer.from_numpy(self.lib, np.array(t, np.uint64))
        except Exception as exc:
            print(f"[n2rewind] RAM への転送は、終わるまで待つ方式で動かします: {exc}", file=sys.stderr, flush=True)
            self._bg_off()

    def _bg_off(self):
        """裏で送るのをやめ、退避先の VRAM を返す。"""
        for b in (self.stage, self.tab):
            if b is not None:
                b.free()
        self.stage = self.tab = None

    def _fk_direct(self, cap):
        """fkv5 の番地を探して、封印済みブロックを共有する方式にする。返すのは点ごとに写す領域 (アドレス, バイト数)。"""
        self.counts, self.checked, raw = set(), False, []
        try:
            if os.environ.get("N2RW_FKV5", "share") != "share":
                raise RuntimeError("N2RW_FKV5 の指定")
            fk = _find_fkv5(int(self.e.handle), cap)
            if sorted(fk) != sorted(x.p for x in self.fk) or any(x.kv_quant != 2 for x in self.fk):
                raise RuntimeError(f"構造体が見つからない ({sorted(fk)})")
            for x in self.fk:
                a = [int(w) for w in fk[x.p]]
                nb64, nb16 = cap // 64, cap // 16
                for i, n in ((9, 128), (10, 2), (11, 64), (12, 2)):                                    # 64 トークンに 1 つ
                    self.glob += [(a[i] + h * nb64 * n, n) for h in range(8)]
                for i, n in ((13, 512), (14, 256), (15, 64), (16, 512), (17, 288), (18, 64)):          # 16 トークンに 1 つ
                    self.glob += [(a[i] + h * nb16 * n, 4 * n) for h in range(8)]
                # 係数 5-8、生の行 19・20 ([8][656][128] の half)、封印済みの数 21、状態 22
                raw += [(a[5], 2048), (a[6], 2048), (a[7], 512), (a[8], 1024), (a[19], FK_ROWS * 2048), (a[20], FK_ROWS * 2048), (a[21], 4), (a[22], 4)]
                self.counts.add(a[21])
            self.fkd, self.fk = self.fk, []
        except Exception as exc:
            print(f"[n2rewind] fkv5 は全体を書き出す方式で動かします: {exc}", file=sys.stderr, flush=True)
            self.glob, raw, self.counts = [], [], set()
        return raw

    # ---------- 転送 ----------
    def _d2h(self, dst, src, n):
        if self.lib.n2rt_memcpy_d2h_async(dst, src, n, None):
            raise RuntimeError("VRAM から RAM への転送に失敗")

    def _h2d(self, dst, src, n):
        if self.lib.n2rt_memcpy_h2d_async(dst, src, n, None):
            raise RuntimeError("RAM から VRAM への転送に失敗")

    def _sync(self):
        if self.lib.n2rt_sync():
            raise RuntimeError("GPU の同期に失敗")

    def _point_parts(self, q):
        """位置 q の点が持つ領域を (VRAM アドレス, 写しの中の位置, バイト数) で返す。環は最後の 1,024 トークンだけ。"""
        yield from ((p, o, n) for p, n, o in self.segs)
        for p, R, o in self.rings:
            w = min(WINDOW, R)
            if R == w:
                yield p, o, 8 * R * 256
                continue
            a = lo = max(0, q - w)
            while a < q:
                s = a % R
                n = min(q - a, R - s)
                for h in range(8):
                    yield p + (h * R + s) * 256, o + (h * w + a - lo) * 256, n * 256
                a += n

    def _point_copy(self, blk, q, up):
        """位置 q の点の領域を、VRAM と RAM の間で写す (logits を除く)。"""
        f = (lambda p, o, n: self._h2d(p, blk.ptr + o, n)) if up else (lambda p, o, n: self._d2h(blk.ptr + o, p, n))
        if self.gpu is None:
            for x in self._point_parts(q):
                f(*x)
            return
        self.gpu.bind()
        for p, n, o in self.segs:
            f(p, o, n)
        for dev, dp, off, hp, w in self._ring_2d(q):
            self.gpu.copy(up, dev, dp, blk.ptr + off, hp, w)

    def _ring_2d(self, q):
        """環の、位置 q までの最後の 1,024 トークン: (VRAM アドレス, 行の刻み, 写しの中の位置, 写しの刻み, 幅)。8 行 = 8 ヘッド。"""
        for p, R, o in self.rings:
            w = min(WINDOW, R)
            a = lo = 0 if R == w else max(0, q - w)
            end = R if R == w else q
            while a < end:
                s = a % R
                n = min(end - a, R - s)
                yield p + s * 256, R * 256, o + (a - lo) * 256, w * 256, n * 256
                a += n

    def _glob_2d(self, a, b):
        """[a, b) 単位の全域 KV: (chunk 番号, VRAM アドレス, 行の刻み, chunk 内の位置, 写しの刻み, 幅)。"""
        per = self.per
        while a < b:
            c = a // per
            z = min(b, (c + 1) * per)
            base = 0
            for i in range(0, len(self.glob), 8):
                p, tb = self.glob[i]
                yield c, p + a * tb, self.glob[i + 1][0] - p, base + (a - c * per) * tb, per * tb, (z - a) * tb
                base += 8 * per * tb
            a = z

    def _glob_parts(self, a, b):
        """[a, b) 単位を区切りごとに (chunk 番号, VRAM アドレス, chunk 内の位置, バイト数) へ分ける。"""
        per = self.per
        while a < b:
            c = a // per
            z = min(b, (c + 1) * per)
            base = 0
            for p, tb in self.glob:
                yield c, p + a * tb, base + (a - c * per) * tb, (z - a) * tb
                base += per * tb
            a = z

    def _mirror(self, conv, n, tick=None):
        """全域 KV の増えた分だけを RAM に写す。tick があれば別ストリームで送り、1 回ごとにバイト数を渡す。"""
        a = conv.mirrored
        if not self.glob or a >= n:
            return
        c = a // self.per
        if c < len(conv.chunks) and any(o is not conv and len(o.chunks) > c and o.chunks[c] is conv.chunks[c] for o in self.convs):
            old = conv.chunks[c]             # ほかの会話と共有している区切りには書かない
            conv.chunks[c] = self.pool.get(self.chunk_b)
            self.C.memmove(conv.chunks[c].ptr, old.ptr, self.chunk_b)
        del conv.chunks[-(-n // self.per):]
        while len(conv.chunks) * self.per < n:
            conv.chunks.append(self.pool.get(self.chunk_b))
        if self.gpu is None:
            for c, dev, off, nb in self._glob_parts(a, n):
                self._d2h(conv.chunks[c].ptr + off, dev, nb)
            return
        for c, dev, dp, off, hp, w in self._glob_2d(a, n):
            self.gpu.copy(False, dev, dp, conv.chunks[c].ptr + off, hp, w, self.gpu.sm if tick else None)
            if tick:
                tick(8 * w)

    def _fk_layout(self, n):
        """fkv5 の書き出しでの、各パスの (位置, バイト数) と合計。"""
        out, off = [], 0
        for x in self.fk:
            nb = int(x.snapshot_nbytes(n))
            out.append((off, nb))
            off += (nb + 255) & ~255
        return out, off

    def _fk_size(self, n):
        tot = self._fk_layout(n)[1]
        return next((c for c in self.fk_cls if c >= tot), tot)

    def _fk_save(self, n):
        parts = self._fk_layout(n)[0]
        blk = self.pool.get(self._fk_size(n))
        for x, (off, nb) in zip(self.fk, parts):
            rc = self.lib.n2_fkv5_snapshot_slot_save(self.e.handle, 0, x.p, n, blk.ptr + off, None)
            if rc < 0:
                raise RuntimeError(f"fkv5 の書き出しに失敗 (パス {x.p}, rc {rc})")
        return blk

    def _fk_load(self, blk, n):
        for x, (off, nb) in zip(self.fk, self._fk_layout(n)[0]):
            if x.restore((_HostPtr(blk.ptr + off, nb), n)) != n:
                raise RuntimeError(f"fkv5 の書き戻しに失敗 (パス {x.p})")

    def _units(self, n, blk):
        """位置 n で全域 KV が何単位あるか。fkv5 は、写したばかりの封印済みの数を読む。"""
        if not self.fkd:
            return n
        u = {self.C.c_int32.from_address(blk.ptr + o).value for o in self.count_off}
        if len(u) != 1 or not 0 <= max(u) * 64 <= n:
            raise RuntimeError(f"封印済みブロックの数が不正です: {sorted(u)} (位置 {n})")
        return u.pop()

    def _fk_check(self, conv, blk, n, ns):
        """封印済みブロックのある最初の保存で 1 回だけ、写した内容が標準の書き出しと 1 バイトも違わないことを確かめる。"""
        view = lambda p, k: np.ctypeslib.as_array((self.C.c_uint8 * k).from_address(p))
        nb = max(int(x.snapshot_nbytes(n)) for x in self.fkd)
        ref, G, S = self.pool.get(nb), len(self.glob) // len(self.fkd), len(self.segs) - 8 * len(self.fkd)
        for i, x in enumerate(self.fkd):
            if self.lib.n2_fkv5_snapshot_slot_save(self.e.handle, 0, x.p, n, ref.ptr, None):
                raise RuntimeError("標準の書き出しに失敗")
            self._sync()
            at, segs, rows = ref.ptr, self.segs[S + 8 * i:S + 8 * i + 8], n - 64 * ns

            def same(src, k):
                nonlocal at
                ok = np.array_equal(view(at, k), view(src, k)) if k else True
                at += k
                return ok
            ok = all([same(blk.ptr + o, k) for _, k, o in segs[:4]])
            base = sum(tb for _, tb in self.glob[:G * i]) * self.per
            for _, tb in self.glob[G * i:G * (i + 1)]:
                for u in range(0, ns, self.per):
                    ok &= same(conv.chunks[u // self.per].ptr + base, (min(ns, u + self.per) - u) * tb)
                base += self.per * tb
            for _, _, o in segs[4:6]:
                ok &= all([same(blk.ptr + o + h * FK_ROWS * 256, rows * 256) for h in range(8)])
            ok &= all([same(blk.ptr + o, 4) for _, _, o in segs[6:]])
            if not ok or at - ref.ptr != int(x.snapshot_nbytes(n)):
                raise RuntimeError(f"標準の書き出しと合わない (パス {x.p})")
        self.checked = ns > 0          # 短い会話では封印済みブロックが無く、並びを確かめられない
        del ref
        self.pool.drop(nb)

    def _fk_fallback(self, why):
        """共有する方式をやめて、全体を書き出す方式に切り替える。これまでの点は捨てる。"""
        print(f"[n2rewind] fkv5 を全体の書き出しに切り替えます: {why}", file=sys.stderr, flush=True)
        self.segs = self.segs[:-8 * len(self.fkd)]      # 番地が疑わしいので、生の行はもう触らない
        self.fk, self.fkd, self.glob, self.unit, self.per, self.tok_b, self.chunk_b = self.fkd, [], [], 1, CHUNK, 0, 0
        self.fk_cls = [self._fk_layout(min(n, int(self.e.max_seq)))[1] + (4 << 20) for n in (16384, 32768, 65536, int(self.e.max_seq))]
        for c in self.convs:
            c.points, c.chunks, c.mirrored = {}, [], 0

    # ---------- 裏での転送 ----------
    def _start(self, conv, snap):
        """上書きされるものを VRAM 内へ退避し、RAM への転送を裏で始める。"""
        g, j = self.gpu, _Job()
        g.bind()
        g.gather(self.tab.ptr, self.tab_n)
        if self.lib.n2rt_memcpy_d2d_async(self.stage.ptr + self.lg_off - self.ring_b, int(snap.logits.ptr), self.lg_n, None):
            raise RuntimeError("logits の退避に失敗")
        self._sync()                         # ここまでの計算と退避が終わったことを確かめてから、別ストリームで読む
        j.conv, j.n, j.draft, j.point, j.err, j.ms = conv, snap.seq_len, snap.draft_state, None, None, 0.0
        j.go = threading.Event()
        j.th = threading.Thread(target=self._send, args=(j,), name="n2rewind", daemon=True)
        self.job = j
        j.th.start()

    def _send(self, j):
        """裏のスレッドの中身。結果は j に入れるだけで、会話の点に加えるのは wait。"""
        # 送っている間は、エンジンの解放や読み出しが転送を待つ。答えが終わる (位置が止まる) か、HOLD トークン進むか、
        # 誰かが待ち始めるまで送らない。環の余裕は 1,024 トークンある
        last, still = j.n, 0
        while not j.go.wait(0.015):
            pos = int(self.e.get_pos())
            still = still + 1 if pos == last else 0
            last = pos
            if pos >= j.n + HOLD or still >= (2 if pos != j.n else 16):      # 最初のトークンの前は長めに待つ
                break
        t0, g, acc = time.perf_counter(), self.gpu, 0
        try:
            g.bind()
            blk = self.pool.get(self.point_b)

            def tick(nb):
                nonlocal acc
                acc += nb
                if acc >= PACE:
                    flush()

            def flush():
                nonlocal acc
                g.ck(g.d.cuStreamSynchronize(g.sm), "転送")
                acc = 0
            for dev, dp, off, hp, w in self._ring_2d(j.n):
                g.copy(False, dev, dp, blk.ptr + off, hp, w, g.sm)
                tick(8 * w)
            flush()
            pos, room = int(self.e.get_pos()), min((R for _, R, _ in self.rings), default=1 << 30) - WINDOW
            if pos + AHEAD > j.n + room:     # 送り終えた時点で、まだ 1 つも上書きされていないこと
                raise RuntimeError(f"送り終える前に環が一周した (位置 {j.n} → {pos})")
            for a in range(self.ring_b, self.point_b, PACE):
                nb = min(PACE, self.point_b - a)
                g.ck(g.d.cuMemcpyDtoHAsync_v2(blk.ptr + a, self.stage.ptr + a - self.ring_b, nb, g.sm), "退避したものの転送")
                tick(nb)
            flush()
            units = self._units(j.n, blk)
            self._mirror(j.conv, units, tick)
            flush()
            j.point = _Point(j.n, blk, j.draft, units)
        except BaseException as exc:
            j.err = f"{type(exc).__name__}: {exc}"      # 例外そのものを残すと、送り先の RAM を握り続ける
            g.d.cuStreamSynchronize(g.sm)    # 送りかけの転送が、返す RAM に書き込まないように
        j.ms = (time.perf_counter() - t0) * 1e3

    def wait(self):
        """裏の転送が終わるのを待ち、成功していれば点を使えるようにする。VRAM の状態を変える前と、点を使う前に必ず通る。"""
        j = self.job
        if j is None:
            return
        j.go.set()
        j.th.join()
        self.job = None
        self.stats["send_ms"] = round(j.ms, 2)
        if j.err is None:
            j.conv.points[j.n] = j.point
            if self.glob:
                j.conv.mirrored = max(j.conv.mirrored, j.point.units)
        else:
            self.stats["errors"] += 1
            print(f"[n2rewind] 巻き戻し点を保存できませんでした。以後は転送の終わりを待ちます: {j.err}", file=sys.stderr, flush=True)
            self._bg_off()

    # ---------- ドラフトヘッド (標準は VRAM に約 42 MB の写しを作る。それを RAM に置き換える) ----------
    def draft_snapshot(self):
        blk = self.pool.get(self.dr_n)
        for p, n, o in self.dr_segs:
            self._d2h(blk.ptr + o, p, n)
        self._sync()
        return _HostDraft(blk, int(self.dr.ctx_len))

    def draft_restore(self, st):
        if not isinstance(st, _HostDraft):
            return self._dr_restore(st)
        for p, n, o in self.dr_segs:
            self._h2d(p, st.blk.ptr + o, n)
        self._sync()
        self.dr.ctx_len = st["ctx_len"]

    # ---------- エンジンから呼ばれる口 ----------
    @property
    def max_bytes(self):
        return 1 << 60             # エンジンに毎回 put させる (VRAM は使わない)

    @max_bytes.setter
    def max_bytes(self, v):
        pass

    cur_bytes = 0

    def clear(self):
        """VRAM が足りないときにエンジンが呼ぶ。本当に少なければ、退避先の VRAM を返す。"""
        self.wait()
        if self.stage is not None and self.R.mem_info()[0] < 200 << 20:
            print("[n2rewind] VRAM が足りないので、RAM への転送は終わるまで待つ方式に切り替えます", file=sys.stderr, flush=True)
            self._bg_off()

    def _note_reset(self):
        """reset の直前。lookup を通らずに先頭から書かれていたら、VRAM の全域 KV は信用しない。"""
        self.wait()
        if not self.seen and self.e.get_pos() > 0:
            self.vram = (None, 0)
        self.seen = False

    def lookup_longest(self, ids):
        """再開できる最長の位置を返す。エンジンはここの例外を黙って捨てるので、自分で記録して最初から読ませる。"""
        try:
            self.wait()
            return self._lookup(ids)
        except Exception as exc:
            print(f"[n2rewind] 再開点を使えませんでした。最初から読みます: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self.stats["errors"] += 1
            self.vram, self.seen, self.dirty, self.target = (self._new_conv(), 0), True, True, len(ids)
            return 0, None

    def _lookup(self, ids):
        t0 = time.perf_counter()
        e, n = self.e, len(ids)
        arr = np.asarray(ids, dtype=np.int32)
        pos = int(e.get_pos())
        if not self.seen and pos > 0:
            self.vram = (None, 0)
        vconv, valid = self.vram
        best = None
        # 1) いまの続き (生成した分も含めて VRAM にある)
        if 0 < pos < n and not self.dirty and len(e._ids) == pos and e._pend is None \
                and np.array_equal(np.asarray(e._ids, dtype=np.int32), arr[:pos]):
            if vconv is None or not (valid <= pos and np.array_equal(vconv.ids[:valid], arr[:valid])):
                vconv, valid = self._new_conv(), 0
            best = (pos, vconv, None)
        # 2) 巻き戻し点
        for c in self.convs:
            m = min(len(c.ids), n)
            ne = np.flatnonzero(c.ids[:m] != arr[:m])
            m = int(ne[0]) if len(ne) else m
            for p in c.points:
                if p <= m and (best is None or p > best[0]) and (self.fk or c.mirrored >= c.points[p].units or (c is vconv and valid >= p)):
                    best = (p, c, c.points[p])
        self.seen, self.dirty = True, True
        if best is None:
            q, res = 0, None
            self.vram = (self._new_conv(), 0)
        else:
            q, conv, pt = best
            if pt is None:
                ds = None
                if self.dr is not None:
                    if e._backlog:
                        e._ctx_flush()      # 未反映の確定トークンをドラフトの文脈へ入れてから写す
                    ds = self.draft_snapshot()
                self.vram = (conv, q)
                conv.ids = arr[:q].copy()
                self.stats["live"] += 1
            else:
                ds = pt.draft
                on_gpu = conv is vconv and valid >= q and not self.fk
                if any(p > q for p in conv.points):
                    conv = self._branch(conv, q, pt.units)      # 先の点は元の会話に残し、枝分かれさせる
                self.vram = (conv, q if on_gpu else 0)
                conv.ids = conv.ids[:q]
                conv.mirrored = min(conv.mirrored, pt.units)
                self.stats["rewinds"] += 1
            res = _Resume(self, conv, q, pt, ds)
            if self.stub:
                res.draft_state = {"ctx_len": q}
        self.vram[0].used = self.age
        self.dirty, self.target = q < n, n
        self._hint(arr, q, n)
        self.stats["last"] = {"n": n, "from": q, "kind": "cold" if best is None else ("live" if best[2] is None else "rewind"),
                              "lookup_ms": round((time.perf_counter() - t0) * 1e3, 2)}
        return q, res

    def _hint(self, arr, q, n):
        """途中に点を作る位置 (エンジンが 1 か所だけ受け付ける)。"""
        e = self.e
        h = int(getattr(e, "prefix_hint", 0) or 0)
        if h <= q or h < 512:
            h = 0
        # ツールの結果の後に答えの見出しを先置きした場合、次のターンで見出しが変わり得るので、その手前にも点を置く
        if n - 2 > q and arr[-1] == TOK_TEXT and arr[-2] == TOK_MODEL and (n - 2 - h) > 2048 and (arr == TOK_TOOL).any():
            h = n - 2
        e.prefix_hint = h

    def restore(self, res, views):
        t0 = time.perf_counter()
        self.wait()
        conv, q = res.conv, res.seq_len
        if res.point is not None:
            up = self.vram[1] < q
            try:
                if self.fk:
                    self._fk_load(res.point.fk, q)
                elif up and self.gpu is None:            # 別の会話が VRAM を使っていた: 全域 KV も戻す
                    for c, dev, off, nb in self._glob_parts(0, res.point.units):
                        self._h2d(dev, conv.chunks[c].ptr + off, nb)
                elif up:
                    self.gpu.bind()
                    for c, dev, dp, off, hp, w in self._glob_2d(0, res.point.units):
                        self.gpu.copy(True, dev, dp, conv.chunks[c].ptr + off, hp, w)
                self._point_copy(res.point.blk, q, True)
                self._sync()
            except Exception as exc:
                print(f"[n2rewind] 復元に失敗しました: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self.stats["errors"] += 1
                self.vram, self.dirty = (self._new_conv(), 0), True
                conv.points.pop(q, None)
                raise
            self.vram = (conv, q)
            self.stats["last"]["global_up"] = up
        for x in self.fk + self.fkd:         # Python 側の長さも合わせる (続きから読むときは、生成で進んだ分)
            x._cur_len = q
        st = self.R.NativePrefillState(self.lib, views, q)
        ms = (time.perf_counter() - t0) * 1e3
        self.stats["restore_ms"] = round(ms, 2)
        if self.log:
            print(f"[n2rewind] 再開 {self.stats['last']} 復元 {ms:.1f} ms", file=sys.stderr, flush=True)
        return st

    def put(self, ids, snap):
        """読み終えた位置 (またはヒントの位置) の状態を RAM に写す。失敗しても生成は続ける。"""
        t0, used = time.perf_counter(), 0
        n = snap.seq_len
        self.wait()                          # 前の点 (1 回の読み込みで 2 点作ることがある)
        conv = self.vram[0]
        # 裏で送れるのは、読み込みの最後の点だけ (途中の点は、続きの読み込みがすぐ環を上書きする)
        bg = self.stage is not None and n >= self.target and not self.fk and (not self.fkd or (self.checked and not self.check_all))
        try:
            conv.ids = np.asarray(ids[:n], dtype=np.int32)
            more = [self.chunk_b] * max(0, -(-n // CHUNK) - len(conv.chunks)) if self.glob else [self._fk_size(n)]
            self._evict(conv, [self.point_b] + more)
            used = self._used() + sum([self.point_b] + more)
            if bg and (self.dr is None or isinstance(snap.draft_state, _HostDraft)):
                self._start(conv, snap)
            else:
                self._save(conv, n, snap)
        except Exception as exc:
            self.stats["errors"] += 1
            print(f"[n2rewind] 巻き戻し点を保存できませんでした: {exc}", file=sys.stderr, flush=True)
        finally:
            snap.free()
        self.vram, self.dirty = (conv, n), n < self.target
        ms = (time.perf_counter() - t0) * 1e3
        self.stats["points"] += 1
        self.stats["save_ms"], self.stats["ram_gb"] = round(ms, 2), round(used / 1e9, 3)
        if self.log:
            print(f"[n2rewind] 保存 {n:,} トークン {ms:.1f} ms{' (転送は裏で)' if self.job else ''}、会話 {len(self.convs)} 件 {used/1e9:.2f} GB", file=sys.stderr, flush=True)

    def _save(self, conv, n, snap):
        """転送が終わるまで待つ方式。"""
        blk = self.pool.get(self.point_b)
        self._point_copy(blk, n, False)
        self._d2h(blk.ptr + self.lg_off, int(snap.logits.ptr), self.lg_n)
        if self.fkd:
            self._sync()                     # 封印済みの数を読むため
        units = self._units(n, blk)
        self._mirror(conv, units)
        fk = self._fk_save(n) if self.fk else None
        self._sync()
        if self.fkd and (not self.checked or self.check_all):
            try:
                self._fk_check(conv, blk, n, units)
            except Exception as exc:
                self._fk_fallback(exc)
                fk, units = self._fk_save(n), n
                self._sync()
        if self.dr is None or isinstance(snap.draft_state, _HostDraft):
            conv.points[n] = _Point(n, blk, snap.draft_state, units, fk)
        if self.glob:
            conv.mirrored = max(conv.mirrored, units)

    # ---------- 会話の管理 ----------
    def _new_conv(self):
        c = _Conv()
        self.convs.append(c)
        return c

    def _branch(self, src, q, units):
        """src の先頭 q トークンを共有する新しい会話。埋まりきった区切りは共有し、端数だけ写す。"""
        c = self._new_conv()
        c.ids = src.ids[:q]
        c.points = {p: x for p, x in src.points.items() if p <= q}
        m = min(src.mirrored, units)
        full = m // self.per
        c.chunks = src.chunks[:full]
        if m % self.per:
            b = self.pool.get(self.chunk_b)
            self.C.memmove(b.ptr, src.chunks[full].ptr, self.chunk_b)
            c.chunks.append(b)
        c.mirrored = m
        return c

    def _blocks(self, c):
        """会話 c が使う固定 RAM。{番号: バイト数}。会話どうしで共有しているものは同じ番号になる。"""
        bs = list(c.chunks)
        for p in c.points.values():
            bs += [p.blk, p.fk] + ([p.draft.blk] if isinstance(p.draft, _HostDraft) else [])
        return {id(b): b.b.nbytes for b in bs if b is not None}

    def _value(self, c):
        """捨てたときに読み直すトークン数 ÷ 空くバイト数。ほかの会話にも残る先頭部分は数えない。"""
        last, keep, own = max(c.points, default=0), 0, self._blocks(c)
        for o in self.convs:
            if o is c:
                continue
            m = min(len(o.ids), last)
            ne = np.flatnonzero(o.ids[:m] != c.ids[:m])
            m = int(ne[0]) if len(ne) else m
            keep = max(keep, max((p for p in o.points if p <= m), default=0))
            for k in self._blocks(o):
                own.pop(k, None)
        return (last - keep) / max(1, sum(own.values())) * 1e6

    def _evict(self, cur, sizes=()):
        """これから sizes (バイト数の並び) を使えるように空ける。安く読み直せる会話 (短い会話) から捨てる。"""
        need = sum(sizes)
        while len(cur.points) + (need > 0) > self.max_points:
            ks = sorted(cur.points)
            del cur.points[ks[1]]            # 先頭 (システムプロンプト側) と新しい側を残す
        self.convs = [c for c in self.convs if c.points or c is cur]
        while len(self.convs) > 1 and (len(self.convs) > self.max_convs or self._used() + need > self.max_ram):
            v, i = min((c.used + self._value(c), i) for i, c in enumerate(self.convs) if c is not cur)
            self.age = max(self.age, v)
            del self.convs[i]
            self.stats["evicted"] += 1
        while len(cur.points) > 2 and self._used() + need > self.max_ram:
            del cur.points[sorted(cur.points)[1]]
        grow = sum(k * max(0, sizes.count(k) - len(self.pool.free.get(k, ()))) for k in set(sizes))
        if self.pool.total + grow > self.max_ram:       # 同じ大きさの空きを使い回せるなら解放しない
            self.pool.trim()

    def _used(self):
        return self.pool.total - sum(k * len(v) for k, v in self.pool.free.items())

    def close(self):
        self.wait()
        self._bg_off()
        if self.gpu is not None:
            self.gpu.close()
            self.gpu = None
        self.pool.closed = True
        self.vram = (None, 0)
        self.convs = []
        self.pool.trim()


def install(runtime) -> bool:
    """runtime (ColliderRuntime) に巻き戻し点を付ける。対応外の構成では何もせず False を返す。"""
    if os.environ.get("N2RW", "1") == "0" or getattr(runtime, "_n2rewind", None) is not None:
        return False
    try:
        from fermion._neutrino2._gpu import _cuda_rt as R, backend

        e = runtime.engine
        if type(e).__name__ != "GpuNativeEngine" or int(getattr(e, "slots", 1)) != 1:
            raise RuntimeError("CUDA・スロット 1 以外")
        store = Store(runtime, R)
    except Exception as exc:
        print(f"[n2rewind] 使わずに続行します: {exc}", file=sys.stderr, flush=True)
        return False

    old = e.model.prefix_cache
    if hasattr(old, "clear"):
        old.clear()
    e.model.prefix_cache = store
    backend._PrefixSnap = _Snap
    reset = e.reset_cache

    def reset_cache():
        store._note_reset()
        return reset()

    e.reset_cache = reset_cache
    if store.dr is not None:
        store._dr_restore = store.dr.restore
        store.dr.snapshot = store.draft_snapshot
        store.dr.restore = store.draft_restore
    close = runtime.close

    def close_all():
        store.wait()                         # 送っている途中で VRAM を返さない
        try:
            return close()
        finally:
            store.close()

    runtime.close = close_all
    runtime._n2rewind = store
    print(f"[n2rewind] 有効: 1 点 {(store.point_b + store.dr_n)/1e6:.0f} MB + {(store.tok_b or sum(x[1] for x in store._fk_layout(65536)[0])/65536)/1e3:.1f} KB/トークン、固定 RAM {store.pool.total/1e9:.1f} GB を確保、RAM への転送は{'裏で' if store.stage else '終わるまで待つ'}", file=sys.stderr, flush=True)
    return True
