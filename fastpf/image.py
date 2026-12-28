"""カーネルの機械語を、使っている GPU の世代に合わせて bin/<世代>/ から読む。作るのは tools/build_kernels.py (GPU は使わない)。

  load(sub, file, defs)    sub = "" (幹) / attn / attn3 / mixgate / proj / moe
環境変数 (試験用): N2_FASTPF_KERNELS = 別のフォルダー。.ptx を置けば、ドライバーがその場で機械語に直す。
"""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from . import hw
ROOT = Path(__file__).resolve().parent / "bin"


def name(sub, fn, defs=()): return "_".join([sub or "trunk", Path(fn).stem, *[d.replace("=", "") for d in defs]])


@lru_cache(None)
def folder(): return Path(os.environ.get("N2_FASTPF_KERNELS") or ROOT / hw.ARCHS[hw.gpu().cc])


def load(sub, fn, defs=()):
    p = folder() / (name(sub, fn, defs) + ".cubin")
    if p.exists(): return p.read_bytes()
    p = p.with_suffix(".ptx")
    if p.exists(): return p.read_bytes().rstrip(b"\0") + b"\0"
    raise FileNotFoundError(f"カーネル {p.stem} が {p.parent} に無い")
