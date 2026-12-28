"""Rebuild the CUDA kernels (.cubin) from the .cu sources in fastpf/ and fastdec/. No GPU is used.

    venv\\Scripts\\python tools\\build_kernels.py --check                   compile everything except moe.cu, compare with the shipped files
    venv\\Scripts\\python tools\\build_kernels.py --check --only kv         only kernels whose name contains "kv"
    venv\\Scripts\\python tools\\build_kernels.py --out out                 write the kernels to out\\fastpf\\bin\\<arch>\\ and out\\fastdec\\build\\
    venv\\Scripts\\python tools\\build_kernels.py --out . --arch sm_89      replace the files of one architecture in this tree
    ... --nvcc nvcc                                                       also build fastpf\\moe\\moe.cu (see below)

Compilers
  Everything except fastpf/moe/moe.cu is compiled with NVRTC from the pip package nvidia-cuda-nvrtc-cu12. The shipped files were
  made with 12.9.86; with that version the result is identical byte for byte. Other versions give other bytes.
  fastpf/moe/moe.cu includes <cuda.h> and needs nvcc. The shipped files were made with nvcc 13.0.88 on Linux:
      nvcc -O3 -std=c++17 -ftz=true -cubin -arch=<arch> -Xptxas -v -o moe.cubin moe.cu
  --nvcc takes the command to run; it is started in a temporary folder that holds the sources, and {dir} in it is replaced by that
  folder, so that a container works too:  --nvcc "docker run --rm -v {dir}:/w -w /w IMAGE nvcc"

File names
  fastpf: <folder or "trunk">_<source>_<definitions>.cubin (fastpf/image.py).
  fastdec: <source>_<first 16 digits of the SHA-256 of options + source>.cubin (fastdec/dk.py). Any change of a source file there,
  comments included, gives a new name. Line endings do not matter.
"""
import argparse
import ctypes as C
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHS = ("sm_120", "sm_89", "sm_86")          # GeForce RTX 50 / 40 / 30


def fastpf_jobs():
    """(folder in fastpf, source, definitions) of every NVRTC kernel of fastpf."""
    for i in (0, 1):
        yield "", "kv.cu", (f"DYN={i}",)
        yield "", "exp4.cu", (f"LR={i}",)
        yield "", "exp5.cu", (f"LR={i}",)
        yield "proj", "exp6.cu", (f"LR={i}",)
    for f in ("gemm.cu", "gate.cu", "ogq.cu", "rg.cu"):
        yield "", f, ()
    for n in (9, 12):
        yield "", "rot3.cu", (f"NW={n}",)
    for m in (16, 48):
        yield "", "gate2.cu", (f"MT={m}",)
    for nb in range(5):
        for nq, nm in ((1, 0), (3, 0), (1, 1), (1, 3), (3, 3)):
            for f in ("mix.cu", "mix2.cu"):
                yield "", f, (f"NB={nb}", f"NQ={nq}", f"NM={nm}")
    keys = [(0, 1, 0, 0), (0, 1, 0, 1), (2, 1, 1, 0), (3, 1, 1, 0)]
    keys += [(nb, 1, 0, rot) for nb in range(1, 5) for rot in (0, 1)] + [(nb, 3, 0, 1) for nb in range(1, 5)]
    keys += [(nb, nq, 3, 0) for nb in (1, 2, 3) for nq in (1, 3)]
    for nb, nq, nm, rot in keys:
        yield "mixgate", "mix3.cu", (f"NB={nb}", f"NQ={nq}", f"NM={nm}", f"ROT={rot}", "TK=8")
    yield "mixgate", "gate4.cu", ("MT=64", "NT=2")
    for k in (2304, 3072):
        yield "proj", "pj.cu", (f"KK={k}",)
    for f in ("gattn.cu", "gattn2.cu", "fkdec.cu"):
        yield "attn", f, ()
    yield "attn3", "attn3.cu", ()


def fastpf_name(sub, fn, defs=()):
    return "_".join([sub or "trunk", Path(fn).stem, *[d.replace("=", "") for d in defs]]) + ".cubin"


def fastpf_source(folder, fn):
    """The source with its local #include files put in place."""
    text = (folder / fn).read_text(encoding="utf-8")
    return re.sub(r'#include "([^"]+)"', lambda m: fastpf_source(folder, m.group(1)).replace("#pragma once", ""), text)


def fastpf_options(arch, sub, defs):
    if sub in ("attn", "attn3") and arch == "sm_120":
        arch = "sm_120a"
    return [f"--gpu-architecture={arch}", "--std=c++17", *([] if sub == "attn" else ["-default-device"]), *[f"-D{d}" for d in defs]]


def load_dk(root=ROOT):
    """fastdec/dk.py on its own (importing it does not touch the GPU)."""
    spec = importlib.util.spec_from_file_location("n2_dk", root / "fastdec" / "dk.py")
    dk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dk)
    return dk


def fastdec_jobs(arch, dk):
    """{file name: (source text, options, source file)} of the kernels fastdec uses on this architecture."""
    out, old = {}, dk.ARCH
    dk.ARCH = arch
    try:
        for a, bases in dk.CARDS.values():
            if a == arch:
                for sb in bases:
                    for fn, defs in dk.defaults(sb):
                        src, opts, path = dk._key(fn, defs)
                        out[path.name] = (src, opts, fn)
    finally:
        dk.ARCH = old
    return out


class Nvrtc:
    def __init__(self):
        import os

        import nvidia
        dll = next(p for d in nvidia.__path__ for p in Path(d, "cuda_nvrtc", "bin").glob("nvrtc64_*_0.dll"))
        os.add_dll_directory(str(dll.parent))
        for b in dll.parent.glob("nvrtc-builtins*.dll"):
            C.WinDLL(str(b))
        self.d = C.WinDLL(str(dll))

    def __call__(self, src, name, opts):
        d, prog, n = self.d, C.c_void_p(), C.c_size_t()
        if d.nvrtcCreateProgram(C.byref(prog), src.encode(), name.encode(), 0, None, None):
            raise RuntimeError("nvrtcCreateProgram")
        rc = d.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*[o.encode() for o in opts]))
        d.nvrtcGetProgramLogSize(prog, C.byref(n))
        log = C.create_string_buffer(max(n.value, 1))
        d.nvrtcGetProgramLog(prog, log)
        if rc:
            raise RuntimeError(f"{name} {' '.join(opts)}\n{log.value.decode(errors='replace')[:3000]}")
        d.nvrtcGetCUBINSize(prog, C.byref(n))
        b = C.create_string_buffer(n.value)
        d.nvrtcGetCUBIN(prog, b)
        d.nvrtcDestroyProgram(C.byref(prog))
        return b.raw


def build_moe(cmd, arch):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        t = Path(t)
        for f in ("moe.cu", "mbar.cuh"):
            shutil.copyfile(ROOT / "fastpf" / "moe" / f, t / f)
        line = f"{cmd.replace('{dir}', t.as_posix())} -O3 -std=c++17 -ftz=true -cubin -arch={arch} -Xptxas -v -o moe.cubin moe.cu"
        r = subprocess.run(line, cwd=t, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode or not (t / "moe.cubin").exists():
            raise RuntimeError(f"{line}\n{(r.stdout + r.stderr)[-3000:]}")
        return (t / "moe.cubin").read_bytes()


def main():
    ap = argparse.ArgumentParser(description="Rebuild the CUDA kernels. No GPU is used.")
    ap.add_argument("--check", action="store_true", help="compare with the files in this tree, write nothing")
    ap.add_argument("--out", help="folder to write to (. = this tree)")
    ap.add_argument("--arch", nargs="+", default=list(ARCHS), choices=ARCHS)
    ap.add_argument("--only", default="", help="only kernels whose file name contains this text")
    ap.add_argument("--nvcc", help="command that runs nvcc; without it fastpf/moe/moe.cu is left out")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.check == bool(a.out):
        ap.error("give either --check or --out")
    out = None if a.check else (ROOT if a.out == "." else Path(a.out).resolve())

    nvrtc, dk, jobs = Nvrtc(), load_dk(), []
    for arch in a.arch:
        for sub, fn, defs in fastpf_jobs():
            rel = Path("fastpf", "bin", arch, fastpf_name(sub, fn, defs))
            jobs.append((rel, lambda s=sub, f=fn, d=defs, r=arch: nvrtc(fastpf_source(ROOT / "fastpf" / s, f), f, fastpf_options(r, s, d))))
        for name, (src, opts, fn) in fastdec_jobs(arch, dk).items():
            jobs.append((Path("fastdec", "build", name), lambda s=src, f=fn, o=opts: nvrtc(s, f, o)))
        if a.nvcc:
            jobs.append((Path("fastpf", "bin", arch, fastpf_name("moe", "moe.cu")), lambda r=arch: build_moe(a.nvcc, r)))
    jobs = [(p, f) for p, f in jobs if a.only in p.name]

    def run(job):
        rel, make = job
        data = make()
        if out is None:
            old = ROOT / rel
            return rel, "missing" if not old.exists() else "same" if old.read_bytes() == data else "different"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)
        return rel, "written"

    count = {}
    with ThreadPoolExecutor(a.threads) as ex:
        for rel, state in ex.map(run, jobs):
            count[state] = count.get(state, 0) + 1
            if state in ("missing", "different"):
                print(state, rel.as_posix())
    print(f"{len(jobs)} kernels: " + (", ".join(f"{v} {k}" for k, v in count.items()) or "nothing to do"))
    if not a.nvcc:
        print("fastpf/moe/moe.cu was left out (needs --nvcc)")
    return 1 if count.get("missing") or count.get("different") else 0


if __name__ == "__main__":
    sys.exit(main())
