"""手順の一覧を 1 本の CUDA グラフにする。"""
import ctypes as C
P, U4, V = C.c_void_p, C.c_uint, C.c_uint64
class KP(C.Structure): _fields_ = [("f", P)] + [(n, U4) for n in ("gx", "gy", "gz", "bx", "by", "bz", "sm")] + [("ps", P), ("extra", P), ("kernel", P), ("ctx", P)]

class Graph:
    def __init__(self, cu, stages):
        """stages: [[(名前, Kernel, 格子, スレッド, 引数, 共有メモリー), ...], ...]。同じ段の中は並行、段の間は順番どおり。"""
        d = self.d = cu.d; ck = cu.ck; g = P(); ck(d.cuGraphCreate(C.byref(g), 0)); prev = []; self.n = 0; self.names = []
        d.cuGraphAddKernelNode_v2.argtypes = [P, P, P, C.c_size_t, P]; d.cuGraphLaunch.argtypes = [P, P]
        for st in stages:
            cur = []
            for x in st:
                name, k, grid, th, args, sm = x[:6]; a = [V(v) if isinstance(v, int) else v for v in args]; ps = (P * len(a))(*[C.cast(C.byref(v), P) for v in a])
                if sm > max(48 * 1024, getattr(k, "opt", 0)): ck(d.cuFuncSetAttribute(k.f, 8, sm)); k.opt = sm
                q = KP(f=k.f, gx=grid, gy=1, gz=1, bx=th, by=1, bz=1, sm=sm, ps=C.cast(ps, P)); n = P(); dep = (P * max(1, len(prev)))(*prev)
                ck(d.cuGraphAddKernelNode_v2(C.byref(n), g, dep if prev else None, len(prev), C.byref(q))); cur.append(n.value); self.n += 1; self.names.append(name)
            prev = cur
        self.x = P(); d.cuGraphInstantiateWithFlags.argtypes = [P, P, U4]; ck(d.cuGraphInstantiateWithFlags(C.byref(self.x), g, 0)); d.cuGraphDestroy.argtypes = [P]; ck(d.cuGraphDestroy(g)); self.ck = ck
    def launch(self): self.ck(self.d.cuGraphLaunch(self.x, None))
    def free(self): self.d.cuGraphExecDestroy.argtypes = [P]; self.ck(self.d.cuGraphExecDestroy(self.x))


class Pair:
    """続けて走らせる 2 本のグラフ (a = 歩の頭、b = 残り)。"""
    def __init__(self, a, b): self.a, self.b, self.n, self.names = a, b, a.n + b.n, a.names + b.names
    def launch(self): self.a.launch(); self.b.launch()
    def free(self): self.a.free(); self.b.free()
