// SPDX-License-Identifier: Apache-2.0
// 回転後の座標での射影: INT8 x INT8。x はトークンごと、重みは行ごとに倍率 1 個なので、K 全体を I32 のまま足せる。
// 途中の FP32 加算が要らず、その分のレジスターで 1 ワープの升を 64 x 64 にできる (ldmatrix 1 回あたりの MMA が増える)。
//   * タイル = 128 トークン x 256 列、8 ワープ。段 = k 64 列、共有メモリーに 4 段 (96 KB)。
//   * 出力は共有メモリーを通さず直接書く。q の頭ごと (128 列) の二乗和だけ、隣のワープと共有メモリーで足し合わせる。
//   * |和| <= 3072 * 127 * 127 = 5.0e7 なので I32 はあふれない。
// 環状の段と mbarrier の受け渡しは gemm.cu と同じ (元は NemoChonk GB10 の tpf_gemm.cuh、Apache-2.0)。
#include "common.cuh"
constexpr int TM = 128, TN = 256, NST = 4;
// CLIP: 128 列ごとの正規化 (BF16)、REL: 16 列ごと (FP32)、SMALL: 列 0-23 / 32-63 / 64-95 を out / out2 / out3 へ (行の長さ 24 / 32 / 32)、OFF: 書かない
enum Op { PLAIN = 0, CLIP = 1, REL = 2, SMALL = 3, OFF = 4 };
struct Unit { void *out, *out2, *out3; const float *sc, *ls; float clip; int ldo, op; };   // 128 列ぶん。out はこの 128 列の先頭
struct Tile { const s8* x; const float* sx; const s8* w[2]; const float* sw[2]; Unit u[2]; };   // x [S][K]、sx [S]、w [128][K]、sw [128] (128 列ごと)
struct Args { int nt, S, K, MC; Tile t[44]; };                                            // MC: 1 まとまりの行タイル数
struct Sm { uint4 a[NST][TM][4], b[NST][TN][4]; float nrm[TM][4]; u64 full[NST], empty[NST]; };

DI int swz(int r, int c) { return c ^ ((r >> 1) & 3); }
DI void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(d)), "l"(s) : "memory"); }
#if __CUDA_ARCH__ >= 900 && !defined(MB_SOFT)
DI void mb_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DI void mb_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
DI void mb_cp(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory"); }
DI void mb_wait(u64* b, u32 par) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(su(b)), "r"(par) : "memory");
}
#define MB_STATE
#define MB_READY asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#else
#include "mbar.cuh"
#define MB_STATE Mb mbq
#define MB_READY
#define mb_init(b, n) mbq.init(su(b), n)
#define mb_arrive(b) mbq.arrive(su(b))
#define mb_cp(b) mbq.cp(su(b))
#define mb_try(b, p) mbq.test(su(b), p)
#define mb_wait(b, p) mbq.wait(su(b), p)
#endif
DI void mma8(int (&d)[4], const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
struct Where { const Tile* t; int row0; };
DI Where where(const Args& a, int i, int NM) {
  const int c = i / (a.MC * a.nt), mc = min(a.MC, NM - c * a.MC); i -= c * a.MC * a.nt;
  return {&a.t[i / mc], (c * a.MC + i % mc) * TM};
}

extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void rg(const Args a) {
  extern __shared__ __align__(128) char smem[];
  Sm& sm = *(Sm*)smem;
  MB_STATE;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mw = warp >> 2, nw = warp & 3, fr = lane >> 2, fq = lane & 3;
  const int NM = (a.S + TM - 1) / TM, tiles = NM * a.nt, NK = a.K >> 6;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) { mb_init(&sm.full[i], 256); mb_init(&sm.empty[i], 8); }
    MB_READY;
  }
  __syncthreads();
  int tl = blockIdx.x, gl = 0, sl = 0;      // 読み込み側: タイル、段、通し番号
  if (tl >= tiles) return;
  Where wl = where(a, tl, NM), w = wl;
  const s8 *pa, *pb[2];
  const int r4 = tid >> 2, ch = tid & 3;
  auto aim = [&]() { pa = wl.t->x + (long long)(wl.row0 + r4) * a.K + ch * 16; pb[0] = wl.t->w[0] + r4 * a.K + ch * 16; pb[1] = wl.t->w[1] + r4 * a.K + ch * 16; };
  aim();
  auto feed = [&]() {
    if (tl >= tiles) return;
    const int i = sl % NST;
    if (sl >= NST) mb_wait(&sm.empty[i], (sl / NST - 1) & 1);
    const int q = swz(r4, ch);              // 64 行ずらしても swz は同じ
#pragma unroll
    for (int e = 0; e < 2; ++e)
      if (wl.row0 + r4 + 64 * e < a.S) cp16(&sm.a[i][r4 + 64 * e][q], pa + (long long)64 * e * a.K + gl * 64);
#pragma unroll
    for (int e = 0; e < 4; ++e) cp16(&sm.b[i][r4 + 64 * e][q], pb[e >> 1] + 64 * (e & 1) * a.K + gl * 64);
    mb_cp(&sm.full[i]);
    ++sl;
    if (++gl == NK) { gl = 0; tl += gridDim.x; if (tl < tiles) { wl = where(a, tl, NM); aim(); } }
  };
#pragma unroll 1
  for (int i = 0; i < NST - 1; ++i) feed();
  int s = 0;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    if (tile != blockIdx.x) w = where(a, tile, NM);
    int v[4][8][4];
#pragma unroll
    for (int i = 0; i < 128; ++i) v[i >> 5][(i >> 2) & 7][i & 3] = 0;
#pragma unroll 1
    for (int k = 0; k < NK; ++k) {
      const int st = s % NST;
      mb_wait(&sm.full[st], (s / NST) & 1);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        u32 fa[4][4], fb[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 64 * mw + 16 * i + (lane & 15), q = 64 * nw + 16 * i + (lane & 7) + 8 * (lane >> 4);
          ldsm4(fa[i], &sm.a[st][r][swz(r, 2 * ks + (lane >> 4))]);
          ldsm4(fb[i], &sm.b[st][q][swz(q, 2 * ks + ((lane >> 3) & 1))]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 8; ++j) mma8(v[i][j], fa[i], &fb[j >> 1][2 * (j & 1)]);
      }
      if (lane == 0) mb_arrive(&sm.empty[st]);
      ++s; feed();
    }
    // ---- 出力
    const Unit& u = w.t->u[nw >> 1];
    float cf[16], rf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = 64 * (nw & 1) + 8 * j + 2 * fq; const float2 p = *(const float2*)(w.t->sw[nw >> 1] + c);
      cf[2 * j] = p.x; cf[2 * j + 1] = p.y;
      if (u.op == CLIP || u.op == REL) { const float2 z = *(const float2*)(u.sc + c); cf[2 * j] *= z.x; cf[2 * j + 1] *= z.y; }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) { const int R = w.row0 + 64 * mw + 8 * h + fr; rf[h] = R < a.S ? w.t->sx[R] : 0.f; }
    if (u.op == CLIP)
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        float n = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { const float y = (float)v[h >> 1][j >> 1][2 * (h & 1) + (j & 1)] * cf[j] * rf[h]; n += y * y; }
        n += __shfl_xor_sync(~0u, n, 1); n += __shfl_xor_sync(~0u, n, 2);
        if (fq == 0) sm.nrm[64 * mw + 8 * h + fr][nw] = n;
      }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const int r = 64 * mw + 8 * h + fr, R = w.row0 + r, c0 = 64 * (nw & 1) + 2 * fq;
      const bool ok = R < a.S;
      float f = rf[h];
      if (u.op == CLIP) f *= fminf(1.f, u.clip / (sqrtf(sm.nrm[r][nw] + sm.nrm[r][nw ^ 1]) + 1e-6f));
      if (u.op != PLAIN && u.op != SMALL && u.ls && ok) f *= u.ls[R];
      const int(&V)[8][4] = v[h >> 1];
      const int e = 2 * (h & 1);
      if (u.op == REL) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float y[4], n = 0.f;
#pragma unroll
          for (int z = 0; z < 4; ++z) { y[z] = (float)V[2 * g + (z >> 1)][e + (z & 1)] * cf[4 * g + z]; n += y[z] * y[z]; }
          n += __shfl_xor_sync(~0u, n, 1); n += __shfl_xor_sync(~0u, n, 2);
          const float q = f * fminf(1.f, u.clip / (sqrtf(n) * rf[h] + 1e-6f));
          if (ok) {
            float2* o = (float2*)((float*)u.out + (long long)R * u.ldo + c0 + 16 * g);
            o[0] = make_float2(y[0] * q, y[1] * q); o[4] = make_float2(y[2] * q, y[3] * q);
          }
        }
        continue;
      }
      if (!ok || u.op == OFF) continue;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const u32 z = pack2((float)V[j][e] * cf[2 * j] * f, (float)V[j][e + 1] * cf[2 * j + 1] * f);
        const int c = c0 + 8 * j;
        if (u.op != SMALL) *(u32*)((u16*)u.out + (long long)R * u.ldo + c) = z;
        else if (c < 24) { if (u.out) *(u32*)((u16*)u.out + (long long)R * 24 + c) = z; }
        else if (c >= 32 && c < 64 && u.out2) *(u32*)((u16*)u.out2 + (long long)R * 32 + c - 32) = z;
        else if (c >= 64 && c < 96 && u.out3) *(u32*)((u16*)u.out3 + (long long)R * 32 + c - 64) = z;
      }
    }
    __syncthreads();                       // nrm を次のタイルで書き換える前にそろえる
  }
}
