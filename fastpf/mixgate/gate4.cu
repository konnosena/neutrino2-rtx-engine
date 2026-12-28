// SPDX-License-Identifier: Apache-2.0
// 周回層のメッセージのゲート。混ぜたメッセージ m^ = a s0 + b s1 (BF16) を mix3.cu が L2 へ書いておき、それを読む版。
//   g = W1 [x^ ; m^]  (64 次元、BF16 に丸める)         … 出荷 (gate.cu) と同じ式。s0 と s1 を別々に掛けないので行列積が 2 割減る
//   y = rms_x x^ (1 - tanh(W2 g)) + rms_m m^ tanh(W3 g)   … y は m^ と同じ場所へ上書きしてよい (タイルを読み終えてから書くため)
// CTA = MT トークン x 射影 1 つ。スレッドを NT 班 (1 班 = 4 MT スレッド) に分け、班ごとに違うタイルを受け持つ。
//   前半: タイル = 入力の 64 列 (0-35 は x、36-71 は m)。班ごとの部分和を最後に足す。
//   後半: タイル = 出力の 32 列。
// タイル s は環の s % NS 番目に入り、班 s % NT が写して使う。y は smem の x のタイルに上書きしてから書き出す。
#include "common.cuh"
#ifndef MT
#define MT 64
#endif
#ifndef NT
#define NT (MT == 16 ? 4 : 2)
#endif
#ifndef NS1
#define NS1 (MT == 16 ? 8 : MT == 64 ? 5 : 6)
#endif
#ifndef NS2
#define NS2 (MT == 16 ? 8 : MT == 64 ? 5 : 6)
#endif
constexpr int C = 2304, TH = 4 * MT, LA1 = NS1 / NT * NT, LA2 = NS2 / NT * NT, NN = NS1 > NS2 ? NS1 : NS2;
struct Args {
  const u16 *x[3], *m[3];
  const float* coef;                       // [S][ncf][4]: rms_x, -, -, rms_m
  const u16 *w1[3], *w2[3], *w3[3];        // [64][2 C]、[C][64]、[C][64]
  u16* y[3];
  int S, J, ncf;
};
struct S1 { uint4 a[MT][8], b[64][8]; };
struct S2 { uint4 b[2][32][8], x[2][MT][4]; };
struct Sm { union { S1 p[NS1]; S2 q[NS2]; float part[NT][MT][64]; }; uint4 G[MT][8]; u64 full[NN], empty[NN], full2[NN], empty2[NN]; };
DI int sw(int r, int c) { return c ^ (r & 7); }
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
DI void mma(float (&d)[4], const u32 (&a)[4], const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DI void lda(u32 (&a)[4], const uint4 (&t)[MT][8], int mw, int ks, int lane) { const int r = 16 * mw + (lane & 15); ldsm4(a, &t[r][sw(r, 2 * ks + (lane >> 4))]); }
template <int R> DI void ldb(u32 (&b)[4], const uint4 (&t)[R][8], int r0, int ks, int lane) {   // 16 行 = n8 が 2 つ
  const int r = r0 + (lane & 7) + 8 * (lane >> 4); ldsm4(b, &t[r][sw(r, 2 * ks + ((lane >> 3) & 1))]);
}

extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void gate4(const Args a) {
  extern __shared__ __align__(128) char smem[];
  Sm& sm = *(Sm*)smem;
  MB_STATE;
  const int tm = threadIdx.x / TH, tid = threadIdx.x - tm * TH, warp = tid >> 5, lane = tid & 31, mw = warp >> 1, nw = warp & 1, fr = lane >> 2, fq = lane & 3;
  const int j = blockIdx.x % a.J, t0 = (blockIdx.x / a.J) * MT, nt = min(MT, a.S - t0);
  const u16 *px = a.x[j] + (long long)t0 * C, *pm = a.m[j] + (long long)t0 * C;
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int i = 0; i < NN; ++i) { mb_init(&sm.full[i], TH); mb_init(&sm.empty[i], TH / 32); mb_init(&sm.full2[i], TH); mb_init(&sm.empty2[i], TH / 32); }
    MB_READY;
  }
  float rx[2], rm[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * mw + fr + 8 * h; float4 v = make_float4(0, 0, 0, 0);
    if (r < nt) v = *(const float4*)(a.coef + ((long long)(t0 + r) * a.ncf + j) * 4);
    rx[h] = v.x; rm[h] = v.w;
  }
  __syncthreads();
  // ---- 前半
  auto feed = [&](int s) {
    if (s >= 72) return;
    const int i = s % NS1; S1& p = sm.p[i];
    if (s >= NS1) mb_wait(&sm.empty[i], (s / NS1 - 1) & 1);
    const int col = (s < 36 ? s : s - 36) * 64;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int k = tid + TH * e, r = k >> 3, c = k & 7; const long long o = (long long)r * C + col + c * 8;
      if (r < nt) cp16(&p.a[r][sw(r, c)], (s < 36 ? px : pm) + o);
    }
#pragma unroll
    for (int e = 0; e < (512 + TH - 1) / TH; ++e) { const int k = tid + TH * e, r = k >> 3, c = k & 7; if (k < 512) cp16(&p.b[r][sw(r, c)], a.w1[j] + s * 64 + r * 2 * C + c * 8); }
    mb_cp(&sm.full[i]);
  };
  float d[4][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) d[i >> 2][i & 3] = 0.f;
#pragma unroll 1
  for (int s = tm; s < LA1; s += NT) feed(s);
#pragma unroll 1
  for (int s = tm; s < 72; s += NT) {
    const int i = s % NS1;
    mb_wait(&sm.full[i], (s / NS1) & 1);
    const S1& p = sm.p[i];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      u32 fa[4], fb[4]; lda(fa, p.a, mw, ks, lane);
      ldb(fb, p.b, 32 * nw, ks, lane); mma(d[0], fa, fb); mma(d[1], fa, fb + 2);
      ldb(fb, p.b, 32 * nw + 16, ks, lane); mma(d[2], fa, fb); mma(d[3], fa, fb + 2);
    }
    if (lane == 0) mb_arrive(&sm.empty[i]);
    feed(s + LA1);
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) sm.part[tm][16 * mw + fr + 8 * h][32 * nw + 8 * i + 2 * fq + e] = d[i][2 * h + e];
  __syncthreads();
#pragma unroll 1
  for (int k = threadIdx.x; k < MT * 32; k += TH * NT) {      // 2 列ずつ、班の和を BF16 へ
    const int r = k >> 5, c = (k & 31) * 2; float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int z = 0; z < NT; ++z) { v0 += sm.part[z][r][c]; v1 += sm.part[z][r][c + 1]; }
    ((u32*)&sm.G[r][sw(r, c >> 3)])[(c & 7) >> 1] = pack2(v0, v1);
  }
  __syncthreads();
  u32 ga[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) lda(ga[ks], sm.G, mw, ks, lane);
  // ---- 後半: 32 列ずつ
  auto feed2 = [&](int s) {
    if (s >= 72) return;
    const int i = s % NS2; S2& q = sm.q[i];
    if (s >= NS2) mb_wait(&sm.empty2[i], (s / NS2 - 1) & 1);
#pragma unroll
    for (int e = 0; e < (256 + TH - 1) / TH; ++e) {
      const int k = tid + TH * e, r = k >> 3, c = k & 7; const int o = (s * 32 + r) * 64 + c * 8;
      if (k < 256) { cp16(&q.b[0][r][sw(r, c)], a.w2[j] + o); cp16(&q.b[1][r][sw(r, c)], a.w3[j] + o); }
    }
    const int r = tid >> 2, c = tid & 3; const long long o = (long long)r * C + s * 32 + c * 8;
    if (r < nt) { cp16(&q.x[0][r][c], px + o); cp16(&q.x[1][r][c], pm + o); }
    mb_cp(&sm.full2[i]);
  };
#pragma unroll 1
  for (int s = tm; s < LA2; s += NT) feed2(s);
#pragma unroll 1
  for (int s = tm; s < 72; s += NT) {
    const int i = s % NS2;
    mb_wait(&sm.full2[i], (s / NS2) & 1);
    S2& q = sm.q[i];
    float d1[2][4], d2[2][4];
#pragma unroll
    for (int z = 0; z < 8; ++z) d1[z >> 2][z & 3] = d2[z >> 2][z & 3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      u32 fb[4]; ldb(fb, q.b[0], 16 * nw, ks, lane); mma(d1[0], ga[ks], fb); mma(d1[1], ga[ks], fb + 2);
      ldb(fb, q.b[1], 16 * nw, ks, lane); mma(d2[0], ga[ks], fb); mma(d2[1], ga[ks], fb + 2);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int r = 16 * mw + fr + 8 * h, c = 8 * nw + 4 * z + fq;      // c = 2 列 1 組の番号
        u32* w = (u32*)q.x[0][r] + c; const u32 vx = *w, vm = ((const u32*)q.x[1][r])[c];
        const float y0 = rx[h] * bflo(vx) * (1.f - tanha(d1[z][2 * h])) + rm[h] * bflo(vm) * tanha(d2[z][2 * h]);
        const float y1 = rx[h] * bfhi(vx) * (1.f - tanha(d1[z][2 * h + 1])) + rm[h] * bfhi(vm) * tanha(d2[z][2 * h + 1]);
        *w = pack2(y0, y1);
      }
    __syncwarp();
    { const int r = 16 * mw + (lane >> 1), c = 2 * nw + (lane & 1); if (r < nt) *(uint4*)(a.y[j] + (long long)(t0 + r) * C + s * 32 + c * 8) = q.x[0][r][c]; }
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty2[i]);
    feed2(s + LA2);
  }
}
