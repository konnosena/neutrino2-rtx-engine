// SPDX-License-Identifier: Apache-2.0
// 周回層のメッセージのゲート。gate.cu の速い版 (4 ビットの射影と組で使う)。
//   g = W1a x^ + a W1b s0 + b W1b s1  (64 次元、BF16 に丸める)
//   y = rms_x x^ (1 - tanh(W2 g)) + rms_m (a s0 + b s1) tanh(W3 g)     … rms の正規化と重みは次の段 (rot2 / mix2) が掛ける
// 入力はすべて BF16 なので cp.async で共有メモリーへ直接入れ、環状に使う (受け渡しは rg.cu と同じ)。
// CTA = MT トークン x 射影 1 つ、4 MT スレッド。射影の番号を先に回し、x と s0, s1 を L2 で使い回す。
#include "common.cuh"
#ifndef MT
#define MT 48
#endif
constexpr int C = 2304, NS1 = 4, NS2 = MT > 32 ? 2 : MT > 16 ? 3 : 4, TH = 4 * MT;
struct Args {
  const u16 *x[3], *ms[2];
  const float* coef;                       // [S][ncf][4]: rms_x, a, b, rms_m
  const u16 *w1[3], *w2[3], *w3[3];        // [64][2 C]、[C][64]、[C][64]
  u16* y[3];
  int S, J, ncf;
};
struct S1 { uint4 a[2][MT][8], b[64][8]; };
struct S2 { uint4 b[2][64][8], x[3][MT][8]; };
struct Sm { union { S1 p[NS1]; S2 q[NS2]; }; uint4 G[MT][8]; u32 y[MT][32]; u64 full[NS1], empty[NS1], full2[NS2], empty2[NS2]; };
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
template <int R> DI void lda(u32 (&a)[4], const uint4 (&t)[R][8], int mw, int ks, int lane) { const int r = 16 * mw + (lane & 15); ldsm4(a, &t[r][sw(r, 2 * ks + (lane >> 4))]); }
DI void ldb(u32 (&b)[2][4], const uint4 (&t)[64][8], int nw, int ks, int lane) {
#pragma unroll
  for (int i = 0; i < 2; ++i) { const int r = 32 * nw + 16 * i + (lane & 7) + 8 * (lane >> 4); ldsm4(b[i], &t[r][sw(r, 2 * ks + ((lane >> 3) & 1))]); }
}
DI void mul(float (&d)[4][4], const u32 (&a)[4], const u32 (&b)[2][4]) { mma(d[0], a, b[0]); mma(d[1], a, b[0] + 2); mma(d[2], a, b[1]); mma(d[3], a, b[1] + 2); }

extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void gate2(const Args a) {
  extern __shared__ __align__(128) char smem[];
  Sm& sm = *(Sm*)smem;
  MB_STATE;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mw = warp >> 1, nw = warp & 1, fr = lane >> 2, fq = lane & 3;
  const int j = blockIdx.x % a.J, t0 = (blockIdx.x / a.J) * MT, nt = min(MT, a.S - t0);
  const u16 *px = a.x[j] + (long long)t0 * C, *p0 = a.ms[0] + (long long)t0 * C, *p1 = a.ms[1] + (long long)t0 * C;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NS1; ++i) { mb_init(&sm.full[i], TH); mb_init(&sm.empty[i], TH / 32); }
#pragma unroll
    for (int i = 0; i < NS2; ++i) { mb_init(&sm.full2[i], TH); mb_init(&sm.empty2[i], TH / 32); }
    MB_READY;
  }
  float rx[2], ca[2], cb[2], rm[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * mw + fr + 8 * h; float4 v = make_float4(0, 0, 0, 0);
    if (r < nt) v = *(const float4*)(a.coef + ((long long)(t0 + r) * a.ncf + j) * 4);
    rx[h] = v.x; ca[h] = v.y; cb[h] = v.z; rm[h] = v.w;
  }
  __syncthreads();
  // MT 行 x 128 バイトの升を分担して写す
  auto rows = [&](uint4 (&d)[MT][8], const u16* s, int col, bool sz) {
#pragma unroll
    for (int e = 0; e < 2; ++e) { const int k = tid + TH * e, r = k >> 3, c = k & 7; if (r < nt) cp16(&d[r][sz ? sw(r, c) : c], s + (long long)r * C + col + c * 8); }
  };
  auto wts = [&](uint4 (&d)[64][8], const u16* s, int ld) {
#pragma unroll
    for (int e = 0; e < (512 + TH - 1) / TH; ++e) { const int k = tid + TH * e, r = k >> 3, c = k & 7; if (k < 512) cp16(&d[r][sw(r, c)], s + r * ld + c * 8); }
  };
  // ---- 前半: 段 0-35 は x、36-71 は s0 と s1
  auto feed = [&](int s) {
    if (s >= 72) return;
    const int i = s % NS1;
    if (s >= NS1) mb_wait(&sm.empty[i], (s / NS1 - 1) & 1);
    if (s < 36) rows(sm.p[i].a[0], px, s * 64, true);
    else { rows(sm.p[i].a[0], p0, (s - 36) * 64, true); rows(sm.p[i].a[1], p1, (s - 36) * 64, true); }
    wts(sm.p[i].b, a.w1[j] + s * 64, 2 * C);
    mb_cp(&sm.full[i]);
  };
  float d[3][4][4];
#pragma unroll
  for (int i = 0; i < 48; ++i) d[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
#pragma unroll 1
  for (int s = 0; s < NS1 - 1; ++s) feed(s);
#pragma unroll 1
  for (int s = 0; s < 72; ++s) {
    const int i = s % NS1;
    mb_wait(&sm.full[i], (s / NS1) & 1);
    const S1& p = sm.p[i];
    if (s < 36) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) { u32 fa[4], fb[2][4]; lda(fa, p.a[0], mw, ks, lane); ldb(fb, p.b, nw, ks, lane); mul(d[0], fa, fb); }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) { u32 fa[4], fc[4], fb[2][4]; lda(fa, p.a[0], mw, ks, lane); lda(fc, p.a[1], mw, ks, lane); ldb(fb, p.b, nw, ks, lane); mul(d[1], fa, fb); mul(d[2], fc, fb); }
    }
    if (lane == 0) mb_arrive(&sm.empty[i]);
    feed(s + NS1 - 1);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 16 * mw + fr + 8 * h, c = 32 * nw + 8 * i + 2 * fq;
      float v[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) v[e] = d[0][i][2 * h + e] + ca[h] * d[1][i][2 * h + e] + cb[h] * d[2][i][2 * h + e];
      ((u32*)&sm.G[r][sw(r, c >> 3)])[(c & 7) >> 1] = pack2(v[0], v[1]);
    }
  __syncthreads();
  u32 ga[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) lda(ga[ks], sm.G, mw, ks, lane);
  // ---- 後半: 64 列ずつ
  auto feed2 = [&](int s) {
    if (s >= 36) return;
    const int i = s % NS2;
    if (s >= NS2) mb_wait(&sm.empty2[i], (s / NS2 - 1) & 1);
    S2& q = sm.q[i];
    wts(q.b[0], a.w2[j] + s * 4096, 64); wts(q.b[1], a.w3[j] + s * 4096, 64);
    rows(q.x[0], px, s * 64, false); rows(q.x[1], p0, s * 64, false); rows(q.x[2], p1, s * 64, false);
    mb_cp(&sm.full2[i]);
  };
#pragma unroll 1
  for (int s = 0; s < NS2 - 1; ++s) feed2(s);
#pragma unroll 1
  for (int s = 0; s < 36; ++s) {
    const int i = s % NS2;
    mb_wait(&sm.full2[i], (s / NS2) & 1);
    const S2& q = sm.q[i];
    float d1[4][4], d2[4][4];
#pragma unroll
    for (int z = 0; z < 16; ++z) d1[z >> 2][z & 3] = d2[z >> 2][z & 3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) { u32 fb[2][4]; ldb(fb, q.b[0], nw, ks, lane); mul(d1, ga[ks], fb); ldb(fb, q.b[1], nw, ks, lane); mul(d2, ga[ks], fb); }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int r = 16 * mw + fr + 8 * h, c = 32 * nw + 8 * z + 2 * fq;
        const u32 vx = ((const u32*)q.x[0][r])[c >> 1], v0 = ((const u32*)q.x[1][r])[c >> 1], v1 = ((const u32*)q.x[2][r])[c >> 1];
        const float y0 = rx[h] * bflo(vx) * (1.f - tanha(d1[z][2 * h])) + rm[h] * (ca[h] * bflo(v0) + cb[h] * bflo(v1)) * tanha(d2[z][2 * h]);
        const float y1 = rx[h] * bfhi(vx) * (1.f - tanha(d1[z][2 * h + 1])) + rm[h] * (ca[h] * bfhi(v0) + cb[h] * bfhi(v1)) * tanha(d2[z][2 * h + 1]);
        sm.y[r][c >> 1] = pack2(y0, y1);
      }
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty2[i]);
#pragma unroll
    for (int e = 0; e < 2; ++e) {      // このワープの 16 行 x 32 列を 16 バイトずつ書く
      const int k = lane + 32 * e, r = 16 * mw + (k >> 2), c = 32 * nw + 8 * (k & 3);
      if (r < nt) *(uint4*)(a.y[j] + (long long)(t0 + r) * C + s * 64 + c) = *(const uint4*)&sm.y[r][c >> 1];
    }
    __syncwarp();
    feed2(s + NS2 - 1);
  }
}
