// SPDX-License-Identifier: Apache-2.0
// 周回層のメッセージのゲート (mg) を 1 本にまとめたもの。
//   m = rms_m (a s0 + b s1)                       … s0, s1 はメッセージの元、係数は mix が書いた coef
//   g = W1 [x / rms_x ; m / rms_m]                 (64 次元、BF16 に丸める)
//   y = x (1 - tanh(W2 g)) + m tanh(W3 g)、出力 = rms(y) * 重み を INT8 (128 列ごとの倍率) または BF16 で書く
// CTA = 64 トークン x 射影 1 つ。行列積は BF16 のテンソルコア (8 ワープ、1 ワープ = 16 行 x 32 列)。
// 共有メモリーの行は 128 バイト。16 バイトの塊を c ^ (行 & 7) の位置に置いて ldmatrix のバンク衝突を避ける。
#include "common.cuh"
constexpr int C = 2304, M = 64, R = 64;
constexpr float EPS = 1e-6f, D = 1.f / 2304.f;
struct Args {
  const u16* x[3];      // rms で割った x、BF16 [S][C]
  const u16* ms[2];
  const float* coef;    // [S][ncf][4]
  const u16* w1[3];     // [R][2 C]
  const float *w2[3], *w3[3];  // [C][R]
  const float* nw[3];
  s8* xq[3]; float* xs[3]; u16* xb[3];
  int S, J, ncf;
};
struct Tile { uint4 v[M][8]; };
struct Sm {              // 動的な共有メモリー (静的な上限 48 KB を超える)
  Tile A[2], B[2], X[2], Y2[2], G;   // 前半: A, B の 2 面。後半: X = x, Y2 = m, A = W2, B = W3
  u32 yt[M][64];                     // y (BF16) 128 列
  float cf[M][4], sg[M][18], rr[M];
};
DI int sw(int r, int c) { return c ^ (r & 7); }

DI void mma(float (&d)[4], const u32 (&a)[4], const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DI void lda(u32 (&a)[4], const Tile& t, int mw, int ks, int lane) {
  const int r = 16 * mw + (lane & 15); ldsm4(a, &t.v[r][sw(r, 2 * ks + (lane >> 4))]);
}
DI void ldb(u32 (&b)[2][4], const Tile& t, int nw, int ks, int lane) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = 32 * nw + 16 * i + (lane & 7) + 8 * (lane >> 4);
    ldsm4(b[i], &t.v[r][sw(r, 2 * ks + ((lane >> 3) & 1))]);
  }
}
DI uint4 cvt8(const float4& x, const float4& y) { return make_uint4(pack2(x.x, x.y), pack2(x.z, x.w), pack2(y.x, y.y), pack2(y.z, y.w)); }
DI uint4 comb(const uint4& p, const uint4& q, float a, float b) {
  float x[8], y[8]; ld8(x, p); ld8(y, q);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = a * x[e] + b * y[e];
  return pk8(x);
}

extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void gate(const Args a) {
  extern __shared__ __align__(16) char smem[];
  Sm& sm = *(Sm*)smem;
  auto& A = sm.A; auto& B = sm.B; auto& X = sm.X; auto& Y2 = sm.Y2; auto& G = sm.G; auto& yt = sm.yt;
  auto& cf = sm.cf; auto& sg = sm.sg; auto& rr = sm.rr;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mw = warp >> 1, nw = warp & 1;
  const int nb = (a.S + M - 1) / M, j = blockIdx.x / nb, t0 = (blockIdx.x % nb) * M, nt = min(M, a.S - t0);
  const u16 *px = a.x[j] + (long long)t0 * C, *p0 = a.ms[0] + (long long)t0 * C, *p1 = a.ms[1] + (long long)t0 * C;
  const u16* w1 = a.w1[j];
  if (tid < M) {
    float4 v = make_float4(0, 0, 0, 0);
    if (tid < nt) v = *(const float4*)(a.coef + ((long long)(t0 + tid) * a.ncf + j) * 4);
    cf[tid][0] = v.x; cf[tid][1] = v.y; cf[tid][2] = v.z; cf[tid][3] = v.w;
  }
  __syncthreads();
  // ---- 前半: g = W1 [x^ ; m^]
  float d[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i][0] = d[i][1] = d[i][2] = d[i][3] = 0.f;
  int rw[2], ch[2];
  float ca[2], cb[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) { const int k = tid + 256 * i; rw[i] = k >> 3; ch[i] = k & 7; ca[i] = cf[rw[i]][1]; cb[i] = cf[rw[i]][2]; }
  const uint4 Z = make_uint4(0, 0, 0, 0);
  uint4 la[2], lb[2], lm[2];
#pragma unroll 1
  for (int i = -1; i < 72; ++i) {
    const int n = i + 1;
    if (n < 72) {
      const int col = (n < 36 ? n : n - 36) * 64;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const long long o = (long long)rw[e] * C + col + ch[e] * 8;
        la[e] = lm[e] = Z;
        if (rw[e] < nt) {
          if (n < 36) la[e] = *(const uint4*)(px + o);
          else { la[e] = *(const uint4*)(p0 + o); lm[e] = *(const uint4*)(p1 + o); }
        }
        lb[e] = *(const uint4*)(w1 + rw[e] * 2 * C + n * 64 + ch[e] * 8);
      }
    }
    if (i >= 0) {
      const Tile &ta = A[i & 1], &tb = B[i & 1];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        u32 fa[4], fb[2][4];
        lda(fa, ta, mw, ks, lane); ldb(fb, tb, nw, ks, lane);
        mma(d[0], fa, fb[0]); mma(d[1], fa, fb[0] + 2); mma(d[2], fa, fb[1]); mma(d[3], fa, fb[1] + 2);
      }
    }
    if (n < 72) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        A[n & 1].v[rw[e]][sw(rw[e], ch[e])] = n < 36 ? la[e] : comb(la[e], lm[e], ca[e], cb[e]);
        B[n & 1].v[rw[e]][sw(rw[e], ch[e])] = lb[e];
      }
    }
    __syncthreads();
  }
  const int fr = lane >> 2, fq = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 16 * mw + fr + 8 * h, c = 32 * nw + 8 * i + 2 * fq;
      ((u32*)&G.v[r][sw(r, c >> 3)])[(c & 7) >> 1] = pack2(d[i][2 * h], d[i][2 * h + 1]);
    }
  __syncthreads();
  u32 ga[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) lda(ga[ks], G, mw, ks, lane);
  // ---- 後半: 64 列ずつ
  const float *w2 = a.w2[j], *w3 = a.w3[j], *nwp = a.nw[j];
  float rx[2], rm[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) { rx[h] = cf[16 * mw + fr + 8 * h][0]; rm[h] = cf[16 * mw + fr + 8 * h][3]; }
  float ss[4] = {0.f, 0.f, 0.f, 0.f};
  const int qr = (tid >> 4) * 4, qc = (tid & 15) * 8;   // 量子化の担当: 4 行 x 8 列
  float4 l2[4], l3[4];
#pragma unroll 1
  for (int i = -1; i < 36; ++i) {
    const int n = i + 1;
    if (n < 36) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int q = (n * 64 + rw[e]) * R + ch[e] * 8;
        l2[2 * e] = *(const float4*)(w2 + q); l2[2 * e + 1] = *(const float4*)(w2 + q + 4);
        l3[2 * e] = *(const float4*)(w3 + q); l3[2 * e + 1] = *(const float4*)(w3 + q + 4);
        const long long o = (long long)rw[e] * C + n * 64 + ch[e] * 8;
        la[e] = lm[e] = lb[e] = Z;
        if (rw[e] < nt) { la[e] = *(const uint4*)(px + o); lb[e] = *(const uint4*)(p0 + o); lm[e] = *(const uint4*)(p1 + o); }
      }
    }
    if (i >= 0) {
      float d1[4][4], d2[4][4];
#pragma unroll
      for (int z = 0; z < 4; ++z) d1[z][0] = d1[z][1] = d1[z][2] = d1[z][3] = d2[z][0] = d2[z][1] = d2[z][2] = d2[z][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        u32 fb[2][4];
        ldb(fb, A[i & 1], nw, ks, lane);
        mma(d1[0], ga[ks], fb[0]); mma(d1[1], ga[ks], fb[0] + 2); mma(d1[2], ga[ks], fb[1]); mma(d1[3], ga[ks], fb[1] + 2);
        ldb(fb, B[i & 1], nw, ks, lane);
        mma(d2[0], ga[ks], fb[0]); mma(d2[1], ga[ks], fb[0] + 2); mma(d2[2], ga[ks], fb[1]); mma(d2[3], ga[ks], fb[1] + 2);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const int r = 16 * mw + fr + 8 * h, c = 32 * nw + 8 * z + 2 * fq;
          const u32 vx = ((const u32*)X[i & 1].v[r])[c >> 1], vm = ((const u32*)Y2[i & 1].v[r])[c >> 1];
          const float y0 = rx[h] * bflo(vx) * (1.f - tanha(d1[z][2 * h])) + rm[h] * bflo(vm) * tanha(d2[z][2 * h]);
          const float y1 = rx[h] * bfhi(vx) * (1.f - tanha(d1[z][2 * h + 1])) + rm[h] * bfhi(vm) * tanha(d2[z][2 * h + 1]);
          yt[r][(64 * (i & 1) + c) >> 1] = pack2(y0, y1);
        }
    }
    if (n < 36) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        A[n & 1].v[rw[e]][sw(rw[e], ch[e])] = cvt8(l2[2 * e], l2[2 * e + 1]);
        B[n & 1].v[rw[e]][sw(rw[e], ch[e])] = cvt8(l3[2 * e], l3[2 * e + 1]);
        X[n & 1].v[rw[e]][ch[e]] = la[e];
        Y2[n & 1].v[rw[e]][ch[e]] = comb(lb[e], lm[e], ca[e], cb[e]);
      }
    }
    __syncthreads();
    if (i >= 0 && (i & 1)) {
      const int g = i >> 1, c0 = g * 128 + qc;
      const float4 n0 = *(const float4*)(nwp + c0), n1 = *(const float4*)(nwp + c0 + 4);
      const float nn[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int r = qr + z;
        float y[8];
        ld8(y, *(const uint4*)&yt[r][qc >> 1]);
#pragma unroll
        for (int e = 0; e < 8; ++e) { ss[z] += y[e] * y[e]; y[e] *= nn[e]; }
        const long long o = (long long)(t0 + r) * C + c0;
        if (a.xq[j]) {
          const float am = fmaxf(amax16(y), 1e-30f), inv = 127.f / am;
          if (r < nt) *(uint2*)(a.xq[j] + o) = make_uint2(s8x4(y, inv), s8x4(y + 4, inv));
          if ((tid & 15) == 0) sg[r][g] = am * (1.f / 127.f);
        }
        if (a.xb[j] && r < nt) *(uint4*)(a.xb[j] + o) = pk8(y);
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int z = 0; z < 4; ++z) {
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) ss[z] += __shfl_xor_sync(~0u, ss[z], s);
    if ((tid & 15) == 0) rr[qr + z] = rsqa(ss[z] * D + EPS);
  }
  __syncthreads();
  if (a.xq[j])
#pragma unroll 1
    for (int k = tid; k < nt * 18; k += 256) a.xs[j][(long long)t0 * 18 + k] = sg[k / 18][k % 18] * rr[k / 18];
  if (a.xb[j])  // 正規化は行の和が出てから掛ける (書いた行はまだ L2 にある)
#pragma unroll 4
    for (int k = tid; k < nt * 288; k += 256) {
      uint4* p = (uint4*)(a.xb[j] + (long long)t0 * C) + k;
      float y[8];
      ld8(y, *p);
      const float r = rr[k / 288];
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] *= r;
      *p = pk8(y);
    }
}
