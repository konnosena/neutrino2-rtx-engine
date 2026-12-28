// SPDX-License-Identifier: Apache-2.0
// 4 / 5 ビットの射影を、回転を戻して BF16 の行列に展開する (標準のプリフィルが行列を要求したときだけ使う)。CTA = 1 行、256 スレッド
//   W = s * H Q^T V + A B      (式と並びは FORMAT.md)
#include "dcommon.cuh"
struct DqA { const u8 *q, *hi; const u16 *sc, *A, *B; const float *cb, *sg, *Q; u16* out; int rows, cols, gs, bn, k; };
DI u16 bf(float x) { const u32 u = __float_as_uint(x); return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
// v [K][bn] の各組をアダマール変換する (1 / sqrt(bn) を含む)
DI void had(float* v, int cols, int bn, int tid) {
#pragma unroll 1
  for (int h = 1; h < bn; h <<= 1) {
#pragma unroll 1
    for (int i = tid; i < cols / 2; i += 256) { const int a = ((i & ~(h - 1)) << 1) | (i & (h - 1)); const float x = v[a], y = v[a + h]; v[a] = x + y; v[a + h] = x - y; }
    __syncthreads();
  }
}
extern "C" __global__ void dq4(const DqA a) {
  __shared__ float v[3072]; const int tid = threadIdx.x, r = blockIdx.x, C = a.cols;
#pragma unroll 1
  for (int c = tid; c < C; c += 256) {
    const i64 t = (i64)(r >> 4) * (C >> 7) + (c >> 7); const int m = c & 127;
    const u8 b = a.q[t * 1024 + (r & 15) * 64 + (m >> 1)]; u32 x = c & 1 ? b >> 4 : b & 15;
    if (a.hi) x |= (u32)((a.hi[t * 256 + (r & 15) * 16 + (m >> 3)] >> (c & 7)) & 1) << 4;
    v[c] = a.cb[x] * h2f(a.sc[(i64)r * (C / a.gs) + c / a.gs]);
  }
  __syncthreads();
  const float n = a.bn == 256 ? 1.f / 16.f : 1.f / 32.f;
#pragma unroll 1
  for (int b = tid; b < a.bn; b += 256) {                               // 組をまたぐ Q の転置
    float x[9], y[9];
#pragma unroll 1
    for (int k = 0; k < a.k; ++k) x[k] = v[k * a.bn + b];
#pragma unroll 1
    for (int j = 0; j < a.k; ++j) { y[j] = 0; for (int k = 0; k < a.k; ++k) y[j] += a.Q[k * a.k + j] * x[k]; }
#pragma unroll 1
    for (int k = 0; k < a.k; ++k) v[k * a.bn + b] = y[k] * n;
  }
  __syncthreads(); had(v, C, a.bn, tid);
#pragma unroll 1
  for (int c = tid; c < C; c += 256) {
    float w = v[c] * a.sg[c];
    if (a.A)
#pragma unroll 1
      for (int k = 0; k < 32; ++k) w += h2f(a.A[r * 32 + k]) * h2f(a.B[k * C + c]);
    a.out[(i64)r * C + c] = bf(w);
  }
}
// lm_head に渡す u = R(x)。x は BF16 [2304]、u は f16
extern "C" __global__ void hrot(const u16* x, const float* sg, const float* Q, u16* u) {
  __shared__ float v[2304]; const int tid = threadIdx.x;
#pragma unroll 1
  for (int c = tid; c < 2304; c += 256) v[c] = __uint_as_float((u32)x[c] << 16) * sg[c] * (1.f / 16.f);
  __syncthreads(); had(v, 2304, 256, tid); float y[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) { y[k] = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) y[k] += Q[k * 9 + j] * v[j * 256 + tid]; }
#pragma unroll
  for (int k = 0; k < 9; k++) u[k * 256 + tid] = (u16)hpack(y[k], 0.f);
}
// f32 → BF16 (標準のプリフィルは logits を BF16 で受け取る)
extern "C" __global__ void f2b(const float* x, u16* y, int n) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) y[i] = bf(x[i]); }
