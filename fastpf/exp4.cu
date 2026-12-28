// SPDX-License-Identifier: Apache-2.0
// 4 / 5 ビットの射影 (docs/ENGINE.md) を、パスごとに作業領域へ INT8 で展開する。倍率は行ごとに 1 個。
//   W[r, c] = cb[符号] * sc[r, c / gsize] + sum_k A[r, k] Br[k, c]      Br は回転後の座標に直した B (LR = 1 のときだけ)
//   a = max_c |W[r, c]|、out = round(127 W / a)、sw[r] = a / 127
// 符号は 16 行 x 128 列のタイルの並び (w4.upload(tile=True))。1 CTA = 1 行 (C / 8 スレッド、1 スレッド = 8 列)。
#include "common.cuh"
#ifndef LR
#define LR 0
#endif
struct Seg { const u32* q; const unsigned char* hi; const u16* sc; const u16 *A, *B; const float* cb; s8* out; float* sw; int N, C, bits, pad; };
struct Args { Seg s[6]; int n, rows; };
DI float half2f(u32 h) { float f; asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.f32.f16 %0, t;\n}" : "=f"(f) : "r"(h)); return f; }
DI u32 hfma2(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
extern "C" __global__ void exp4(const Args a) {
  __shared__ float tb[32], mx[16];
  const int tid = threadIdx.x, c0 = tid * 8, NW = blockDim.x >> 5, warp = tid >> 5, lane = tid & 31;
  int cur = -1, base = 0;
#if LR
  u32 br[32][4];
#endif
  for (int g = blockIdx.x; g < a.rows; g += gridDim.x) {
    int i = cur < 0 ? 0 : cur;
    while (g - base >= a.s[i].N) { base += a.s[i].N; ++i; }
    const Seg& s = a.s[i];
    if (i != cur) {
      cur = i;
      __syncthreads();
      if (tid < 32) tb[tid] = tid < (1 << s.bits) ? s.cb[tid] : 0.f;
      __syncthreads();
#if LR
#pragma unroll 8
      for (int k = 0; k < 32; ++k) { const uint4 v = *(const uint4*)(s.B + k * s.C + c0); br[k][0] = v.x; br[k][1] = v.y; br[k][2] = v.z; br[k][3] = v.w; }
#endif
    }
    const int r = g - base;
    const int o = ((r >> 4) * (s.C >> 7) + (tid >> 4)) * 256 + (r & 15) * 16 + (tid & 15);   // 16 行 x 128 列のタイル
    const u32 q = s.q[o], hi = s.bits == 5 ? s.hi[o] : 0u;
    const float sc = half2f(s.sc[s.bits == 5 ? r * (s.C >> 6) + (tid >> 3) : r * (s.C >> 7) + (tid >> 4)]);
    float w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = tb[((q >> (4 * e)) & 15) | (((hi >> e) & 1) << 4)] * sc;
#if LR
    u32 z[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
      const uint4 v = *(const uint4*)(s.A + r * 32 + k);
      const u32 p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const u32 l = prmt(p[f], p[f], 0x1010u), h = prmt(p[f], p[f], 0x3232u);
#pragma unroll
        for (int e = 0; e < 4; ++e) { z[e] = hfma2(l, br[k + 2 * f][e], z[e]); z[e] = hfma2(h, br[k + 2 * f + 1][e], z[e]); }
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) { w[2 * e] += half2f(z[e] & 0xFFFFu); w[2 * e + 1] += half2f(z[e] >> 16); }
#endif
    float m = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(w[e]));
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    if (lane == 0) mx[warp] = m;
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < NW; ++k) m = fmaxf(m, mx[k]);
    __syncthreads();
    m = fmaxf(m, 1e-30f);
    const float inv = 127.f / m;
    *(uint2*)(s.out + (long long)r * s.C + c0) = make_uint2(s8x4(w, inv), s8x4(w + 4, inv));
    if (tid == 0) s.sw[r] = m * (1.f / 127.f);
  }
}
