// SPDX-License-Identifier: Apache-2.0
// 注意の出力 [S][3072] に sigmoid(o_gate) を掛け、128 列ごとの倍率つき INT8 にする (o_proj の入力)。1 スレッド = 8 列。
#include "common.cuh"
extern "C" __global__ void ogq(const u16* a, const u16* g, s8* q, float* qs, int S) {
  constexpr int C = 3072;
  const int tid = threadIdx.x;
  // CTA = 256 スレッド = 128 列 x 16 個。続き番号でトークンを順にたどる
  for (int b = blockIdx.x, n = S * 24 / 16 + (S * 24 % 16 != 0); b < n; b += gridDim.x) {
    const int k = b * 16 + (tid >> 4);        // 128 列の塊の番号
    const long long o = (long long)k * 128 + (tid & 15) * 8;
    if (k >= S * (C / 128)) continue;
    const uint4 va = *(const uint4*)(a + o), vg = *(const uint4*)(g + o);
    float x[8], y[8];
    ld8(x, va); ld8(y, vg);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= 0.5f + 0.5f * tanha(0.5f * y[e]);
    float m = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(x[e]));
    const u32 mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) m = fmaxf(m, __shfl_xor_sync(mask, m, s));
    m = fmaxf(m, 1e-30f);
    const float inv = 127.f / m;
    *(uint2*)(q + o) = make_uint2(s8x4(x, inv), s8x4(x + 4, inv));
    if ((tid & 15) == 0) qs[k] = m * (1.f / 127.f);
  }
}
