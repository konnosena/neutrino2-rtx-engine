// SPDX-License-Identifier: Apache-2.0
// k / v の射影の後: 長さ 4 の因果 conv (固定、またはトークンごとの重みを足す版) → k は頭ごとのノルムの上限、v は RMS 正規化 →
// [8][S][128] BF16 へ並べ替え。1 スレッド = 8 列、前半 128 スレッドが k、後半が v。CTA は連続する TK トークンを順に処理する。
//   DYN = 1: 重み = sw[j][c] + wp[t][頭][j] (j = 0 が現在のトークン)、係数 1/3
#include "common.cuh"
#ifndef TK
#define TK 8
#endif
constexpr float KAP = DYN ? 0.3333333432674408f : 0.4472135901451111f;
struct Args {
  const u16* x[2];              // k, v の生の射影 [S][ldx]
  const float* w[2];            // DYN = 0: [1024][4] (古い順)、DYN = 1: [4][1024]
  const u16* wp[2];             // DYN = 1: [S][ldwp]
  const float* st[2];           // [1024][3] 古い順 (0 = 0)
  float* st_out[2];
  u16* out[2];                  // [8][hs][128]
  long long hs;                 // 頭の間隔 (要素数)
  int S, ldx, ldwp;
};
extern "C" __global__ void kv(const Args a) {
  const int tid = threadIdx.x, iv = tid >> 7, c0 = (tid & 127) * 8, hd = c0 >> 7;
  const int t0 = blockIdx.x * TK, t1 = min(t0 + TK, a.S);
  const u16* x = a.x[iv];
  float w[4][8], u[4][8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (DYN) {
#pragma unroll
      for (int j = 0; j < 4; ++j) w[3 - j][e] = a.w[iv][j * 1024 + c0 + e];
    } else {
      const float4 f = ((const float4*)a.w[iv])[c0 + e];
      w[0][e] = f.x; w[1][e] = f.y; w[2][e] = f.z; w[3][e] = f.w;
    }
  }
#pragma unroll
  for (int r = 1; r < 4; ++r) {
    const int t = t0 - 4 + r;
    if (t >= 0) ld8(u[r], *(const uint4*)(x + (long long)t * a.ldx + c0));
    else
#pragma unroll
      for (int e = 0; e < 8; ++e) u[r][e] = a.st[iv] ? a.st[iv][(c0 + e) * 3 + 3 + t] : 0.f;
  }
#pragma unroll 1
  for (int t = t0; t < t1; ++t) {
    const uint4 v = *(const uint4*)(x + (long long)t * a.ldx + c0);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    if (DYN) {
      const uint2 p = *(const uint2*)(a.wp[iv] + (long long)t * a.ldwp + hd * 4);
      d[3] = bflo(p.x); d[2] = bfhi(p.x); d[1] = bflo(p.y); d[0] = bfhi(p.y);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) { u[0][e] = u[1][e]; u[1][e] = u[2][e]; u[2][e] = u[3][e]; }
    ld8(u[3], v);
    float y[8], n = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      y[e] = rbf(((w[0][e] + d[0]) * u[0][e] + (w[1][e] + d[1]) * u[1][e] + (w[2][e] + d[2]) * u[2][e] + (w[3][e] + d[3]) * u[3][e] + u[3][e]) * KAP);
      n += y[e] * y[e];
    }
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) n += __shfl_xor_sync(~0u, n, s);
    const float f = iv ? rsqa(n * (1.f / 128.f) + 1e-6f) : fminf(1.f, 22.627416610717773f / (sqrtf(n) + 1e-6f));
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] *= f;
    *(uint4*)(a.out[iv] + a.hs * hd + (long long)t * 128 + (c0 & 127)) = pk8(y);
  }
  if (t1 == a.S && t0 < t1 && a.st_out[iv])
#pragma unroll
    for (int e = 0; e < 8; ++e)
#pragma unroll
      for (int r = 1; r < 4; ++r) a.st_out[iv][(c0 + e) * 3 + r - 1] = u[r][e];
}
