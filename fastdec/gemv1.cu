// SPDX-License-Identifier: Apache-2.0
// 射影の行列積 (1-8 行、1 行向けに調整)。符号は 16 行 x 128 列のタイル (1 KB の連続) に並べ、レーンが 32 B を続けて読む。
//   4 ビット: [行 / 16][列 / 128][レーン r, q][h][e][8 B]。h = 行 r + 8 h、e = 列 64 e + 16 q から 16 個
//   5 ビット目: [行 / 16][列 / 128][レーン][h][e] u16
// 1 ワープ = 16 行 x 列の半分。DEP 回分の読み込みを先に出す (計算より読み込みの待ちが長いため)
#include "dcommon.cuh"
#include "gemv1.cuh"
// 1 CTA = PER 行 (スレッド数 = 4 PER)
#ifndef CPS
#define CPS 2                 // 1 SM に同時に載せる CTA の数 (512 スレッドのとき 2 → レジスター 64 個まで)
#endif
extern "C" __global__ __launch_bounds__(512, CPS) void gemv(const Args a) {
  extern __shared__ __align__(16) char raw[]; Sm& sm = *(Sm*)raw;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x % a.nb, n0 = blockIdx.x / a.nb * 8, m = min(8, a.S - n0), c2 = warp & 1, g = warp >> 1;
  const Seg& s = a.s[a.blk[b] >> 12]; const int row0 = ((a.blk[b] & 0xfff) + g) * 16;
  const bool early = EARLY && row0 < s.rows && (s.bits == 4 || s.bits == 5);
  if (!early) { prep(s, n0, m, sm); __syncthreads(); }
  float t[4]; if (row0 >= s.rows) t[0] = t[1] = t[2] = t[3] = 0;
  else if (s.bits == 4) { if (s.cols == 2304) half<4, 18>(s, row0, c2, n0, m, sm, t); else half<4, 24>(s, row0, c2, n0, m, sm, t); }
  else if (s.bits == 5) half<5, 18>(s, row0, c2, n0, m, sm, t); else half16(s, row0, c2, m, sm, t);
  const int r = lane >> 2, q = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) sm.sum[c2][g * 16 + r + 8 * (i >> 1)][2 * q + (i & 1)] = t[i];
  __syncthreads();
#pragma unroll 1
  for (int i = tid; i < (int)blockDim.x / 4 * m; i += blockDim.x) {
    const int n = i % m, k = i / m, row = (a.blk[b] & 0xfff) * 16 + k; if (row < s.rows) s.out[(i64)(n0 + n) * s.ldo + row] = sm.sum[0][k][n] + sm.sum[1][k][n];
  }
}
