// SPDX-License-Identifier: Apache-2.0
// 残差の合成をまとめた 1 本: 前の副層の更新に conv を掛けて h に足し、残差ソースと h を softmax で混ぜ、RMS 正規化して
// 次の射影の入力 (INT8 + 128 列ごとの倍率、または BF16) を書く。DRAM は「各ソース 1 回読み、h と出力を 1 回書き」だけ。
// 1 スレッド = 8 列、288 スレッドで 1 トークン。CTA は連続する TK トークンを順に処理し、conv の前の行と重みは
// レジスターに持ち続ける。
//   NB: 残差ソースの数 (0-4)、NQ: 問い合わせの数 (1 / 3)、NM: メッセージの問い合わせの数 (0 / 1 / 3)
#include "common.cuh"
#ifndef TK
#define TK 8
#endif
constexpr int C = 2304, NW = 9;
constexpr float EPS = 1e-6f, D = 1.f / 2304.f, KAP = 0.4472135901451111f, TEMP = 0.02083333395421505f;
constexpr int NS = NB + 1;
constexpr int NR = NS * (1 + NQ) + (NM ? 3 + 2 * NM : 0);  // 1 回目の縮約の個数

struct Args {
  const u16 *prev, *upd;        // 更新前の h (0 = 境界)、更新 (0 = conv なし)
  const float *cw, *st;         // conv の重み [C][4]、状態 [C][3] (古い順、0 = 0)
  float* st_out;                // 最後の 3 行 [C][3]
  u16* hout;                    // 更新後の h (0 = 書かない)
  const u16* bs[4];
  const float* q;               // [NQ][C]
  const float* nw[3];           // 正規化の重み (0 = 1)
  u16* xb[3];                   // 出力 BF16 (0 = 書かない)
  s8* xq[3];                    // 出力 INT8 (0 = 書かない)
  float* xs[3];                 // その倍率 [S][18]
  const u16* ms[2];             // メッセージの元
  const float* mq;              // [NM][C]
  float* coef;                  // [S][max(NQ, NM)][4]: rms_x, a, b, rms_m (m^ = a s0 + b s1)
  int S, T0, E;                 // S = ブロックの長さ。行 T0 から E の手前までを処理する (番地はブロックの先頭から数えたもの)
};

template <int N>
DI void reduce(float (&v)[N], float* red, int warp, int lane) {  // 288 スレッドの和を全スレッドへ
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) v[i] += __shfl_xor_sync(~0u, v[i], s);
#pragma unroll
  for (int i = 0; i < N; ++i)
    if (lane == i) red[warp * 32 + i] = v[i];
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) t += lane < N ? red[w * 32 + lane] : 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = __shfl_sync(~0u, t, i);
}

extern "C" __global__ __launch_bounds__(288) void mix(const Args a) {
  __shared__ float red[2][NW * 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = tid * 8;
  const int t0 = a.T0 + blockIdx.x * TK, t1 = min(t0 + TK, a.E);
  float w[4][8], u[4][8], q[NQ][8], nw[NQ][8], mq[NM ? NM : 1][8];
#pragma unroll
  for (int j = 0; j < NQ; ++j) {
    if (NB) {
      const float4 x = ((const float4*)(a.q + j * C + c0))[0], y = ((const float4*)(a.q + j * C + c0))[1];
      q[j][0] = x.x; q[j][1] = x.y; q[j][2] = x.z; q[j][3] = x.w; q[j][4] = y.x; q[j][5] = y.y; q[j][6] = y.z; q[j][7] = y.w;
    }
    if (a.nw[j]) {
      const float4 x = ((const float4*)(a.nw[j] + c0))[0], y = ((const float4*)(a.nw[j] + c0))[1];
      nw[j][0] = x.x; nw[j][1] = x.y; nw[j][2] = x.z; nw[j][3] = x.w; nw[j][4] = y.x; nw[j][5] = y.y; nw[j][6] = y.z; nw[j][7] = y.w;
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) nw[j][e] = 1.f;
    }
  }
#pragma unroll
  for (int j = 0; j < NM; ++j) {
    const float4 x = ((const float4*)(a.mq + j * C + c0))[0], y = ((const float4*)(a.mq + j * C + c0))[1];
    mq[j][0] = x.x; mq[j][1] = x.y; mq[j][2] = x.z; mq[j][3] = x.w; mq[j][4] = y.x; mq[j][5] = y.y; mq[j][6] = y.z; mq[j][7] = y.w;
  }
  if (a.upd) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float4 x = ((const float4*)a.cw)[c0 + e];
      w[0][e] = x.x; w[1][e] = x.y; w[2][e] = x.z; w[3][e] = x.w;
    }
#pragma unroll
    for (int r = 1; r < 4; ++r) {  // t0 - 3 .. t0 - 1
      const int t = t0 - 4 + r;
      if (t >= 0) ld8(u[r], *(const uint4*)(a.upd + (long long)t * C + c0));
      else
#pragma unroll
        for (int e = 0; e < 8; ++e) u[r][e] = a.st ? a.st[(c0 + e) * 3 + 3 + t] : 0.f;
    }
  }
  for (int t = t0; t < t1; ++t) {
    const long long o = (long long)t * C + c0;
    float s[NS][8], m[2][8];
    uint4 rb[NB ? NB : 1], rp, ru, rm[2];
#pragma unroll
    for (int i = 0; i < NB; ++i) rb[i] = *(const uint4*)(a.bs[i] + o);
    if (a.prev) rp = *(const uint4*)(a.prev + o);
    if (a.upd) ru = *(const uint4*)(a.upd + o);
    if (NM) { rm[0] = *(const uint4*)(a.ms[0] + o); rm[1] = *(const uint4*)(a.ms[1] + o); }
#pragma unroll
    for (int i = 0; i < NB; ++i) ld8(s[i], rb[i]);
    float(&h)[8] = s[NB];
    if (a.prev) ld8(h, rp);
    else
#pragma unroll
      for (int e = 0; e < 8; ++e) h[e] = 0.f;
    if (a.upd) {
#pragma unroll
      for (int e = 0; e < 8; ++e) { u[0][e] = u[1][e]; u[1][e] = u[2][e]; u[2][e] = u[3][e]; }
      ld8(u[3], ru);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float y = (w[0][e] * u[0][e] + w[1][e] * u[1][e] + w[2][e] * u[2][e] + w[3][e] * u[3][e] + u[3][e]) * KAP;
        h[e] = rbf(rbf(y) + h[e]);
      }
    }
    if (a.hout) *(uint4*)(a.hout + o) = pk8(h);
    // 1 回目の縮約: 二乗和、内積
    float v[NR];
    int k = 0;
#pragma unroll
    for (int i = 0; i < NS; ++i) {
      float z = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) z += s[i][e] * s[i][e];
      v[k++] = z;
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        z = 0.f;
        if (NB)
#pragma unroll
          for (int e = 0; e < 8; ++e) z += s[i][e] * q[j][e];
        v[k++] = z;
      }
    }
    if (NM) {
      ld8(m[0], rm[0]); ld8(m[1], rm[1]);
      float z0 = 0.f, z1 = 0.f, z2 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { z0 += m[0][e] * m[0][e]; z1 += m[1][e] * m[1][e]; z2 += m[0][e] * m[1][e]; }
      v[k++] = z0; v[k++] = z1; v[k++] = z2;
#pragma unroll
      for (int j = 0; j < NM; ++j) {
        z0 = z1 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { z0 += m[0][e] * mq[j][e]; z1 += m[1][e] * mq[j][e]; }
        v[k++] = z0; v[k++] = z1;
      }
    }
    reduce(v, red[0], warp, lane);
    float ri[NS], x[NQ][8], r2[NQ];
#pragma unroll
    for (int i = 0; i < NS; ++i) ri[i] = rsqa(v[i * (1 + NQ)] * D + EPS);
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      float p[NS], mx = -1e30f, sum = 0.f;
#pragma unroll
      for (int i = 0; i < NS; ++i) { p[i] = v[i * (1 + NQ) + 1 + j] * ri[i] * TEMP; mx = fmaxf(mx, p[i]); }
#pragma unroll
      for (int i = 0; i < NS; ++i) { p[i] = __expf(p[i] - mx); sum += p[i]; }
      sum = 1.f / sum;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[j][e] = 0.f;
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        const float c = p[i] * sum * ri[i];
#pragma unroll
        for (int e = 0; e < 8; ++e) x[j][e] += c * s[i][e];
      }
      float z = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) z += x[j][e] * x[j][e];
      r2[j] = z;
    }
    reduce(r2, red[1], warp, lane);
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      const float g = r2[j] * D + EPS, r = rsqa(g);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[j][e] *= nw[j][e];
      if (a.xq[j]) {
        const float am = fmaxf(amax16(x[j]), 1e-30f), inv = 127.f / am;
        *(uint2*)(a.xq[j] + o) = make_uint2(s8x4(x[j], inv), s8x4(x[j] + 4, inv));
        if ((tid & 15) == 0) a.xs[j][(long long)t * 18 + (tid >> 4)] = am * (1.f / 127.f) * r;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) x[j][e] *= r;
      if (a.xb[j]) *(uint4*)(a.xb[j] + o) = pk8(x[j]);
      if (NM && tid == j) a.coef[((long long)t * (NQ > NM ? NQ : NM) + j) * 4] = g * r;
    }
    if (NM) {
      k = NS * (1 + NQ);
      const float r0 = rsqa(v[k] * D + EPS), r1 = rsqa(v[k + 1] * D + EPS), cr = v[k + 2] * D;
#pragma unroll
      for (int j = 0; j < NM; ++j) {
        const float l0 = v[k + 3 + 2 * j] * r0 * TEMP, l1 = v[k + 4 + 2 * j] * r1 * TEMP;
        const float p1 = 1.f / (1.f + __expf(l0 - l1)), ca = (1.f - p1) * r0, cb = p1 * r1;
        const float g = ca * ca * v[k] * D + cb * cb * v[k + 1] * D + 2.f * ca * cb * cr + EPS, r = rsqa(g);
        float* cf = a.coef + ((long long)t * (NQ > NM ? NQ : NM) + j) * 4;
        if (NQ < NM && j >= NQ && tid == j) cf[0] = (r2[0] * D + EPS) * rsqa(r2[0] * D + EPS);
        if (tid == j) { cf[1] = ca * r; cf[2] = cb * r; cf[3] = g * r; }
      }
    }
  }
  if (t1 == a.S && a.upd && a.st_out && t0 < t1)
#pragma unroll
    for (int e = 0; e < 8; ++e)
#pragma unroll
      for (int r = 1; r < 4; ++r) a.st_out[(c0 + e) * 3 + r - 1] = u[r][e];
}
