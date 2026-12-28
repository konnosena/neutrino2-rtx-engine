// SPDX-License-Identifier: Apache-2.0
// 残差の合成をまとめた 1 本 (mix2.cu の速い版。式は同じ): 前の副層の更新に conv を掛けて h に足し、残差ソースと h を softmax で混ぜ、
// RMS 正規化して次の射影の入力 (INT8 + 128 列ごとの倍率、または BF16) を書く。DRAM は「各ソース 1 回読み、h と出力を 1 回書き」だけ。
// 1 スレッド = 8 列、288 スレッドで 1 トークン。CTA は連続する TK トークンを順に処理する。conv の前の 3 行は BF16 のまま持つ。
//   NB: 残差ソースの数 (0-4)、NQ: 問い合わせの数 (1 / 3)、NM: メッセージの問い合わせの数 (0 / 1 / 3)
//   ROT=1: 出力をその場で回転し、トークンごとに倍率 1 個の INT8 で書く (rot3.cu と同じ式。BF16 への途中の丸めと、もう 1 本の起動がなくなる)
//   AH: 先に読んでおくトークンの数 (0 が最速だった)
#include "common.cuh"
// FP16 2 個ずつの演算 (trunk/rot3.cu と同じ)
DI u32 hfma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DI u32 hadd(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hsub(u32 a, u32 b) { u32 r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hmaxa(u32 a, u32 b) { u32 r; asm("{ .reg .b32 t; abs.f16x2 t, %2; max.f16x2 %0, %1, t; }" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hpk(float a, float b) { u32 r; asm("{ .reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "f"(a), "f"(b)); return r; }
DI float hlo(u32 a) { float r; asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l; }" : "=f"(r) : "r"(a)); return r; }
DI float hhi(u32 a) { return hlo(a >> 16); }
#ifndef TK
#define TK 8
#endif
constexpr int C = 2304, NW = 9;
constexpr float EPS = 1e-6f, D = 1.f / 2304.f, KAP = 0.4472135901451111f, TEMP = 0.02083333395421505f;
#ifndef ROT
#define ROT 0
#endif
#ifndef AH
#define AH 0
#endif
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
  const float *rs, *rM;         // 回転: 符号 [C]、9 x 9 の行列
  s8* rq[3]; float* rqs[3];     // [S][C]、[S]
  u16* xm[3];                   // 混ぜたメッセージ m^ = a s0 + b s1 の BF16 (0 = 書かない)。gate4.cu が使う
};

// 288 スレッドの和を全スレッドへ。N 個 (P = 2 のべきへ切り上げ) をワープの中で半分ずつ交換して足し (レーン l に l 番の和が残る)、
// ワープの間は共有メモリーで足す。1 個ずつ 5 回の交換を N 個ぶん行うより命令が少ない。
template <int N>
DI void reduce(float (&v)[N], float* red, int warp, int lane) {
  constexpr int P = N > 16 ? 32 : N > 8 ? 16 : N > 4 ? 8 : N > 2 ? 4 : N > 1 ? 2 : 1;
  static_assert(N <= 32, "");
  float z[P];
#pragma unroll
  for (int i = 0; i < P; ++i) z[i] = i < N ? v[i] : 0.f;
#pragma unroll
  for (int n = P / 2; n >= 1; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; ++i) { const bool h = lane & n; const float g = h ? z[i] : z[i + n], k = h ? z[i + n] : z[i]; z[i] = k + __shfl_xor_sync(~0u, g, n); }
  float t = z[0];
#pragma unroll
  for (int n = P; n < 32; n <<= 1) t += __shfl_xor_sync(~0u, t, n);
  if (lane < N) red[warp * 32 + lane] = t;
  __syncthreads();
  t = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) t += lane < N ? red[w * 32 + lane] : 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = __shfl_sync(~0u, t, i);
}

// 動的な共有メモリー。大きさは呼び出し側が渡す: 2304 + ROT * NQ * 9252 バイト (16 の倍数へ切り上げ)
struct Sm {
#if ROT
  float4 rz[NQ][NW][64];
#endif
  float red[2][NW * 32];
#if ROT
  float rmx[NQ][NW];
#endif
};
extern "C" __global__ __launch_bounds__(288) void mix(const Args a) {
  extern __shared__ __align__(16) char smem_[];
  Sm& sm = *(Sm*)smem_; auto& red = sm.red;
  float4 cw[8];
#if ROT
  auto& rz = sm.rz; auto& rmx = sm.rmx;
  float M[NW]; u32 sg[8];
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = tid * 8;
  const int t0 = a.T0 + blockIdx.x * TK, t1 = min(t0 + TK, a.E);
#if ROT
#pragma unroll
  for (int k = 0; k < NW; ++k) M[k] = a.rM[warp * NW + k] * (1.f / 16.f);
#pragma unroll
  for (int e = 0; e < 8; ++e) sg[e] = __float_as_uint(a.rs[c0 + e]) & 0x80000000u;
#endif
  uint4 up[3];                                    // conv の前の 3 行 (BF16 のまま)
  float q[NQ][8], nw[NQ][8], mq[NM ? NM : 1][8];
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
    for (int e = 0; e < 8; ++e) cw[e] = ((const float4*)a.cw)[c0 + e];
#pragma unroll
    for (int r = 0; r < 3; ++r) {                 // t0 - 3 .. t0 - 1
      const int t = t0 - 3 + r;
      up[r] = t >= 0 ? *(const uint4*)(a.upd + (long long)t * C + c0) : make_uint4(0, 0, 0, 0);
    }
  }
  struct Row { uint4 rb[NB ? NB : 1], rp, ru, rm[2]; } rw[AH + 1];
  auto fetch = [&](Row& w, int t) {
    if (t >= t1) return;
    const long long o = (long long)t * C + c0;
#pragma unroll
    for (int i = 0; i < NB; ++i) w.rb[i] = *(const uint4*)(a.bs[i] + o);
    if (a.prev) w.rp = *(const uint4*)(a.prev + o);
    if (a.upd) w.ru = *(const uint4*)(a.upd + o);
    if (NM) { w.rm[0] = *(const uint4*)(a.ms[0] + o); w.rm[1] = *(const uint4*)(a.ms[1] + o); }
  };
#pragma unroll
  for (int i = 0; i < AH; ++i) fetch(rw[i], t0 + i);
#pragma unroll 1
  for (int t = t0; t < t1; ++t) {
    const long long o = (long long)t * C + c0;
    float s[NS][8], m[2][8];
    fetch(rw[AH], t + AH);
    const uint4 (&rb)[NB ? NB : 1] = rw[0].rb; const uint4 &rp = rw[0].rp, &ru = rw[0].ru; const uint4 (&rm)[2] = rw[0].rm;
#pragma unroll
    for (int i = 0; i < NB; ++i) ld8(s[i], rb[i]);
    float(&h)[8] = s[NB];
    if (a.prev) ld8(h, rp);
    else
#pragma unroll
      for (int e = 0; e < 8; ++e) h[e] = 0.f;
    if (a.upd) {
      float u[4][8];
#pragma unroll
      for (int r = 0; r < 3; ++r) ld8(u[r], up[r]);
      if (t < 3 && a.st)                          // ブロックの頭の 3 行だけ: 前のブロックの続き (状態は f32)
#pragma unroll
        for (int r = 0; r < 3; ++r)
          if (r < 3 - t)
#pragma unroll
            for (int e = 0; e < 8; ++e) u[r][e] = a.st[(c0 + e) * 3 + t + r];
      ld8(u[3], ru);
      up[0] = up[1]; up[1] = up[2]; up[2] = ru;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float4 w = cw[e]; const float y = (w.x * u[0][e] + w.y * u[1][e] + w.z * u[2][e] + w.w * u[3][e] + u[3][e]) * KAP;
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
#pragma unroll
    for (int i = 0; i < AH; ++i) rw[i] = rw[i + 1];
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
      sum = rcpa(sum);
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
#if ROT
    u32 hh[NQ][4];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      float(&y)[8] = x[j]; const float r = rsqa(r2[j] * D + EPS);
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = __uint_as_float(__float_as_uint(y[e] * nw[j][e] * r) ^ sg[e]);
      rz[j][warp][2 * lane] = make_float4(y[0], y[1], y[2], y[3]); rz[j][warp][2 * lane + 1] = make_float4(y[4], y[5], y[6], y[7]);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      float y[8]; u32 h[4];
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = 0.f;
#pragma unroll
      for (int k = 0; k < NW; ++k) {               // 組をまたぐ 9 x 9 を先に掛ける (アダマールとは順番を替えてよい)
        const float4 p = rz[j][k][2 * lane], q_ = rz[j][k][2 * lane + 1];
        y[0] += M[k] * p.x; y[1] += M[k] * p.y; y[2] += M[k] * p.z; y[3] += M[k] * p.w;
        y[4] += M[k] * q_.x; y[5] += M[k] * q_.y; y[6] += M[k] * q_.z; y[7] += M[k] * q_.w;
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) h[e] = hpk(y[2 * e], y[2 * e + 1]);
      // 256 点のアダマールは FP16 を 2 個ずつ (二乗平均 1 にそろえてあるのであふれない)
#pragma unroll
      for (int e = 0; e < 4; ++e) h[e] = hfma(h[e], 0xBC003C00u, prmt(h[e], 0, 0x1032u));
#pragma unroll
      for (int b = 1; b < 4; b <<= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (!(e & b)) { const u32 p = h[e], q_ = h[e | b]; h[e] = hadd(p, q_); h[e | b] = hsub(p, q_); }
#pragma unroll
      for (int b = 1; b < 32; b <<= 1) {
        const u32 f = (lane & b) ? 0xBC00BC00u : 0x3C003C00u;
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = hfma(h[e], f, __shfl_xor_sync(~0u, h[e], b));
      }
      u32 mx = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) mx = hmaxa(mx, h[e]);
#pragma unroll
      for (int k = 1; k < 32; k <<= 1) mx = hmaxa(mx, __shfl_xor_sync(~0u, mx, k));
      if (lane == 0) rmx[j][warp] = fmaxf(hlo(mx), hhi(mx));
#pragma unroll
      for (int e = 0; e < 4; ++e) hh[j][e] = h[e];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      float mx = 1e-4f; u32 b[4];
#pragma unroll
      for (int k = 0; k < NW; ++k) mx = fmaxf(mx, rmx[j][k]);
      const float inv = fminf(127.f * rcpa(mx) * 0.9999f, 30000.f); const u32 vi = hpk(inv, inv);
#pragma unroll
      for (int e = 0; e < 4; ++e) b[e] = hfma(hh[j][e], vi, 0x66006600u);       // 1536 を足すと下位 8 bit が丸めた値
      *(uint2*)(a.rq[j] + o) = make_uint2(prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
      if (tid == 0) a.rqs[j][t] = rcpa(hlo(vi));
    }
    if (0)
#endif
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
        if (a.xm[j]) {
          float y[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) y[e] = ca * r * m[0][e] + cb * r * m[1][e];
          *(uint4*)(a.xm[j] + o) = pk8(y);
        }
      }
    }
  }
  if (t1 == a.S && a.upd && a.st_out && t0 < t1)
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      float u[8]; ld8(u, up[r]);
      if (a.S - 3 + r < 0)      // 3 トークンに満たないブロックでは前の状態が残る
#pragma unroll
        for (int e = 0; e < 8; ++e) u[e] = a.st ? a.st[(c0 + e) * 3 + a.S + r] : 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) a.st_out[(c0 + e) * 3 + r] = u[e];
    }
}
