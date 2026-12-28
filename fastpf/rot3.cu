// SPDX-License-Identifier: Apache-2.0
// rot2.cu と同じ回転と INT8 化を、共有メモリーも同期もなしで行う。1 ワープ = 1 トークン。
// 組をまたぐ行列 (9 x 9 か 3 x 3) と組の中のアダマールは順番を替えてよいので、1 スレッドが全部の組の同じ 8 列を持ち、
//   行列 (レジスターの中、f32、係数は引数の定数バンク) → 8 点 + 32 点のアダマール (FP16 を 2 個ずつ、後の 5 段はシャッフル) → INT8
// の順に進む。FP16 に入る前に大きさをトークンごとにそろえる (二乗平均 1) ので、あふれない。
#include "common.cuh"
#ifndef NW
#define NW 9
#endif
constexpr int CC = NW * 256, QN = NW == 9 ? 9 : 3, I4 = NW / QN;
struct Seg { const u16 *x, *g; s8* q; float* qs; const float* nw; };
struct Args { Seg s[3]; const float* sg; int n, S; float M[81]; };
DI u32 hfma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DI u32 hadd(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hsub(u32 a, u32 b) { u32 r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hmaxa(u32 a, u32 b) { u32 r; asm("{ .reg .b32 t; abs.f16x2 t, %2; max.f16x2 %0, %1, t; }" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hpk(float a, float b) { u32 r; asm("{ .reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "f"(a), "f"(b)); return r; }
DI float hlo(u32 a) { float r; asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l; }" : "=f"(r) : "r"(a)); return r; }
DI float hhi(u32 a) { return hlo(a >> 16); }

extern "C" __global__ void rot(const Args a) {
  const int lane = threadIdx.x & 31, c0 = lane * 8, step = gridDim.x * (blockDim.x >> 5);
  int cur = -1;
#if NW == 9
  float w[NW][8];              // 符号 x 正規化の重み
#else
  u32 w[NW][4];                // 符号だけ (BF16 2 個ずつに掛ける XOR)
#endif
  for (int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); i < a.n * a.S; i += step) {
    const int j = i / a.S, t = i - j * a.S;
    const Seg& s = a.s[j];
    if (j != cur) {
      cur = j;
#pragma unroll
      for (int k = 0; k < NW; ++k) {
        const float4 p = *(const float4*)(a.sg + k * 256 + c0), q = *(const float4*)(a.sg + k * 256 + c0 + 4);
#if NW == 9
        w[k][0] = p.x; w[k][1] = p.y; w[k][2] = p.z; w[k][3] = p.w; w[k][4] = q.x; w[k][5] = q.y; w[k][6] = q.z; w[k][7] = q.w;
        if (s.nw) {
          const float4 u = *(const float4*)(s.nw + k * 256 + c0), v = *(const float4*)(s.nw + k * 256 + c0 + 4);
          w[k][0] *= u.x; w[k][1] *= u.y; w[k][2] *= u.z; w[k][3] *= u.w; w[k][4] *= v.x; w[k][5] *= v.y; w[k][6] *= v.z; w[k][7] *= v.w;
        }
#else
        auto m = [](float l, float h) { return (__float_as_uint(l) >> 31 << 15) | (__float_as_uint(h) & 0x80000000u); };
        w[k][0] = m(p.x, p.y); w[k][1] = m(p.z, p.w); w[k][2] = m(q.x, q.y); w[k][3] = m(q.z, q.w);
#endif
      }
    }
    float x[NW][8], ss = 0.f, sn = 0.f;
    const long long o = (long long)t * CC + c0;
    uint4 vx[NW];
#pragma unroll
    for (int k = 0; k < NW; ++k) vx[k] = *(const uint4*)(s.x + o + k * 256);
#if NW == 9
#pragma unroll
    for (int k = 0; k < NW; ++k) {
      ld8(x[k], vx[k]);
#pragma unroll
      for (int e = 0; e < 8; ++e) { ss += x[k][e] * x[k][e]; x[k][e] *= w[k][e]; sn += x[k][e] * x[k][e]; }
    }
#else
    uint4 vg[NW];
#pragma unroll
    for (int k = 0; k < NW; ++k) vg[k] = *(const uint4*)(s.g + o + k * 256);
#pragma unroll
    for (int k = 0; k < NW; ++k) {
      float y[8];
      ld8(x[k], make_uint4(vx[k].x ^ w[k][0], vx[k].y ^ w[k][1], vx[k].z ^ w[k][2], vx[k].w ^ w[k][3])); ld8(y, vg[k]);
#pragma unroll
      for (int e = 0; e < 8; ++e) { x[k][e] *= 0.5f + 0.5f * tanha(0.5f * y[e]); sn += x[k][e] * x[k][e]; }
    }
#endif
#pragma unroll
    for (int b = 1; b < 32; b <<= 1) { sn += __shfl_xor_sync(~0u, sn, b); if (NW == 9 && s.nw) ss += __shfl_xor_sync(~0u, ss, b); }
    const float c = rsqa(sn * (1.f / CC) + 1e-30f), cs = c * (NW == 9 ? 1.f / 16.f : 1.f / 32.f);      // アダマールの正規化も入れる
    u32 h[NW][4];
#pragma unroll
    for (int f = 0; f < I4; ++f)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float y[QN][2];
#pragma unroll
        for (int k = 0; k < QN; ++k)
#pragma unroll
          for (int d = 0; d < 2; ++d) {
            float v = a.M[k * QN] * x[f][2 * e + d];
#pragma unroll
            for (int l = 1; l < QN; ++l) v = __fmaf_rn(a.M[k * QN + l], x[l * I4 + f][2 * e + d], v);
            y[k][d] = v * cs;
          }
#pragma unroll
        for (int k = 0; k < QN; ++k) h[k * I4 + f][e] = hpk(y[k][0], y[k][1]);
      }
#pragma unroll
    for (int b = 1; b < I4; b <<= 1)             // o_in: 1,024 点のうち、組をまたぐ 4 点
#pragma unroll
      for (int k = 0; k < NW; ++k)
        if (!(k & b))
#pragma unroll
          for (int e = 0; e < 4; ++e) { const u32 p = h[k][e], q = h[k | b][e]; h[k][e] = hadd(p, q); h[k | b][e] = hsub(p, q); }
    const u32 one = 0x3C003C00u, neg = 0xBC00BC00u;
#pragma unroll
    for (int k = 0; k < NW; ++k) {
#pragma unroll
      for (int e = 0; e < 4; ++e) h[k][e] = hfma(h[k][e], 0xBC003C00u, prmt(h[k][e], 0, 0x1032u));
#pragma unroll
      for (int b = 1; b < 4; b <<= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (!(e & b)) { const u32 p = h[k][e], q = h[k][e | b]; h[k][e] = hadd(p, q); h[k][e | b] = hsub(p, q); }
    }
#pragma unroll
    for (int b = 1; b < 32; b <<= 1) {
      const u32 f = (lane & b) ? neg : one;
#pragma unroll
      for (int k = 0; k < NW; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) h[k][e] = hfma(h[k][e], f, __shfl_xor_sync(~0u, h[k][e], b));
    }
    u32 m = 0;
#pragma unroll
    for (int k = 0; k < NW; ++k)
#pragma unroll
      for (int e = 0; e < 4; ++e) m = hmaxa(m, h[k][e]);
#pragma unroll
    for (int b = 1; b < 32; b <<= 1) m = hmaxa(m, __shfl_xor_sync(~0u, m, b));
    const float mx = fmaxf(hlo(m), hhi(m)), inv = fminf(127.f * rcpa(fmaxf(mx, 1e-4f)) * 0.9999f, 30000.f);
    const u32 vi = hpk(inv, inv);
#pragma unroll
    for (int k = 0; k < NW; ++k) {
      u32 b[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) b[e] = hfma(h[k][e], vi, 0x66006600u);      // 1536 を足すと下位 8 bit が丸めた値
      *(uint2*)(s.q + o + k * 256) = make_uint2(prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
    }
    if (lane == 0) s.qs[t] = rcpa(hlo(vi) * c) * (NW == 9 && s.nw ? rsqa(ss * (1.f / CC) + 1e-6f) : 1.f);
  }
}
