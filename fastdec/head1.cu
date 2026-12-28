// SPDX-License-Identifier: Apache-2.0
// lm_head の 4 段。段の中の行 → トークン番号 (ids)、30 tanh(x / 30)、最大値 (値の上位 32 ビット : 番号の補数) まで 1 本で済ませる。
// どの段も、1 ワープが 1 回に読む分を連続した番地に置く (w4.upload_head)。
//   head4 : 4 ビットの段 (gemv1.cuh と同じタイル) と、生の 58 行 (f16)
//   head3 : 3 ビットの段。[行 / 16][列 / 256] ごとに [h][レーン] 16 B と [h][レーン] 8 B
//   headt : トレリスの段。[行 / 32][16 状態 x 9][組 4][レーン] 16 B。レーン = (行 r, タイル q)
#include "dcommon.cuh"
#include "gemv1.cuh"
#include "trellis.cuh"
struct HArgs { Seg s; float* lg; u64* best; int S, ng; };            // s.A = ids (u32)、s.ldo = logits の行間隔
struct TArgs { Seg s; float* lg; u64* best; const s8* lut; int S, ng; };   // s.sc = 行ごとの倍率
#ifdef RAW                   // 標準の lm_head の代わりに使うとき。30 tanh は呼び出し側が後で掛ける
DI float cap30(float x) { return x; }
#else
DI float cap30(float x) { return 30.f * tanha(x * (1.f / 30.f)); }
#endif
DI u64 hkey(float v, u32 id) { const u32 b = __float_as_uint(v); return (u64)(b & 0x80000000u ? ~b : b | 0x80000000u) << 32 | (0xffffffffu - id); }
DI void hbest(u64* p, u64 k) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const u64 o = __shfl_xor_sync(ALL, k, d); k = k > o ? k : o; }
  if ((threadIdx.x & 31) == 0) atomicMax(p, k);
}
// 行の和 y(行, n) を書き出す。R 行 x m トークンをスレッドで分担する
template <class F> DI void emit(const u32* ids, int row0, int R, int rows, int n0, int m, float* lg, int ldo, u64* best, F y) {
#pragma unroll 1
  for (int n = 0; n < m; ++n) {
    u64 k = 0;
#pragma unroll 1
    for (int i = threadIdx.x; i < R; i += blockDim.x) if (row0 + i < rows) { const u32 id = ids[row0 + i]; const float v = cap30(y(i, n)); lg[(i64)(n0 + n) * ldo + id] = v; const u64 z = hkey(v, id); k = k > z ? k : z; }
    if (((int)threadIdx.x & ~31) < R) hbest(best + n0 + n, k);
  }
}
extern "C" __global__ __launch_bounds__(512, 2) void head4(const HArgs a) {      // 1 CTA = 128 行
  extern __shared__ __align__(16) char raw[]; Sm& sm = *(Sm*)raw; Seg s = a.s; s.A = 0;                // half の中の s.A は eora の行列。ここでは番号の表なので渡さない
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, b = blockIdx.x % a.ng, n0 = blockIdx.x / a.ng * 8, m = min(8, a.S - n0), c2 = warp & 1, g = warp >> 1, row0 = b * 128 + g * 16;
  prep(s, n0, m, sm); __syncthreads();
  float t[4]; if (row0 >= s.rows) t[0] = t[1] = t[2] = t[3] = 0; else if (s.bits == 4) half<4, 18>(s, row0, c2, n0, m, sm, t); else half16(s, row0, c2, m, sm, t);
#pragma unroll
  for (int i = 0; i < 4; ++i) sm.sum[c2][g * 16 + (lane >> 2) + 8 * (i >> 1)][2 * (lane & 3) + (i & 1)] = t[i];
  __syncthreads();
  emit((const u32*)a.s.A, b * 128, 128, s.rows, n0, m, a.lg, s.ldo, a.best, [&](int i, int n) { return sm.sum[0][i][n] + sm.sum[1][i][n]; });
}
struct Sm3 { u32 lut[64]; float sum[256][8]; u16 x[1][LDU]; };
extern "C" __global__ __launch_bounds__(512, 2) void head3(const HArgs a) {      // 1 CTA = 256 行
  extern __shared__ __align__(16) char raw[]; Sm3& sm = *(Sm3*)raw; const Seg& s = a.s;
  static const __constant__ float M3[4] = {0.2450942f, 0.7560053f, 1.3439093f, 2.1519456f};
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, q = lane & 3, b = blockIdx.x % a.ng, n0 = blockIdx.x / a.ng * 8, m = min(8, a.S - n0), g16 = b * 16 + warp; const bool on = r < m;
#pragma unroll 1
  for (int i = tid; i < m * 288; i += blockDim.x) { const int n = i / 288, c = i % 288; *(uint4*)&sm.x[n][c * 8] = *(const uint4*)(s.u + (i64)(n0 + n) * s.ldu + c * 8); }
  if (tid < 64) { const int c0 = tid & 7, c1 = tid >> 3; sm.lut[tid] = hpack(c0 >= 4 ? M3[c0 - 4] : -M3[3 - c0], c1 >= 4 ? M3[c1 - 4] : -M3[3 - c1]); }
  __syncthreads();
  float tot[4] = {0, 0, 0, 0}; const u32 lut = su(sm.lut), xp = su(sm.x[on ? r : 0]); uint4 nx[2]; uint2 ny[2];
  const u8* p0 = s.q + (i64)g16 * 9 * 1536;
  auto load = [&](int R) __attribute__((always_inline)) {
#pragma unroll
    for (int h = 0; h < 2; ++h) { ldg4(nx[h], (const uint4*)(p0 + R * 1536 + h * 512) + lane); ldg2(ny[h], (const uint2*)(p0 + R * 1536 + 1024 + h * 256) + lane); }
  };
  load(0);
#pragma unroll 1
  for (int R = 0; R < 9; ++R) {
    u32 w[2][6]; float sc[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) { w[h][0] = nx[h].x; w[h][1] = nx[h].y; w[h][2] = nx[h].z; w[h][3] = nx[h].w; w[h][4] = ny[h].x; w[h][5] = ny[h].y; }
    if (R < 8) load(R + 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) { const u32 y = *(const u32*)(s.sc + (i64)(g16 * 16 + r + 8 * h) * 18 + 2 * R); sc[h][0] = h2f(y); sc[h][1] = h2f(y >> 16); }
#pragma unroll
    for (int e = 0; e < 2; ++e) {                              // 128 列ごと (倍率の単位)
      float d[4] = {0, 0, 0, 0};
#pragma unroll
      for (int g = 0; g < 2; ++g) {                            // レーンの 16 列
        const u32 bp = xp + (R * 256 + e * 128 + g * 64 + q * 16) * 2; uint4 v[2];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0].x), "=r"(v[0].y), "=r"(v[0].z), "=r"(v[0].w) : "r"(bp));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[1].x), "=r"(v[1].y), "=r"(v[1].z), "=r"(v[1].w) : "r"(bp + 16));
        if (!on) v[0] = v[1] = make_uint4(0, 0, 0, 0);
        const u32 B[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          u32 A[2][2];
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int bit = 6 * (e * 16 + g * 8 + st * 2 + i), W = bit >> 5, o = bit & 31; u32 t;             // 2 列 = 6 ビット。4 倍した番地にする
              if (o < 2) t = w[h][W] << (2 - o); else if (o <= 26) t = w[h][W] >> (o - 2); else t = __funnelshift_r(w[h][W], w[h][W + 1], o - 2);
              t &= 0xfc; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(A[h][i]) : "r"(lut + t));
            }
          mma_h(d, A[0][0], A[1][0], A[0][1], A[1][1], B[2 * st], B[2 * st + 1]);
        }
      }
      tot[0] += sc[0][e] * d[0]; tot[1] += sc[0][e] * d[1]; tot[2] += sc[1][e] * d[2]; tot[3] += sc[1][e] * d[3];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) sm.sum[warp * 16 + r + 8 * (i >> 1)][2 * q + (i & 1)] = tot[i];
  __syncthreads();
  emit((const u32*)s.A, b * 256, 256, s.rows, n0, m, a.lg, s.ldo, a.best, [&](int i, int n) { return sm.sum[i][n]; });
}
// 入力は 16 ビットの整数を上下 2 本の int8 にする。重みは u8 (値 + 128) なので、最後に x の和の 128 倍を引く
constexpr int G = 4;                                          // 1 ワープ = 8 行 x 4 組
struct SmT { Tab lut; int sum[256][16]; int xs[16]; float sc[8]; s8 x[1][2320]; };   // x は 2 min(S, 8) 行
DI void ldm4(u32 (&a)[4], u32 p) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(p)); }
DI void mma_i(int (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
extern "C" __global__ __launch_bounds__(256, 4) void headt(const TArgs a) {      // 1 CTA = 256 行 (8 ワープ x 32 行)
  extern __shared__ __align__(16) char raw[]; SmT& sm = *(SmT*)raw; const Seg& s = a.s;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, q = lane & 3, b = blockIdx.x % a.ng, n0 = blockIdx.x / a.ng * 8, m = min(8, a.S - n0);
  mktab(sm.lut, (const u32*)a.lut, tid, blockDim.x);
  if (warp < m) {                                             // 1 ワープが 1 トークン、1 レーン 72 列
    float v[72], mx = 1e-8f;
#pragma unroll 1
    for (int i = 0; i < 9; ++i) { float t[8]; hld8(t, *(const uint4*)(s.u + (i64)(n0 + warp) * s.ldu + lane * 72 + i * 8));
#pragma unroll
      for (int e = 0; e < 8; ++e) { v[i * 8 + e] = t[e]; mx = fmaxf(mx, fabsf(t[e])); } }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) mx = fmaxf(mx, xs(mx, d));
    const float inv = 32512.f / mx; if (lane == 0) sm.sc[warp] = mx * (1.f / 32512.f / 36.f); int sh = 0, sl = 0;
#pragma unroll 1
    for (int i = 0; i < 18; ++i) {                            // 4 列ずつ: 列 c = 576 t + 4 y → 位置 (y / 2) 32 + (y & 1) 16 + 4 t
      const int c = lane * 72 + i * 4, t = c / 576, y = (c % 576) >> 2; u32 hi = 0, lo = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const int z = __float2int_rn(v[i * 4 + e] * inv), h = (z + 128) >> 8, l = z - h * 256; sh += h; sl += l; hi |= (u32)(h & 255) << (8 * e); lo |= (u32)(l & 255) << (8 * e); }
      const int o = (y >> 1) * 32 + (y & 1) * 16 + 4 * t; *(u32*)&sm.x[2 * warp][o] = hi; *(u32*)&sm.x[2 * warp + 1][o] = lo;
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { sh += __shfl_xor_sync(ALL, sh, d); sl += __shfl_xor_sync(ALL, sl, d); }
    if (lane == 0) { sm.xs[2 * warp] = sh * 128; sm.xs[2 * warp + 1] = sl * 128; }
  }
  __syncthreads();
  int acc[G][4]; uint4 nw[G]; u32 pv[G];
  const int rg = b * 8 + warp; const uint4* p = (const uint4*)(s.q + (i64)min(rg, (s.rows - 1) >> 5) * 32 * 576);     // 行の組が無いワープも、同じ手順だけ踏む
#pragma unroll
  for (int g = 0; g < G; ++g) { ldg4(nw[g], p + (8 * G + g) * 32 + lane); pv[g] = nw[g].w; ldg4(nw[g], p + g * 32 + lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[g][i] = 0; }
  const int ar = (lane & 7) + ((lane >> 3) & 1) * 8; const bool on = ar < 2 * m; const u32 ax = su(sm.x[on ? ar : 0]) + (lane >> 4) * 16;
#pragma unroll 1
  for (int u = 0; u < 9; ++u) {
    uint4 cw[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { cw[g] = nw[g]; if (u < 8) ldg4(nw[g], p + ((u + 1) * G + g) * 32 + lane); }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      u32 A[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) ldm4(A[e], ax + (u * 8 + k * 2 + e) * 32);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const u32 w = k == 0 ? cw[g].x : k == 1 ? cw[g].y : k == 2 ? cw[g].z : cw[g].w; u32 B[4];
        B[0] = dec(__funnelshift_r(w, pv[g], 24), pv[g], sm.lut); B[1] = dec(w >> 16, w >> 24, sm.lut); B[2] = dec(w >> 8, w >> 16, sm.lut); B[3] = dec(w, w >> 8, sm.lut); pv[g] = w;
        mma_i(acc[g], A[0], B[0], B[1]); mma_i(acc[g], A[1], B[2], B[3]);
      }
    }
  }
  // acc: [行列演算の行 = 2 n + (上 / 下)] x [重みの行 = 組の中の 2 q + i]
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int mr = (i >> 1) * 8 + r; if (mr < 2 * m) sm.sum[(warp * G + g) * 8 + 2 * q + (i & 1)][mr] = acc[g][i] - sm.xs[mr]; }
  __syncthreads();
  emit((const u32*)s.A, b * 256, 256, s.rows, n0, m, a.lg, s.ldo, a.best, [&](int i, int n) { return ((float)sm.sum[i][2 * n] * 256.f + (float)sm.sum[i][2 * n + 1]) * sm.sc[n] * h2f(s.sc[b * 256 + i]); });
}
