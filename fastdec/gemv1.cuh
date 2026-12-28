#pragma once
#ifndef DEP
#define DEP 3
#endif
#ifndef EARLY
#define EARLY 0               // 1: 最初の重みの読みを、表と x の準備より先に出す (1 CTA が 1 回しか走らないので、始めの待ちがそのまま時間になる)
#endif
struct Seg { const u8 *q, *hi; const u16 *sc, *A; const u16* u; float* out; int rows, cols, bits, ldu, ldo, pad; };
struct Args { Seg s[8]; int S, nb; u16 blk[160]; };     // blk: 種類 << 12 | 行 / 16
struct Sm { u32 lut[1024]; float sum[2][128][8]; u16 x[1][LDU]; };       // x はこの後ろに min(S, 8) 行
DI void ldg4(uint4& v, const uint4* p) { asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); }
DI void ldg2(uint2& v, const uint2* p) { asm volatile("ld.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); }
DI void ldg1(u32& v, const u16* p) { asm volatile("ld.global.u16 %0, [%1];" : "=r"(v) : "l"(p)); }
DI void prep(const Seg& s, int n0, int m, Sm& sm) {
  const int tid = threadIdx.x, C = s.cols; constexpr int W = LDU / 8;
#pragma unroll 1
  for (int i = tid; i < m * W; i += blockDim.x) { const int n = i / W, c = i % W; if (c * 8 < C + 32) *(uint4*)&sm.x[n][c * 8] = *(const uint4*)(s.u + (i64)(n0 + n) * s.ldu + c * 8); }
  static const __constant__ float M4[8] = {0.128395f, 0.3880483f, 0.6567591f, 0.9423405f, 1.2562312f, 1.6180464f, 2.0690172f, 2.7325895f};
  static const __constant__ float M5[16] = {0.0659805f, 0.1983227f, 0.331824f, 0.4673115f, 0.6057003f, 0.7480425f, 0.8955948f, 1.0499164f,
                                            1.2130193f, 1.3876137f, 1.5775354f, 1.7885486f, 2.0300245f, 2.3189867f, 2.692283f, 3.2617583f};
#pragma unroll 1
  for (int i = tid; i < (s.bits == 5 ? 1024 : s.bits == 4 ? 256 : 0); i += blockDim.x) {
    float v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      int c = (i >> (4 * k)) & 15;
      if (s.bits == 5) { c |= ((i >> (8 + k)) & 1) << 4; v[k] = c >= 16 ? M5[c - 16] : -M5[15 - c]; } else v[k] = c >= 8 ? M4[c - 8] : -M4[7 - c];
    }
    sm.lut[i] = hpack(v[0], v[1]);
  }
}
template <int BITS, int NR> DI void half(const Seg& s, int row0, int c2, int n0, int m, Sm& sm, float (&tot)[4]) {
  const int lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3, NH = NR >> 1, R0 = c2 * NH; const bool on = r < m;
  const u32 lut = su(sm.lut), xp = su(sm.x[on ? r : 0]) + 32 * q + R0 * 256;
  const i64 t0 = (i64)(row0 >> 4) * NR + R0;                           // この半分の最初のタイル (並びは FORMAT.md)
  uint4 v[NH][2]; uint2 hb[NH]; float sc[2][2];
  tot[0] = tot[1] = tot[2] = tot[3] = 0;
  auto load = [&](int R) __attribute__((always_inline)) {
    // volatile の asm にして、読み込みを全部先頭へ集められる (レジスターがあふれる) のを防ぐ
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const u8* k = s.q + (t0 + R) * 1024 + (r + 8 * h) * 64 + 8 * q; uint2 a, b; ldg2(a, (const uint2*)k); ldg2(b, (const uint2*)(k + 32)); v[R][h] = make_uint4(a.x, a.y, b.x, b.y);
      if (BITS == 5) { const u16* z = (const u16*)(s.hi + (t0 + R) * 256 + (r + 8 * h) * 16) + q; u32 y0, y1; ldg1(y0, z); ldg1(y1, z + 4); (h ? hb[R].y : hb[R].x) = y0 | y1 << 16; }
    }
  };
#pragma unroll
  for (int R = 0; R < DEP && R < NH; ++R) load(R);
  if (EARLY) { prep(s, n0, m, sm); __syncthreads(); }
#pragma unroll
  for (int R = 0; R < NH; ++R) {
    if (R + DEP < NH) load(R + DEP);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const u16* z = s.sc + (i64)(row0 + r + 8 * h) * NR * (BITS == 5 ? 2 : 1) + (R0 + R) * (BITS == 5 ? 2 : 1);
      if (BITS == 5) { const u32 y = *(const u32*)z; sc[h][0] = h2f(y); sc[h][1] = h2f(y >> 16); } else sc[h][0] = h2f(*z);
    }
    float d[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      uint4 b[2]; const u32 bp = xp + R * 256 + e * 128;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(b[0].x), "=r"(b[0].y), "=r"(b[0].z), "=r"(b[0].w) : "r"(bp));
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(b[1].x), "=r"(b[1].y), "=r"(b[1].z), "=r"(b[1].w) : "r"(bp + 16));
      if (!on) b[0] = b[1] = make_uint4(0, 0, 0, 0);
      const u32 B[8] = {b[0].x, b[0].y, b[0].z, b[0].w, b[1].x, b[1].y, b[1].z, b[1].w};
      const u32 W[2][2] = {{e ? v[R][0].z : v[R][0].x, e ? v[R][0].w : v[R][0].y}, {e ? v[R][1].z : v[R][1].x, e ? v[R][1].w : v[R][1].y}};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        u32 a[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int k = 2 * st + i, j = k & 3; const u32 g = W[h][k >> 2]; u32 o = j ? (g >> (8 * j - 2)) & 0x3fcu : (g << 2) & 0x3fcu;
            if (BITS == 5) { const u32 c = h ? hb[R].y : hb[R].x, n = 16 * e + 2 * k; o |= n < 10 ? (c << (10 - n)) & 0xc00u : (c >> (n - 10)) & 0xc00u; }
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a[h][i]) : "r"(lut + o));
          }
        mma_h(d, a[0][0], a[1][0], a[0][1], a[1][1], B[2 * st], B[2 * st + 1]);
      }
      if (BITS == 5) { tot[0] += sc[0][e] * d[0]; tot[1] += sc[0][e] * d[1]; tot[2] += sc[1][e] * d[2]; tot[3] += sc[1][e] * d[3]; d[0] = d[1] = d[2] = d[3] = 0; }
    }
    if (BITS == 4) { tot[0] += sc[0][0] * d[0]; tot[1] += sc[0][0] * d[1]; tot[2] += sc[1][0] * d[2]; tot[3] += sc[1][0] * d[3]; }
  }
  if (s.A && c2 == 0) {
    const u32* a0 = (const u32*)(s.A + (i64)(row0 + r) * 32) + q; const u32* a1 = a0 + 64 * 2; const u32* b = (const u32*)(sm.x[on ? r : 0] + NR * 128) + q;
#pragma unroll
    for (int st = 0; st < 2; ++st) mma_h(tot, a0[8 * st], a1[8 * st], a0[8 * st + 4], a1[8 * st + 4], on ? b[8 * st] : 0, on ? b[8 * st + 4] : 0);
  }
}
// f16 の小さい行列 (行優先のまま。24-32 行)
DI void half16(const Seg& s, int row0, int c2, int m, Sm& sm, float (&tot)[4]) {
  const int lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3; const bool on = r < m, lv[2] = {row0 + r < s.rows, row0 + r + 8 < s.rows}; tot[0] = tot[1] = tot[2] = tot[3] = 0;
#pragma unroll 1
  for (int R = 0; R < 9; ++R) {
    uint4 v[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) { const uint4* p = (const uint4*)(s.q + ((i64)(lv[h] ? row0 + r + 8 * h : 0) * 2304 + (c2 * 9 + R) * 128) * 2 + 32 * q);
#pragma unroll
      for (int e = 0; e < 4; ++e) ldg4(v[h][e], p + (e >> 1) * 8 + (e & 1)); }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint4 b = on ? *(const uint4*)(sm.x[r] + (c2 * 9 + R) * 128 + (e >> 1) * 64 + 16 * q + (e & 1) * 8) : make_uint4(0, 0, 0, 0); const uint4 &x = v[0][e], &y = v[1][e];
      mma_h(tot, x.x, y.x, x.y, y.y, b.x, b.y); mma_h(tot, x.z, y.z, x.w, y.w, b.z, b.w);
    }
  }
}
