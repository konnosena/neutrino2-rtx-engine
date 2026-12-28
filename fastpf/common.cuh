// SPDX-License-Identifier: Apache-2.0
// 一部 (cp.async / mbarrier / ldmatrix の包み、s8 への丸め) は NemoChonk GB10 の csrc_gb10/tpf/tpf_common.cuh
// (Apache-2.0, Copyright 2026 NemoChonk GB10 contributors) から取り、変更した。
#pragma once
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef signed char s8;
#define DI __device__ __forceinline__

DI u32 su(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DI float bflo(u32 w) { return __uint_as_float(w << 16); }
DI float bfhi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
DI u32 pack2(float lo, float hi) {  // BF16 へ (最近接偶数)
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DI float rbf(float x) { return bflo(pack2(x, 0.f)); }
DI u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DI float rsqa(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI float tanha(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI void ld8(float (&x)[8], const uint4& v) {
  x[0] = bflo(v.x); x[1] = bfhi(v.x); x[2] = bflo(v.y); x[3] = bfhi(v.y);
  x[4] = bflo(v.z); x[5] = bfhi(v.z); x[6] = bflo(v.w); x[7] = bfhi(v.w);
}
DI uint4 pk8(const float (&x)[8]) { return make_uint4(pack2(x[0], x[1]), pack2(x[2], x[3]), pack2(x[4], x[5]), pack2(x[6], x[7])); }
// |v| <= 127 の 4 個を INT8 へ: 1.5 * 2^23 を足した下位 8 bit が丸めた値になる
DI u32 s8x4(const float* y, float inv) {
  u32 b[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) b[e] = __float_as_uint(__fmaf_rn(y[e], inv, 12582912.f));
  return prmt(prmt(b[0], b[1], 0x0040u), prmt(b[2], b[3], 0x0040u), 0x5410u);
}
DI void ldsm4(u32* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
// 8 個 (128 列 = 16 スレッドのうちの自分の分) の絶対値の最大を半ワープで取る
DI float amax16(const float (&y)[8]) {
  float m = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(y[e]));
#pragma unroll
  for (int s = 1; s < 16; s <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, s));
  return m;
}
