#pragma once
// SPDX-License-Identifier: Apache-2.0
// デコード用カーネルの共通部。BF16 の詰め替えなどは prefill/trunk/common.cuh と同じ考え方。
typedef unsigned long long u64; typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8; typedef signed char s8; typedef long long i64;
#define DI __device__ __forceinline__
constexpr u32 ALL = 0xffffffffu;
constexpr float EPS = 1e-6f;
DI u32 su(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DI float bflo(u32 w) { return __uint_as_float(w << 16); }
DI float bfhi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
DI u32 pack2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DI u32 hpack(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DI float h2f(u32 h) { float f; asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.f32.f16 %0, t;\n}" : "=f"(f) : "r"(h & 0xffffu)); return f; }
DI float rsqa(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI float tanha(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI float xs(float v, int d) { return __shfl_xor_sync(ALL, v, d); }
DI void ld8f(float (&x)[8], const float* p) {
  const float4 a = ((const float4*)p)[0], b = ((const float4*)p)[1];
  x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
DI void st8f(float* p, const float (&x)[8]) { ((float4*)p)[0] = make_float4(x[0], x[1], x[2], x[3]); ((float4*)p)[1] = make_float4(x[4], x[5], x[6], x[7]); }
DI uint4 hpk8(const float (&x)[8]) { return make_uint4(hpack(x[0], x[1]), hpack(x[2], x[3]), hpack(x[4], x[5]), hpack(x[6], x[7])); }
DI uint4 bpk8(const float (&x)[8]) { return make_uint4(pack2(x[0], x[1]), pack2(x[2], x[3]), pack2(x[4], x[5]), pack2(x[6], x[7])); }
DI void hld8(float (&x)[8], const uint4& v) {
  x[0] = h2f(v.x); x[1] = h2f(v.x >> 16); x[2] = h2f(v.y); x[3] = h2f(v.y >> 16); x[4] = h2f(v.z); x[5] = h2f(v.z >> 16); x[6] = h2f(v.w); x[7] = h2f(v.w >> 16);
}
DI void bld8(float (&x)[8], const uint4& v) {
  x[0] = bflo(v.x); x[1] = bfhi(v.x); x[2] = bflo(v.y); x[3] = bfhi(v.y); x[4] = bflo(v.z); x[5] = bfhi(v.z); x[6] = bflo(v.w); x[7] = bfhi(v.w);
}
DI void mma_h(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 1 ワープの中で 256 点のアダマール変換 (1 スレッド = 連続する 8 個)。正規化はしない
DI void fwht256(float (&y)[8], int l) {
#pragma unroll
  for (int h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) if (!(j & h)) { const float a = y[j], b = y[j | h]; y[j] = a + b; y[j | h] = a - b; }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float sg = (l & d) ? -1.f : 1.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = xs(y[j], d) + sg * y[j];
  }
}
// 32 個の値を 32 レーンで持ち寄り、レーン l に l 番目の和を残す
DI float scatter32(float (&v)[32], int l) {
  int m = 16;
#pragma unroll
  for (int k = 0; k < 5; ++k, m >>= 1)
#pragma unroll
    for (int i = 0; i < 16; ++i) if (i < m) {
      const float a = v[i], b = v[i + m]; const bool up = l & m;
      v[i] = (up ? b : a) + __shfl_xor_sync(ALL, up ? a : b, m);
    }
  return v[0];
}
constexpr int LDU = 3136;      // u の 1 本の間隔 (f16)。本体 2304 / 3072 の後ろに、eora の B u が 32 個付く
