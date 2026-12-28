#pragma once
// トレリス符号の展開 (エキスパート用、moe5.cu)。trellis.cuh と同じ結果を、少ない命令で出す (制限は命令の数)。
//   c = 状態のハッシュ (16 ビット)。表の番号 = c の下位 10 ビット ^ (c >> 9)、選択 = c の上位 6 ビット (回転 2、符号 4)。
//   V = (c << 16) ^ ((c << 7) & 0x7f0000) とすると、上位 6 ビットが選択、次の 10 ビットが表の番号になる。64 倍の 64 ビットの積 1 回で 2 つに分かれる。
//   倍率 64 を定数で書くと、コンパイラーがシフト 2 つと論理演算に分けてしまうので、スレッド数 512 から実行時に作る。
//   表は v と 0x01010100 - v を並べた 8 バイト。表はファイル全体の共有変数にする (番地が定数になり、番地の足し算が消える)
typedef unsigned long long ull;
#ifndef SELB
#define SELB 2                // 選択の表の 1 個のバイト数。4: 番地の計算が要らない (銀行の衝突は 2 回)、2: 1 行に収まる (番地の計算が 1 つ増える)
#endif
#if SELB == 2
typedef u16 sel_t;
#else
typedef u32 sel_t;
#endif
#ifndef SB                     // 共有変数の先頭の番地。sm_90 以降は 1024 (予約分)、それより前は 0。違っていたらカーネルが止まる
#if __CUDA_ARCH__ >= 900
#define SB 1024
#else
#define SB 0
#endif
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#ifndef NV2
#define NV2 0                 // 1: 表に -v も並べて 8 バイトにする (引き算は消えるが、銀行の衝突が増えて遅い)
#endif
#if NV2
typedef ull lut_t;
#else
typedef u32 lut_t;
#endif
struct Tab { sel_t sel[256 / sizeof(sel_t)]; lut_t lut[1024]; };      // カーネルは、これを先頭に置いた構造体 1 つだけを共有変数にする (番地 SB から始まる)
constexpr u32 K1 = 0x88b5u, K2 = 0xdb2du;
DI u32 dec(u32 f, u32 f8, u32 k64) {
  const u32 b = f ^ (f8 & 0xffu), x = b * K1, x7 = b * (K1 << 7), Y = x7 ^ (x & 0xff80u);
  const u32 V = (Y * (K2 << 9)) ^ ((Y * K2) & 0x7f0000u); u32 lo, hi;
  asm("{\n.reg .u64 t;\nmul.wide.u32 t, %2, %3;\nmov.b64 {%0,%1}, t;\n}" : "=r"(lo), "=r"(hi) : "r"(V), "r"(k64));
  u32 v, n, t, o;
#if !NV2
  asm volatile("ld.shared.b32 %0, [%1+256+" STR(SB) "];" : "=r"(v) : "r"(lo >> 20)); n = 0x01010100u - v;
#else
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2+256+" STR(SB) "];" : "=r"(v), "=r"(n) : "r"(lo >> 19));
#endif
#if SELB == 2
  asm volatile("ld.shared.u16 %0, [%1+" STR(SB) "];" : "=r"(t) : "r"(hi + hi));
#else
  asm volatile("ld.shared.b32 %0, [%1+" STR(SB) "];" : "=r"(t) : "r"(hi * 4));
#endif
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o) : "r"(v), "r"(n), "r"(t)); return o;
}
DI void ldl(u32 (&v)[2], const u32* lut, int tid) {                     // 512 スレッドで表の元を読み始める (書くのは mktab。間にほかの読みを出せる)
#pragma unroll
  for (int k = 0; k < 2; ++k) asm volatile("ld.global.b32 %0, [%1];" : "=r"(v[k]) : "l"(lut + tid + 512 * k));
}
DI void mktab(Tab& TB, const u32 (&l)[2], int tid) {
#pragma unroll
  for (int k = 0; k < 2; ++k) { const u32 v = l[k] ^ 0x80808080u;
#if NV2
    TB.lut[tid + 512 * k] = (ull)(0x01010100u - v) << 32 | v; }
#else
    TB.lut[tid + 512 * k] = v; }
#endif
  if (tid < 64) { const int rot = tid >> 4; u32 v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) v |= (u32)(((k + rot) & 3) + 4 * ((tid >> k) & 1)) << (4 * k);
    TB.sel[tid] = (sel_t)v; }
}
