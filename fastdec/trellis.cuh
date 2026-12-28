#pragma once
// トレリス符号の展開 (エキスパートと lm_head で共通)
// 状態 → 重み 4 個 (u8 = 値 + 128)。f = 下位 16 ビットに状態 (上はゴミでよい)、f8 = f >> 8 (下位 8 ビットだけ使う)。
// 論理演算とシフトは 1 分割で 2 クロックに 1 命令、IMAD は別の演算器なので、シフトを掛け算の定数へ移してある:
//   y = x ^ (x >> 7) は 2^7 倍して (x << 7) ^ (x & 0xff80)、d = c ^ (c >> 9) は 2^22 倍して (c << 22) ^ (c << 13 & ..)。左へのシフトは掛け算の定数に含める。
//   回転 2 ビットと符号 4 ビットは、c の上位 6 ビットで sel を引き、v と -v の 8 バイトから PRMT で選ぶ (-v は桁上がりが出ないので 0x01010100 - v)
#ifdef SEL32
typedef u32 sel_t;
#else
typedef u16 sel_t;             // 64 個で 128 B = 共有メモリーの 1 行。32 レーンがどれを引いても、銀行の衝突が起きない
#endif
struct Tab { u32 lut[1024]; sel_t sel[64]; };
constexpr u32 K1 = 0x88b5u, K2 = 0xdb2du;
DI u32 dec(u32 f, u32 f8, const Tab& T) {
  const u32 b = f ^ (f8 & 0xffu), x = b * K1, x7 = b * (K1 << 7), Y = x7 ^ (x & 0xff80u);
  const u32 D = (Y * (K2 << 15)) ^ ((Y * (K2 << 6)) & 0x1fc00000u), U = Y * (K2 << 9); u32 v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(su(T.lut) + (D >> 20)));
#ifdef ABL                    // 計測用: 展開を省く
  return f;
#endif
#ifdef PR0
  return __byte_perm(v, 0x01010100u - v, T.sel[U >> 26]);
#endif
  u32 o; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o) : "r"(v), "r"(0x01010100u - v), "r"((u32)T.sel[U >> 26])); return o;     // __byte_perm は選択の値に余分な AND を掛ける
}
DI void mktab(Tab& T, const u32* lut, int tid, int nt) {
  for (int i = tid; i < 1024; i += nt) T.lut[i] = lut[i] ^ 0x80808080u;
  if (tid < 64) { const int rot = tid >> 4; u32 v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) v |= (u32)(((k + rot) & 3) + 4 * ((tid >> k) & 1)) << (4 * k);
    T.sel[tid] = (sel_t)v; }
}
