// SPDX-License-Identifier: Apache-2.0
// mbarrier と cp.async の補助関数は NemoChonk GB10 (Apache-2.0, Copyright 2026 NemoChonk GB10 contributors) から。
// Neutrino-2 のエキスパート (SwiGLU、8/128) をまとめて計算するプリフィル用カーネル。
// 重みはトレリス符号のまま読み、行列演算 (INT8 m16n8k32) のオペランドの並びでレジスターに直接展開する。
//   mo_xprep : x を回転 (符号 -> 9x9 直交 -> 長さ 256 の Hadamard) して int8 にする。1 トークン 1 回。
//   mo_count / mo_plan / mo_fill : 枠 (トークン, エキスパート) をエキスパートごとに集め、最大 128 枠のブロックに切る。
//   mo_main  : SM ごとに 1 CTA が常駐し、ブロックを 1 つずつ取る。前半 = gate/up、活性化、h の回転、後半 = 出力側。
//   mo_fin   : f32 の和を BF16 にする。
// 重みの並び: 32 行 x 576 列のタイル。1 タイル = 9 ラウンド x (行ごとに 16 状態 = 重み 64 個)、行はレーン方向に交互。
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#ifndef RS
#define RS 3               // 先読みリングの段数
#endif
#ifndef PAIR
#define PAIR 4             // 行列演算を交代で使う相手 (同じ SM 分割のワープ)
#endif
#ifndef EPI
#define EPI 7              // 計測用: ビット 0 = 活性化、1 = 出力の加算、2 = h の回転
#endif
#ifndef RG
#define RG 2               // 1 段に入れるラウンド数。待ち合わせは段ごとなので、多いほど同期が減る
#endif
#ifndef PD
#define PD (RS - 1)        // 何段先を読み込むか
#endif
#ifndef AB
#define AB 2               // x (行列演算の A) を先に読んでおくレジスターの面数。2 か 4。AB - 1 枚先まで読む
#endif
#ifndef LP
#define LP 3               // 段の何番目の半ラウンドで PD 段先を読み始めるか (0-3)。リングは 3 段で、段の頭 (0) に 2 段先を読むと、
                           // 空きを待つ所で全ワープが毎段そろってしまう。遅らせると、進みのずれを LP / 4 段まで許せる
#endif
#ifndef SG
#define SG -1              // 計測用: 0 以上なら、同じ演算器を使う 2 ワープの片方を SG + 1 半ラウンド遅らせて始める (LP > SG が要る)。1 は、わざとずらさない形より遅い
#endif
#ifndef MTSTEP
#define MTSTEP 2           // 枚数 (16 枠の組) ごとに専用のループを作る。2 なら偶数へ切り上げ
#endif
namespace {
constexpr int BM = 128, NW = 8, NT = NW * 32, D = 2304, HD = 1152, LDX = RG * 64 + 16;   // LDX: ldmatrix の衝突を避ける行間隔
constexpr int XC = 32768;                               // 1 回のトークン数の上限。sx の XC 個目から後ろに、int8 化した x の行ごとの和を置く (run.py の S_MAX と同じ値)
constexpr int XB = BM * LDX, PB = 8 * 512, TB = 8 * 512;                      // x、重み、タイル末尾の 1 段の大きさ
struct Side { const uint8_t* pay; const int64_t* off; const uint8_t* bits; const uint16_t* rs; const float* sg; const float* q9; };
struct Blk { int e, s, n; };
struct Prm {
  Side g, d;                       // 入力側 (gate/up)、出力側
  const uint32_t* lut;
  const int8_t* xq; const float* sx;
  const int* tok; const float* w; const Blk* blk; int* ctl;     // ctl[0] = ブロック数、ctl[1] = 次のブロック
  float* out; uint8_t* scr;        // scr: CTA ごとの h (f16 と int8)
};
constexpr int SCR = BM * HD * 3;
struct Sm {
  uint32_t lut[1024], sel[64];     // 値 + 128、PRMT の選び方 (回転 2 ビット、符号 4 ビット)
  uint8_t x[RS][XB], p[RS][RG * PB], t[TB];
  unsigned long long full[RS], empty[RS], turn[NW];
  uint4 st[2][162], th[NT];        // 番地の表。st: 段ごと (下の mo_main)、th: スレッドごと (gemm の先頭)。毎段の割り算を無くす
  int tok[BM]; float w[BM], s[BM]; int c[BM]; Blk b;       // c = -128 x (行の和)。重みを + 128 のまま掛けた分の補正
#ifdef PROF
  unsigned long long pr[NW][12]; unsigned t0[NW];
#endif
};
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// ptxas が番地を [R + UR + imm] に畳むと不正命令になるので、見えない 0 との xor で止める
__device__ __forceinline__ void cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void cp16p(uint32_t d, const void* s, uint64_t pol) { asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "l"(pol) : "memory"); }
__device__ __forceinline__ uint64_t evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
#if __CUDA_ARCH__ >= 900 && !defined(MB_SOFT)
#define MB_STATE
__device__ __forceinline__ void mb_init(unsigned long long* b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sa(b)), "r"(n)); }
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
#ifdef NOSYNC
  return;
#endif
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sa(b)) : "memory"); }
__device__ __forceinline__ void mb_cp(unsigned long long* b) {
#ifdef NOSYNC
  return;
#endif
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sa(b)) : "memory"); }
__device__ __forceinline__ void mb_wait(unsigned long long* b, uint32_t par, uint32_t add = 0) {
#ifdef NOSYNC
  return;
#endif
#ifdef SAFE    // 開発用: 終わらない待ちを打ち切ってエラーにする
  for (int i = 0; i < (1 << 20); ++i) {
    int ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.s32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"((b ? sa(b) : 0u) + add), "r"(par) : "memory");
    if (ok) return;
  }
  asm volatile("trap;\n"); return;
#endif
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"((b ? sa(b) : 0u) + add), "r"(par) : "memory");
}
__device__ __forceinline__ void mb_waita(uint32_t p, uint32_t par) { mb_wait((unsigned long long*)nullptr, par, p); }     // 番地で渡す版
__device__ __forceinline__ void mb_cpa(uint32_t p) {
#ifndef NOSYNC
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(p) : "memory");
#endif
}
#else
#define MB_LAG 1
#include "mbar.cuh"
#define MB_STATE Mb mbq
#define mb_init(b, n) mbq.init(sa(b), n)
#define mb_arrive(b) mbq.arrive(sa(b))
#define mb_cpa(p) mbq.cp(p)
#define mb_waita(p, par) mbq.wait(p, par)
#endif
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void waitg() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldm(uint32_t (&a)[4], uint32_t p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(p));
}
// 重み (B) は値 + 128 の u8 のまま掛ける
__device__ __forceinline__ void mma(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// コンパイル時の繰り返し。f(ic<I>) を I = L .. H - 1 で呼ぶ
template <int I> struct ic { static constexpr int v = I; };
template <int I, int H, class F> __device__ __forceinline__ void sfor(F&& f) { if constexpr (I < H) { f(ic<I>{}); sfor<I + 1, H>(f); } }
__device__ __forceinline__ uint32_t fsr(uint32_t hi, uint32_t lo, uint32_t n) { return __funnelshift_rc(lo, hi, n); }  // (hi:lo) >> n
// 8 エキスパートの和は固定小数点で足す。整数の足し算は順番によらないので、出力は毎回同じになる (f32 の原子加算は順番で末尾が変わる)。
// 刻み 2^-18、範囲 +-8192。32 ビット 2 個を 64 ビットの原子加算 1 回に詰める (下の桁上がりは取り出すときに戻す)
constexpr float FX = 262144.f;
__device__ __forceinline__ void red2(float* p, float a, float b) {      // a, b は FX 倍してある
#if defined(NOATOM)
  if (a == 1.2345f && b == 5.4321f) p[0] = a;
#elif defined(FSUM)
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(a), "f"(b) : "memory");
#else
  const int64_t v = ((int64_t)__float2int_rn(b) << 32) + (int64_t)__float2int_rn(a);
  asm volatile("red.global.add.u64 [%0], %1;\n" ::"l"(p), "l"(v) : "memory");
#endif
}
// 1 行 1 ラウンド (64 重み) のうち、レーン位置 q が受け持つ 4 状態。prev = 前のラウンドの最後の語
template <int B> __device__ __forceinline__ void win(uint32_t (&s)[4], uint32_t p, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int q) {
  if (B == 4) {
    s[0] = fsr(p, w0, 28 - 4 * q); s[1] = w0 >> (12 - 4 * q); s[2] = fsr(w0, w1, 28 - 4 * q); s[3] = w1 >> (12 - 4 * q);
  } else if (B == 5) {
    s[0] = fsr(p, w0, 27 - 5 * q); s[1] = q < 2 ? w0 >> (7 - 5 * q) : fsr(w0, w1, 39 - 5 * q);
    s[2] = fsr(w0, w1, 19 - 5 * q); s[3] = ((w1 << 16) | w2) >> (15 - 5 * q);
  } else if (B == 7) {
    s[0] = fsr(p, w0, 25 - 7 * q); s[1] = fsr(w0, w1, 29 - 7 * q);
    s[2] = q < 1 ? fsr(w0, w1, 1) : fsr(w1, w2, 33 - 7 * q); s[3] = q < 1 ? fsr(w1, w2, 5) : ((w2 << 16) | w3) >> (21 - 7 * q);
  } else if (B == 8) {
    s[0] = fsr(p, w0, 24 - 8 * q); s[1] = fsr(w0, w1, 24 - 8 * q); s[2] = fsr(w1, w2, 24 - 8 * q); s[3] = fsr(w2, w3, 24 - 8 * q);
  } else {
    s[0] = fsr(p, w0, 26 - 6 * q); s[1] = q < 1 ? w0 >> 2 : fsr(w0, w1, 34 - 6 * q);
    s[2] = q < 2 ? fsr(w0, w1, 10 - 6 * q) : fsr(w1, w2, 42 - 6 * q); s[3] = fsr(w1, w2, 18 - 6 * q);
  }
}
__device__ __forceinline__ float bf(uint32_t u) { return __int_as_float((int)(u << 16)); }
__device__ __forceinline__ uint32_t tobf(float f) {          // 最近接偶数丸め
  uint32_t u = (uint32_t)__float_as_int(f); return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
__device__ __forceinline__ float rs2(uint16_t h) { return fmaxf(__half2float(*(__half*)&h), 1e-6f); }
__device__ __forceinline__ uint32_t hpack(float a, float b) { return __half_as_ushort(__float2half_rn(a)) | (uint32_t)__half_as_ushort(__float2half_rn(b)) << 16; }
__device__ __forceinline__ float hval(uint32_t u) { return __half2float(__ushort_as_half((unsigned short)u)); }
__device__ __forceinline__ float xs(float v, int d) { return __shfl_xor_sync(0xffffffffu, v, d); }
__device__ __forceinline__ float wmax(float m) { for (int d = 16; d; d >>= 1) m = fmaxf(m, xs(m, d)); return m; }

#ifdef MT8
#define MTF 8
#else
#define MTF ((n + 15) >> 4)
#endif
#ifdef PROF
#define TICK(i) do { if ((threadIdx.x & 31) == 0) { unsigned t_ = (unsigned)clock(); S.pr[threadIdx.x >> 5][i] += t_ - S.t0[threadIdx.x >> 5]; S.t0[threadIdx.x >> 5] = t_; } } while (0)
#else
#define TICK(i)
#endif
// 片側の GEMM。P = 0: gate/up (K = 2304)、P = 1: 出力側 (K = 1152)。行 256 本 x 9 回、各回 K を 64 ずつ流す。MT: 枠 16 本の組の数。
// 各ワープは自分の分担を PD 段先まで読み込み、段 (RG ラウンド) ごとの full / empty で待ち合わせる (全体のバリアは無い)。
// 半ラウンド (K 32 個) の行列演算の合間に、次の半ラウンドの重みを展開する。par: 段の使用回数の偶奇
template <int P, int B, int MT, class Epi>
__device__ void gemm(const Prm& a, Sm& S, const Side& w, const uint8_t* xsrc, int xstride, uint32_t par, Epi&& epi) {
#ifdef SOLO      // 計測用: 演算器 1 つにつき 1 ワープだけ動かす
  if ((threadIdx.x >> 5) >= PAIR) return;
#endif
  MB_STATE;
  constexpr int NC = P ? 2 : 4, NRD = 9 * NC, U = 9 * NRD, US = U / RG, RB = 64 * B;   // RB: 行グループ 1 つ 1 ラウンドのバイト数
  static_assert(NRD % RG == 0, "");
  const int tid = threadIdx.x, wid = tid >> 5, l = tid & 31, q = l & 3, r4 = l >> 2;
  const uint64_t pol = evict_first();
  const uint8_t* pay = w.pay + w.off[S.b.e];
  // 読み込みの分担: x は 1 スレッド 32 RG バイト、重みは 1 ラウンドにつき 16 B
  const int xs_ = tid >> 1, xo = (tid & 1) * 32 * RG, prg = tid / (RB / 16), po = (tid % (RB / 16)) * 16;
  // タイル末尾 (円環になっている符号の初期値)。TS: 1 行分のバイト数
  constexpr int TS = B == 4 ? 8 : B == 8 ? 16 : B == 6 ? 4 : 2, TL = 32 * TS, TO = 8 * RB + (B == 5 || B == 6 ? 256 : B == 7 ? 384 : 0);
  const int trg = tid / (TL / 16), to = (tid % (TL / 16)) * 16;
  auto rgo = [&](int rg) { return (P ? rg : (rg & 3) + (rg >> 2) * 36) * NC * B * 576; };     // 行グループの先頭 (重みの中の位置)
  if (tid == 0) { for (int i = 0; i < RS; ++i) { mb_init(&S.full[i], NT); mb_init(&S.empty[i], NW); } if (SG >= 0) for (int i = 0; i < PAIR; ++i) mb_init(&S.turn[i], 1); }
  // 共有メモリーの番地は、土台 1 本 + 定数で表す (レジスターが足りないので、配列ごとの番地を持たない)
  const uint32_t lut = sa(&S); constexpr uint32_t OX = offsetof(Sm, x), OP = offsetof(Sm, p), OT = offsetof(Sm, t), OF = offsetof(Sm, full), OE = offsetof(Sm, empty), OS = offsetof(Sm, st) + P * 162 * 16, OH = offsetof(Sm, th);
  static_assert(offsetof(Sm, lut) == 0, "");
  S.th[tid] = make_uint4((P ? xs_ * xstride : S.tok[xs_] * xstride) + xo, rgo(prg) + po, (xs_ * LDX + xo) | (prg * 512 + po) << 16, (rgo(trg) + TO + to) | (trg * 512 + to) >> 4 << 22);     // 重み 1 個は 1.33 MB 以下なので 22 ビットに入る
  __syncthreads();
  // 読み込み。x は先頭 MT 本、重みは先頭 B 本、タイル末尾は先頭 TS / 2 本のワープが受け持つ (どれもワープ単位でそろう)
  auto load = [&](int us, bool ring) {
    uint4 e, h;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "r"(lut + us * 16 + OS));
    if (ring) mb_waita(lut + e.z * 8 + OE, ~e.y & 1);
#ifndef NOLOAD
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(h.x), "=r"(h.y), "=r"(h.z), "=r"(h.w) : "r"(lut + tid * 16 + OH));
    if (wid < MT) {
      const uint8_t* s = xsrc + (h.x + (e.y & ~63u)); const uint32_t d = lut + (h.z & 0xffff) + e.z * XB + OX;
#pragma unroll
      for (int i = 0; i < 2 * RG; ++i) cp16(d + i * 16, s + i * 16);
    }
    if (wid < B) {
      const uint8_t* s = pay + (h.y + e.x * RB); const uint32_t d = lut + (h.z >> 16) + e.z * (RG * PB) + OP;
#pragma unroll
      for (int g = 0; g < RG; ++g) cp16p(d + g * PB, s + g * RB, pol);
      if (wid < TS / 2 && (int)e.w >= 0) cp16p((lut + (h.w >> 22) * 16 + OT) ^ (e.z >> 8), pay + ((h.w & 0x3fffff) + e.w * RB), pol);      // e.z >> 8 は 0。ptxas が [R + UR + 即値] に畳んで不正命令にするのを止める
    }
#endif
    mb_cpa(lut + e.z * 8 + OF);
  };
  // 自分の 4 行 (n8 の組 b ごとに 1 行) の SMEM 上の位置
  uint32_t rg_[4], row_[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) { rg_[b] = (P ? wid : (wid >> 1) + (b >> 1) * 4) * 512; row_[b] = P ? b * 8 + r4 : (wid & 1) * 16 + (b & 1) * 8 + r4; }
  const uint32_t ax = lut + OX + ((l & 7) + ((l >> 3) & 1) * 8) * LDX + (l >> 4) * 16;
  int acc[MT][4][4]; uint32_t pv[4], bw[2][4][2];      // bw[h]: 半ラウンド h の重み。片方を掛けている間に、もう片方を展開する
  auto clr = [&]() {
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int c = S.c[m * 16 + k * 8 + r4];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[m][j][2 * k] = acc[m][j][2 * k + 1] = c;
      }
  };
  clr();
  auto tail = [&]() {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t p = lut + OT + rg_[b] + row_[b] * TS + (B == 4 ? 4 : B == 8 ? 12 : 0);
      if (TS == 2) { uint16_t v; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(p)); pv[b] = v; }
      else asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pv[b]) : "r"(p));
    }
  };
  // 半ラウンド HK の展開を 8 段 (k) x 行 4 本 (b) の小片に分け、行列演算 1 回ごとに 1 片を挟む。
  // どの小片も asm volatile なので、コンパイラーは行列演算との順番を入れ替えられない。状態は上位 16 ビットに置く
  uint32_t W[4][4], st_[8], mk[8], v_[8];
  auto piece = [&](auto HK_, auto P_, uint32_t pb) {
    constexpr int HK = decltype(HK_)::v, k = decltype(P_)::v >> 2, b = decltype(P_)::v & 3;
#ifdef NODEC
    if (k == 7) { bw[HK][b][0] = 0; bw[HK][b][1] = 0; } return;
#endif
    if constexpr (k == 0) {
      const uint32_t g = pb + rg_[b], row = row_[b];
      if (B == 8) asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(W[b][0]), "=r"(W[b][1]), "=r"(W[b][2]), "=r"(W[b][3]) : "r"(g + row * 16));
      else asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];\n" : "=r"(W[b][0]), "=r"(W[b][1]) : "r"(g + row * 8));
      if (HK) {
        if (B == 5) { uint16_t t; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(t) : "r"(g + 256 + row * 2)); W[b][2] = t; }
        if (B == 6 || B == 7) asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(W[b][2]) : "r"(g + 256 + row * 4));
        if (B == 7) { uint16_t t; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(t) : "r"(g + 384 + row * 2)); W[b][3] = t; }
      }
      return;
    }
    if constexpr (k == 1) {
      uint32_t s[4]; win<B>(s, pv[b], W[b][0], W[b][1], B > 4 && (HK || B == 8) ? W[b][2] : 0, B > 6 && (HK || B == 8) ? W[b][3] : 0, q);
      st_[2 * b] = s[2 * HK]; st_[2 * b + 1] = s[2 * HK + 1];
      if (HK) pv[b] = B == 4 ? W[b][1] : B < 7 ? W[b][2] : W[b][3];
    }
    // 展開の式は fastdec/trellis.cuh と同じ。論理演算とシフトが行列演算の裏の枠を食うので、右シフトは掛け算 (別の演算器) の定数へ移し、
    // 回転と符号は 64 項目の表と PRMT 1 回にまとめる。表は値 + 128 (バイトの符号反転 256 - u に桁の干渉が無い)、最後に符号つきへ戻す
#pragma unroll
    for (int i = 2 * b; i < 2 * b + 2; ++i) {
      uint32_t &t = st_[i], &v = v_[i], &z = mk[i]; uint32_t x, y;
      if constexpr (k == 1) asm volatile("shr.u32 %1, %0, 8;\nlop3.b32 %0, %0, %1, 0xff, 0x78;\n" : "+r"(t), "=&r"(x));
      if constexpr (k == 2) asm volatile("mul.lo.u32 %1, %0, 0x88b5;\nmul.lo.u32 %0, %0, 0x445a80;\nlop3.b32 %0, %0, %1, 0xff80, 0x78;\n" : "+r"(t), "=&r"(x));
      if constexpr (k == 3) asm volatile("mul.lo.u32 %1, %0, 0x6d968000;\nmul.lo.u32 %2, %0, 0x36cb40;\nlop3.b32 %1, %1, %2, 0x1fc00000, 0x78;\n" : "+r"(t), "=&r"(v), "=&r"(x));
      if constexpr (k == 4) asm volatile("mul.lo.u32 %1, %1, 0x1b65a00;\nshr.u32 %0, %0, 20;\nadd.u32 %0, %0, %2;\nld.shared.b32 %0, [%0];\n" : "+r"(v), "+r"(t) : "r"(lut));
      if constexpr (k == 5) asm volatile("sub.u32 %1, 0x01010100, %2;\nshr.u32 %0, %0, 26;\nmad.lo.u32 %0, %0, 4, %3;\nld.shared.b32 %0, [%0+4096];\n" : "+r"(t), "=&r"(z) : "r"(v), "r"(lut));
      if constexpr (k == 6) asm volatile("prmt.b32 %0, %0, %1, %2;\n" : "+r"(v) : "r"(z), "r"(t));
      if constexpr (k == 7) bw[HK][b][i & 1] = v;
    }
  };
#pragma unroll 1
  for (int us = 0; us < PD; ++us) load(us, false);
  // x のタイル t (段の中の通し番号) を A[t % AB] へ。段の終わりでは次の段の先頭を読む (次の段の full は最後の半ラウンドの前に待ってある)
  uint32_t A[AB][4]; constexpr int TS_ = 2 * RG * MT;
  auto pre = [&](auto t_, int st) {
    constexpr int t = decltype(t_)::v, t1 = t % TS_;
    const int s1 = t >= TS_ ? (st + 1 == RS ? 0 : st + 1) : st;
    ldm(A[t % AB], ax + s1 * XB + t1 / MT * 32 + t1 % MT * 16 * LDX);
  };
  mb_waita(lut + OF, 0); tail();
  sfor<0, AB - 1>([&](auto t) { pre(t, 0); });
  static_assert(SG < LP || SG < 0, "");
  if (SG >= 0 && wid >= PAIR) mb_waita(lut + (wid - PAIR) * 8 + (uint32_t)offsetof(Sm, turn), 0);
  sfor<0, 32>([&](auto p) { piece(ic<0>{}, p, lut + OP); });
  int st = 0;
#pragma unroll 1
  for (int us = 0; us < US; ++us) {
    const int sn = st + 1 == RS ? 0 : st + 1;
    TICK(0);
    sfor<0, 2 * RG>([&](auto gh_) {              // 半ラウンド
      constexpr int gh = decltype(gh_)::v, g = gh >> 1, hk = gh & 1; constexpr bool last = gh == 2 * RG - 1;
      if constexpr (gh == LP) if (us + PD < US) load(us + PD, us + PD >= RS);
      // 次の段の表: y の最下位 = full の偶奇、w = この段の次 (u + 1) が新しいタイルの先頭か
      if (last && us + 1 < US) { uint32_t y; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(y) : "r"(lut + us * 16 + OS + 20)); mb_waita(lut + sn * 8 + OF, y & 1); TICK(1); if (y & 2) tail(); }
      if (gh == 1) { uint32_t y; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(y) : "r"(lut + us * 16 + OS + 4)); if (y & 4) tail(); }
      const uint32_t pb = lut + OP + (last ? sn * RG : st * RG + g + hk) * PB;   // 次の半ラウンドの重み
      TICK(2);
      sfor<0, 4 * MT>([&](auto j_) {
        constexpr int j = decltype(j_)::v, m = j >> 2, b = j & 3;
        constexpr int t = gh * MT + m;
        if constexpr (b == 0) pre(ic<t + AB - 1>{}, st);     // この面は 1 枚前の行列演算が使い終えている
        mma(acc[m][b], A[t % AB], bw[hk][b]);
        sfor<(j * 8 + MT - 1) / MT, ((j + 1) * 8 + MT - 1) / MT>([&](auto p) { piece(ic<1 - hk>{}, p, pb); });   // 展開の小片 32 個を、行列演算 4 MT 回の後ろへ均等に配る
      });
      if constexpr (gh == SG) if (us == 0 && wid < PAIR && l == 0) mb_arrive(&S.turn[wid]);
      TICK(3);
    });
    if (l == 0) mb_arrive(&S.empty[st]);       // 行列演算は同期命令なので、全レーンが読み終えている
    TICK(3);
    if ((us + 1) % (NRD / RG) == 0) { if (EPI & (1 << P)) epi(us / (NRD / RG), acc); clr(); }
    st = sn;
  }
}
// h = 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)。指数 2 回と逆数 1 回にまとめた形
// ge = -g / 2 x log2(e)、uf = -2u / 25 x log2(e)。定数倍は呼ぶ側の倍率にまとめてある。上限は指数の桁あふれ止め
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float act(float ge, float uf) {
  const float E = ex2(fminf(ge, 28.8f)), F = ex2(fminf(uf, 34.6f));
  return (1.f - E) * (1.f - F) * rcp((1.f + E) * __fmaf_rn(E, E, 1.f) * (1.f + F));
}
// ビット数と枚数ごとの専用ループへ
template <int P, int B, int MT, class Epi> __device__ __forceinline__ void pick_mt(int mt, const Prm& a, Sm& S, const Side& w, const uint8_t* x, int xs, uint32_t par, Epi&& epi) {
  if constexpr (MT > MTSTEP) if (mt <= MT - MTSTEP) { pick_mt<P, B, MT - MTSTEP>(mt, a, S, w, x, xs, par, epi); return; }
  gemm<P, B, MT>(a, S, w, x, xs, par, epi);
}
template <int P, class Epi> __device__ __forceinline__ void pick(const Prm& a, Sm& S, const Side& w, const uint8_t* x, int xs, uint32_t par, Epi&& epi) {
  const int mt = (S.b.n + 15) >> 4;
  switch (w.bits[S.b.e]) {
    case 4: pick_mt<P, 4, 8>(mt, a, S, w, x, xs, par, epi); break;
    case 5: pick_mt<P, 5, 8>(mt, a, S, w, x, xs, par, epi); break;
    case 6: pick_mt<P, 6, 8>(mt, a, S, w, x, xs, par, epi); break;
    case 7: pick_mt<P, 7, 8>(mt, a, S, w, x, xs, par, epi); break;
    default: pick_mt<P, 8, 8>(mt, a, S, w, x, xs, par, epi);
  }
}
__device__ __forceinline__ void block(const Prm& a, Sm& S, uint8_t* scr, uint32_t par) {
  const int tid = threadIdx.x, wid = tid >> 5, l = tid & 31, q = l & 3, r4 = l >> 2;
  const int e = S.b.e, n = S.b.n;
  uint16_t* hf = (uint16_t*)scr; int8_t* hq = (int8_t*)(scr + BM * HD * 2);
  if (tid < n) { S.tok[tid] = a.tok[S.b.s + tid]; S.w[tid] = a.w[S.b.s + tid]; S.s[tid] = a.sx[S.tok[tid]] * (1.f / 36.f); S.c[tid] = -128 * ((const int*)a.sx)[XC + S.tok[tid]]; }
  else if (tid < BM) { S.tok[tid] = 0; S.w[tid] = 0; S.s[tid] = 0; S.c[tid] = 0; }
  __syncthreads();
  auto e1 = [&](int c, auto& acc) {
    constexpr int MT = sizeof(acc) / 64;
    const int r16 = c * 8 + wid;                  // 16 行の組の番号 (0-71)
    const uint16_t* rs = a.g.rs + (int64_t)e * D + r16 * 16 + 2 * q; const float* sp = a.d.sg + r16 * 16 + 2 * q; float sg[4], su[4], sn[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { int o = (i >> 1) * 8 + (i & 1); sg[i] = rs2(rs[o]) * -0.72134752f; su[i] = rs2(rs[HD + o]) * -0.11541560f; sn[i] = sp[o] * 8.838834613561630f; }
    const float f1 = (l & 1) ? -1.f : 1.f, f2 = (l & 2) ? -1.f : 1.f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int row = m * 16 + k * 8 + r4; const float s = S.s[row]; float x[4], y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = act(s * sg[i] * (float)acc[m][i >> 1][2 * k + (i & 1)], s * su[i] * (float)acc[m][2 + (i >> 1)][2 * k + (i & 1)]) * sn[i];
        y[0] = x[0] + x[1]; y[1] = x[0] - x[1]; y[2] = x[2] + x[3]; y[3] = x[2] - x[3];
        x[0] = y[0] + y[2]; x[2] = y[0] - y[2]; x[1] = y[1] + y[3]; x[3] = y[1] - y[3];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = xs(x[i], 1) + f1 * x[i];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = xs(x[i], 2) + f2 * x[i];
        uint32_t* o = (uint32_t*)(hf + row * HD + r16 * 16 + 2 * q);
        o[0] = hpack(x[0], x[1]); o[4] = hpack(x[2], x[3]);
      }
    TICK(4);
  };
  pick<0>(a, S, a.g, (const uint8_t*)a.xq, D, par, e1);
  __syncthreads();
  // 残りの回転 (9x9 の直交行列 x 長さ 8 の Hadamard)、枠ごとの最大値、int8 化。1 ワープが 4 枠ずつ、レーンは隣り合う 2 列
  TICK(6);
  if (EPI & 4)
  {
    float Q[81];
    for (int i = 0; i < 81; ++i) Q[i] = a.d.q9[i];
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const int base = i * 32 + (wid & 7) * 4, row = base + (l >> 3), p = l & 7; if (base >= n) break;
      const uint32_t* src = (const uint32_t*)(hf + row * HD + 2 * p); float x[9][8][2], m = 1e-8f;
#pragma unroll
      for (int g = 0; g < 9; ++g) {
#pragma unroll
        for (int w = 0; w < 8; ++w) { uint32_t u = src[(g * 8 + w) * 8]; x[g][w][0] = hval(u); x[g][w][1] = hval(u >> 16); }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
          for (int w = 0; w < 8; ++w) if (!(w & h))
#pragma unroll
            for (int v = 0; v < 2; ++v) { float t = x[g][w][v], r = x[g][w | h][v]; x[g][w][v] = t + r; x[g][w | h][v] = t - r; }
      }
#pragma unroll
      for (int w = 0; w < 8; ++w)
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          float y[9];
#pragma unroll
          for (int g = 0; g < 9; ++g) {
            float t = 0;
#pragma unroll
            for (int k = 0; k < 9; ++k) t += Q[g * 9 + k] * x[k][w][v];
            y[g] = t;
          }
#pragma unroll
          for (int g = 0; g < 9; ++g) { x[g][w][v] = y[g]; m = fmaxf(m, fabsf(y[g])); }
        }
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) m = fmaxf(m, xs(m, d));
      const float inv = 127.f / m; uint16_t* o = (uint16_t*)(hq + row * HD + 2 * p); int sum = 0;
#pragma unroll
      for (int g = 0; g < 9; ++g)
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          int c0 = max(-127, min(127, __float2int_rn(x[g][w][0] * inv))), c1 = max(-127, min(127, __float2int_rn(x[g][w][1] * inv)));
          o[(g * 8 + w) * 8] = (uint16_t)((c0 & 0xff) | (c1 & 0xff) << 8); sum += c0 + c1;
        }
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      if (p == 0) { S.s[row] = m * (1.f / 127.f / 36.f) * S.w[row]; S.c[row] = -128 * sum; }
    }
  }
  TICK(7);
  __syncthreads();
  auto e2 = [&](int c, auto& acc) {
    constexpr int MT = sizeof(acc) / 64;
    const uint16_t* rs = a.d.rs + (int64_t)e * D + c * 256 + wid * 32 + 2 * q; float sc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) sc[i] = rs2(rs[(i >> 1) * 8 + (i & 1)]) * FX;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int row = m * 16 + k * 8 + r4;
        if (row < n) {
          const float s = S.s[row]; float* o = a.out + (int64_t)S.tok[row] * D + c * 256 + wid * 32 + 2 * q;
#pragma unroll
          for (int i = 0; i < 4; ++i) red2(o + i * 8, s * sc[2 * i] * (float)acc[m][i][2 * k], s * sc[2 * i + 1] * (float)acc[m][i][2 * k + 1]);
        }
      }
    TICK(8);
  };
  pick<1>(a, S, a.d, (const uint8_t*)hq, HD, par, e2);
  __syncthreads();
}
}  // namespace

extern "C" __global__ void mo_main(Prm a) {
  extern __shared__ uint8_t raw[]; Sm& S = *(Sm*)raw; const int tid = threadIdx.x;
  for (int i = tid; i < 1024; i += NT) S.lut[i] = a.lut[i] ^ 0x80808080u;
  if (tid < 64) {
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) v |= (uint32_t)(((k + (tid >> 4)) & 3) + 4 * ((tid >> k) & 1)) << (4 * k);
    S.sel[tid] = v;
  }
#ifdef PROF
  if ((tid & 31) == 0) { for (int i = 0; i < 12; ++i) S.pr[tid >> 5][i] = 0; S.t0[tid >> 5] = (unsigned)clock(); }
#endif
  // 段 us (ラウンド u = 2 us と u + 1) の表。x: 144 c + r (これに 64 B を掛けると重みの位置)、y: x の列の位置 (64 の倍数) + 偶奇 + 2 x (u が新しいタイルの先頭) + 4 x (u + 1 が先頭)、
  // z: リングの番号、w: タイル末尾を読むラウンドの 144 c + r (無ければ負)
  static_assert(RG == 2, "");
  for (int i = tid; i < 243; i += NT) {
    const int P = i >= 162, us = P ? i - 162 : i, R = P ? 18 : 36, c = 2 * us / R, r = 2 * us % R, W = 144 * c + r, t0 = r % 9 == 0, t1 = (r + 1) % 9 == 0;
    S.st[P][us] = make_uint4(W, r * 64 + (us / RS & 1) + 2 * t0 + 4 * t1, us % RS, t0 ? W : t1 ? W + 1 : -1);
  }
  __syncthreads();
  static_assert(AB == 2 || MTSTEP >= 4, "2 枚以上の先読みは、枚数の少ないループで次の段の full を待つ前に次の段へ届く");
  for (uint32_t par = 0;; par ^= (486 / RG / RS) & 1) {
    if (tid == 0) { int k = atomicAdd(a.ctl + 1, 1); if (k < a.ctl[0]) S.b = a.blk[k]; else S.b.e = -1; }
    __syncthreads();
#ifdef PROF
    TICK(9);
    if (S.b.e < 0) { if ((tid & 31) == 0) for (int i = 0; i < 12; ++i) atomicAdd((unsigned long long*)(a.ctl + 16) + i, S.pr[tid >> 5][i]); }
#endif
    if (S.b.e < 0) return;
    __syncthreads();
    block(a, S, a.scr + (int64_t)blockIdx.x * SCR, par);
  }
}
extern "C" __global__ void mo_smem(int* o) { o[0] = sizeof(Sm); o[1] = SCR; o[2] = sizeof(Prm); }

// x: BF16 [T, 2304] -> 回転済み int8 [T, 2304] と倍率。1 ワープが 1 トークン
extern "C" __global__ void mo_xprep(const uint16_t* x, const float* sg, const float* q9, int8_t* xq, float* sx, int T) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31; if (t >= T) return;
  float v[9][8], y[9][8], Q[81], m = 1e-8f;
  for (int i = 0; i < 81; ++i) Q[i] = q9[i];
#pragma unroll
  for (int g = 0; g < 9; ++g) {
    uint4 u = *(const uint4*)(x + (int64_t)t * D + g * 256 + 8 * l); const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float4 s0 = *(const float4*)(sg + g * 256 + 8 * l), s1 = *(const float4*)(sg + g * 256 + 8 * l + 4); const float s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) v[g][j] = bf(w[j >> 1] >> (16 * (j & 1))) * s[j];
  }
#pragma unroll
  for (int g = 0; g < 9; ++g) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float s = 0;
#pragma unroll
      for (int k = 0; k < 9; ++k) s += Q[g * 9 + k] * v[k][j];
      y[g][j] = s;
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) if (!(j & h)) { float a = y[g][j], b = y[g][j | h]; y[g][j] = a + b; y[g][j | h] = a - b; }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const float sgn = (l & d) ? -1.f : 1.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) y[g][j] = xs(y[g][j], d) + sgn * y[g][j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { y[g][j] *= 0.0625f; m = fmaxf(m, fabsf(y[g][j])); }
  }
  m = wmax(m); const float inv = 127.f / m; if (l == 0) sx[t] = m * (1.f / 127.f);
  int sum = 0;
#pragma unroll
  for (int g = 0; g < 9; ++g) {
    uint32_t o[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j) { const int v = max(-127, min(127, __float2int_rn(y[g][j] * inv))); sum += v; o[j >> 2] |= (uint32_t)(v & 0xff) << (8 * (j & 3)); }
    *(uint2*)(xq + (int64_t)t * D + g * 256 + 8 * l) = make_uint2(o[0], o[1]);
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
  if (l == 0) ((int*)sx)[XC + t] = sum;
}
// cnt[0..127] = 枠の数、cnt[128..255] = 書き込み位置
extern "C" __global__ void mo_count(const int64_t* idx, int* cnt, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) atomicAdd(cnt + (int)idx[i], 1);
}
// 128 スレッドの 1 CTA。スレッド e がエキスパート e のブロックを置く。128 枠ずつに切り、端数は最後の 1 個。番号順に並べ、
// 小さい端数 last 個 (= SM の数) だけ最後へ回す (大きい順)。最後に小さい仕事が残るので SM ごとの終わりがそろう。並べ方は速さだけに効き、結果は変わらない。
// 大きいブロックを先に固めるのは逆効果 (全 SM が同時に満杯のブロックを流してメモリーが詰まる。実測)
extern "C" __global__ void mo_plan(int* cnt, Blk* blk, int* ctl, int last_n) {
  __shared__ int c[128], k[128]; const int e = threadIdx.x; if (e >= 128) return;
  c[e] = cnt[e]; __syncthreads();
  const int n = c[e], r = n % BM; int s = 0, f = 0, F = 0, z = 0;
  for (int i = 0; i < 128; ++i) { const int q = c[i] % BM; if (i < e) s += c[i]; F += (c[i] + BM - 1) / BM; z += q && (q < r || (q == r && i < e)); }   // z: 小さいほうから何番目の端数か
  const bool last = r && z < last_n; k[e] = n / BM + (r && !last); __syncthreads();
  for (int i = 0; i < e; ++i) f += k[i];
  cnt[128 + e] = s;
  for (int p = 0; p < n; p += BM) { const int m = min(BM, n - p), a = m < BM && last ? F - 1 - z : f++; blk[a].e = e; blk[a].s = s + p; blk[a].n = m; }
  if (e == 0) { ctl[0] = F; ctl[1] = 0; }
}
extern "C" __global__ void mo_fill(const int64_t* idx, const float* w, int* cnt, int* tok, float* ws, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { int p = atomicAdd(cnt + 128 + (int)idx[i], 1); tok[p] = i >> 3; ws[p] = w[i]; }
}
extern "C" __global__ void mo_fin(const float* s, uint16_t* o, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i * 8 < n; i += gridDim.x * blockDim.x) {
#ifdef FSUM
    float4 a = ((const float4*)s)[2 * i], b = ((const float4*)s)[2 * i + 1]; float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#else
    int4 a = ((const int4*)s)[2 * i], b = ((const int4*)s)[2 * i + 1];     // 上の語は、下の語が負のとき 1 小さい
    float v[8] = {(float)a.x, (float)(a.y + (int)((uint32_t)a.x >> 31)), (float)a.z, (float)(a.w + (int)((uint32_t)a.z >> 31)),
                  (float)b.x, (float)(b.y + (int)((uint32_t)b.x >> 31)), (float)b.z, (float)(b.w + (int)((uint32_t)b.z >> 31))};
#endif
    uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = tobf(v[2 * j] * (1.f / FX)) | tobf(v[2 * j + 1] * (1.f / FX)) << 16;
    ((uint4*)o)[i] = make_uint4(r[0], r[1], r[2], r[3]);
  }
}
