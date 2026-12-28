// SPDX-License-Identifier: Apache-2.0
// 射影の行列積 INT8 x INT8 (rg.cu の速い版)。入出力は rg.cu と同じ。重みの並びだけが違う (exp6.cu が書く)。
//   * タイル = 128 トークン x 128 列 x 2 組。組 0 = ワープ 0-3、組 1 = ワープ 4-7。1 ワープ = 32 トークン x 128 列なので、
//     頭ごとの正規化がワープの中で済み、出力のときに CTA 全体で待ち合わせる必要がない。
//   * ワープ w と w + 4 は同じ演算器を使う。組 1 を少し遅らせ、片方が出力を書く間はもう片方が行列積を続ける。
//   * 列の並べ替え: 1 スレッドの結果が連続した 8 列 (16 バイト) x 4 になるように、重みの行を perm の順に置く。
//     出力は並べ替えなしで 16 バイトずつ書ける (rg.cu は 4 バイトずつ)。
//     出力に要る倍率 (列の sw、行の sx) は、重みの最後の段と一緒に cp.async で共有メモリーに入れる。
//     LDG で読むと、先に並んだ cp.async の後ろで 1 us 以上待つ (1 タイル 5,800 clk。行列積の終わる前に読んでも 4,000 clk)。
//   * 段 = k 64 列。x の輪は 6 段 (2 組で共有)、重みの輪は 3 段 (組ごと)。重みは 3 段先、x は組 1 が 5 段先を読む。
//     x を読むのを後ろの組にすると、仕事の少ない組 0 が自然に先へ進み、2 組の出力の時刻がずれる。組 0 が進みすぎると x の到着を待つ。
//   * 分岐と輪の位置の計算が重い (1 か所で 50-150 clk) ので、K (KK) を定数にし、6 段ずつ展開して、位置と偶奇も定数にする。KK / 64 は 6 の倍数。
//   * 段が届いたか、空いたかの確認は、行列積 16 回ぶん先に出しておき、結果はその後で見る。次の 16 回のオペランドも 1 つ先に受ける。
//   * x は 128 行の単位で読む。S より後ろの行も読むが (同じ作業領域の中)、結果は書かない。
//   * |和| <= 3072 * 127 * 127 = 5.0e7 なので I32 はあふれない。
// 環状の段と mbarrier の受け渡しは NemoChonk GB10 の tpf_gemm.cuh (Apache-2.0) から。
#include "common.cuh"
#ifndef KK
#define KK 2304            // 2304 (入力側) か 3072 (o_proj)
#endif
constexpr int TM = 128, NA = 6, NB = 3, PB = 3, PA = 5, NK = KK / 64;
static_assert(KK % 384 == 0, "段の数");
// CLIP: 128 列ごとの正規化 (BF16)、REL: 16 列ごと (FP32)、SMALL: 列 0-23 / 32-63 / 64-95 を out / out2 / out3 へ (行の長さ 24 / 32 / 32)、OFF: 書かない
enum Op { PLAIN = 0, CLIP = 1, REL = 2, SMALL = 3, OFF = 4 };
struct Unit { void *out, *out2, *out3; const float *sc, *ls; float clip; int ldo, op, pad; };  // 128 列ぶん。重みはどの組も [k 64 列ごとの段][128 行、perm の順][64] の並び
struct Tile { const s8* x; const float* sx; const s8* w[2]; const float* sw[2]; Unit u[2]; };      // sw は sc を掛けた後の値 (u.sc は使わない)
struct Args { int nt, S, K, MC; Tile t[44]; };
struct Sm { uint4 a[NA][TM][4], b[2][NB][TM][4]; float cf[2][TM], sx[2][TM]; u64 fa[NA], ea[NA], fb[2][NB], eb[2][NB], go; };

DI int swz(int r, int c) { return c ^ ((r >> 1) & 3); }
DI void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(d)), "l"(s) : "memory"); }
#if __CUDA_ARCH__ >= 900 && !defined(MB_SOFT)
DI void mb_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DI void mb_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
DI void mb_cp(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory"); }
DI bool mb_try(u64* b, u32 par) {
  u32 r; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(su(b)), "r"(par) : "memory"); return r;
}
DI void mb_wait(u64* b, u32 par) {
  if (mb_try(b, par)) return;
  for (int n = 0; !mb_try(b, par); ++n) if (n > (1 << 20)) asm volatile("trap;");      // 止まったままにしない
}
#define MB_STATE
#define MB_READY asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#else
#define MB_LAG 1
#include "mbar.cuh"
#define MB_STATE Mb mbq
#define MB_READY
#define mb_init(b, n) mbq.init(su(b), n)
#define mb_arrive(b) mbq.arrive(su(b))
#define mb_cp(b) mbq.cp(su(b))
#define mb_try(b, p) mbq.test(su(b), p)
#define mb_wait(b, p) mbq.wait(su(b), p)
#endif
DI void mma8(int (&d)[4], const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// 置く場所 i (= 8 j + n) に入る重みの行: 32 b + 8 fq + 2 z + e (i = 32 b + 8 z + 2 fq + e)。2 回かけると元に戻る
DI int perm(int i) { return (i & 0x61) | ((i >> 2) & 6) | ((i & 6) << 2); }
struct Where { const Tile* t; int row0; };
DI Where where(const Args& a, int i, int NM) {
  const int c = i / (a.MC * a.nt), mc = min(a.MC, NM - c * a.MC); i -= c * a.MC * a.nt;
  return {&a.t[i / mc], (c * a.MC + i % mc) * TM};
}
extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void pj(const Args a) {
  extern __shared__ __align__(128) char smem[];
  Sm& sm = *(Sm*)smem;
  MB_STATE;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = warp >> 2, wr = warp & 3, fr = lane >> 2, fq = lane & 3;
  const int NM = (a.S + TM - 1) / TM, tiles = NM * a.nt;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NA; ++i) { mb_init(&sm.fa[i], 64); mb_init(&sm.ea[i], 8); }
#pragma unroll
    for (int i = 0; i < NB; ++i) { mb_init(&sm.fb[0][i], 64); mb_init(&sm.fb[1][i], 64); mb_init(&sm.eb[0][i], 4); mb_init(&sm.eb[1][i], 4); }
    mb_init(&sm.go, 4);
    MB_READY;
  }
  __syncthreads();
  int tl = blockIdx.x;                      // 読み込み側のタイル
  if (tl >= tiles) return;
  Where w = where(a, tl, NM);
  // 読み込み: 1 段を 2 ワープ (64 行ずつ) で読む。段の偶奇と wr >> 1 が同じワープが重み、違うワープが x (組 1 だけ)
  const s8 *pa = w.t->x + (long long)(w.row0 + 64 * (wr & 1) + fr) * KK + fq * 16, *pb = w.t->w[g] + (wr & 1) * 4096 + lane * 16;
  const u32 dst = su(smem) + (64 * (wr & 1) + fr) * 64 + swz(fr, fq) * 16;
  auto cps = [&](u32 off, const s8* p) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + off), "l"(p) : "memory"); };
  auto loada = [&](int t) {                 // t: 輪の中の位置 (定数)
#pragma unroll
    for (int e = 0; e < 8; ++e) cps(t * 8192 + 512 * e, pa + t * 64 + 8 * e * KK);
    mb_cp(&sm.fa[t]);
  };
  auto metas = [&](const Where& z) {        // 最後の段と一緒に読む倍率: 組ごとに列 128 個と行 128 個
    if (!(wr & 1)) cp16(&sm.cf[g][4 * lane], z.t->sw[g] + 4 * lane);
    else
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(&sm.sx[g][32 * e + lane])), "l"(z.t->sx + z.row0 + 32 * e + lane) : "memory");
  };
  auto loadb = [&](int t) {                 // t: 6 段の中の位置 (定数)
#pragma unroll
    for (int e = 0; e < 8; ++e) cps((NA + g * NB + t % NB) * 8192 + 512 * e, pb + t * 8192 + 512 * e);
    mb_cp(&sm.fb[g][t % NB]);
  };
#pragma unroll
  for (int t = 0; t < PA; ++t) if ((wr >> 1) == (t & 1) && t < PB) loadb(t);
#pragma unroll
  for (int t = 0; t < PA; ++t) if ((wr >> 1) == ((t + PA) & 1) && g) loada(t);
  int v[2][16][4];
  u32 fa[2][2][4], fb[2][4][4];
  auto lda = [&](int i, int ks) {
#pragma unroll
    for (int e = 0; e < 2; ++e) { const int r = 32 * wr + 16 * e + (lane & 15); ldsm4(fa[ks][e], &sm.a[i][r][swz(r, 2 * ks + (lane >> 4))]); }
  };
  auto ldb = [&](int i, int ks, int h) {
#pragma unroll
    for (int e = 0; e < 4; ++e) { const int r = 64 * h + 16 * e + 8 * (lane >> 4) + (lane & 7); ldsm4(fb[h][e], &sm.b[g][i][r][swz(r, 2 * ks + ((lane >> 3) & 1))]); }
  };
  auto mul = [&](int ks, int h) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) mma8(v[i][8 * h + j], fa[ks][i], &fb[h][j >> 1][2 * (j & 1)]);
  };
  if (g) mb_wait(&sm.go, 0);                // 組 1 は 1 段遅れて始める
  mb_wait(&sm.fa[0], 0); mb_wait(&sm.fb[g][0], 0); lda(0, 0); ldb(0, 0, 0);
  int it = 0; bool va = true, vb = true;    // it: 6 段の通し番号、va / vb: まだ読むタイルがある
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    if (it) w = where(a, tile, NM);
    const Unit& u = w.t->u[g]; const bool next = tile + (int)gridDim.x < tiles;
#pragma unroll
    for (int i = 0; i < 128; ++i) v[i >> 6][(i >> 2) & 15][i & 3] = 0;
#pragma unroll 1
    for (int k = 0; k < NK; k += 6, ++it) {
      const bool last = k + 6 == NK;
#pragma unroll
      for (int s = 0; s < 6; ++s) {         // s の段: x は輪の s 番 (it 回目)、重みは s % 3 番 (2 it + s / 3 回目)
        const int n = (s + 1) % 6;
        ldb(s % NB, 0, 1);
        mul(0, 0);
        lda(s, 1); ldb(s % NB, 1, 0);
        mul(0, 1);
        ldb(s % NB, 1, 1);
        if (lane == 0) { mb_arrive(&sm.eb[g][s % NB]); mb_arrive(&sm.ea[s]); }
        if (s == 0 && !it && !g && lane == 0) mb_arrive(&sm.go);
        const bool more = s < 5 || !last || next;
        const u32 pan = s < 5 ? it & 1 : (it + 1) & 1, pbn = (n / NB) & 1;
        const u32 r = mb_try(&sm.fb[g][n % NB], pbn) & mb_try(&sm.fa[n], pan);
        mul(1, 0);
        if (more) {
          if (!r) { mb_wait(&sm.fb[g][n % NB], pbn); mb_wait(&sm.fa[n], pan); }
          lda(n, 0); ldb(n % NB, 0, 0);
        }
        // 先の段を読む: 重みは s + 3、x は s + 5。次の 6 段に入るところで番地を進める (タイルの終わりなら次のタイルの先頭)
        const bool isb = (wr >> 1) != (s & 1); const int tb = (s + PB) % 6, ta = (s + PA) % 6;
        if (s == 6 - PA && g) { if (!last) pa += 384; else if (next) { const Where z = where(a, tile + gridDim.x, NM); pa = z.t->x + (long long)(z.row0 + 64 * (wr & 1) + fr) * KK + fq * 16; } else va = false; }
        if (s == 3) { if (!last) pb += 6 * 8192; else if (next) pb = where(a, tile + gridDim.x, NM).t->w[g] + (wr & 1) * 4096 + lane * 16; else vb = false; }
        const u32 q = mb_try(isb ? &sm.eb[g][s % NB] : &sm.ea[ta], isb ? s / NB : s + PA >= 6 ? it & 1 : (it - 1) & 1);
        mul(1, 1);
        if (isb) { if (vb) { if (!q) mb_wait(&sm.eb[g][s % NB], s / NB); if (s == 2 && last) metas(w); loadb(tb); } }
        else if (g && va) { if (!q && (s + PA >= 6 || it)) mb_wait(&sm.ea[ta], s + PA >= 6 ? it & 1 : (it - 1) & 1); loada(ta); }
      }
    }
    if (u.op == OFF) continue;
    // ---- 出力。このスレッドの列 = 32 b + 8 fq + e (行列積の番号 j = 4 b + e / 2)
    const int op = u.op, R0 = w.row0 + 32 * wr + fr; const float clip = u.clip; const float* ls = op == CLIP || op == REL ? u.ls : 0; char* out = (char*)u.out;
    const long long ldo = (long long)u.ldo * (op == REL ? 4 : 2);
    float cf[32];
#pragma unroll
    for (int b = 0; b < 8; ++b) *(float4*)(cf + 4 * b) = *(const float4*)&sm.cf[g][32 * (b >> 1) + 8 * fq + 4 * (b & 1)];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int R = R0 + 8 * h; const bool ok = R < a.S; const float rf = sm.sx[g][32 * wr + 8 * h + fr]; float f = rf, y[4][8];
#pragma unroll
      for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int e = 0; e < 8; ++e) { const int q = v[h >> 1][4 * b + (e >> 1)][2 * (h & 1) + (e & 1)]; y[b][e] = (float)q * cf[8 * b + e]; }
      if (ls && ok) f *= ls[R];
      auto lim = [&](float n) { n = fmaxf(n, 1e-30f); return fminf(1.f, clip * rcpa(n * rsqa(n) * rf + 1e-6f)); };      // min(1, clip / (|y| rf + 1e-6))
      if (op == REL) {                      // 16 列ごと、FP32
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          float m = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) m += y[b][e] * y[b][e];
          m += __shfl_xor_sync(~0u, m, 1); const float q = f * lim(m);
          float4* o = (float4*)(out + R * ldo + (32 * b + 8 * fq) * 4);
          if (ok) { o[0] = make_float4(y[b][0] * q, y[b][1] * q, y[b][2] * q, y[b][3] * q); o[1] = make_float4(y[b][4] * q, y[b][5] * q, y[b][6] * q, y[b][7] * q); }
        }
        continue;
      }
      if (op == CLIP) {
        float n = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
          for (int e = 0; e < 8; ++e) n += y[b][e] * y[b][e];
        n += __shfl_xor_sync(~0u, n, 1); n += __shfl_xor_sync(~0u, n, 2); f *= lim(n);
      }
      uint4 z[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) z[b] = make_uint4(pack2(y[b][0] * f, y[b][1] * f), pack2(y[b][2] * f, y[b][3] * f), pack2(y[b][4] * f, y[b][5] * f), pack2(y[b][6] * f, y[b][7] * f));
      if (op != SMALL) {
        uint4* o = (uint4*)(out + R * ldo) + fq;
        if (ok) { o[0] = z[0]; o[4] = z[1]; o[8] = z[2]; o[12] = z[3]; }
      } else if (ok) {
        if (u.out && fq < 3) ((uint4*)((u16*)u.out + (long long)R * 24))[fq] = z[0];
        if (u.out2) ((uint4*)((u16*)u.out2 + (long long)R * 32))[fq] = z[1];
        if (u.out3) ((uint4*)((u16*)u.out3 + (long long)R * 32))[fq] = z[2];
      }
    }
  }
}
