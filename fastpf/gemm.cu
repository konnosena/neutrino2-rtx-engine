// SPDX-License-Identifier: Apache-2.0
// INT8 x INT8 (どちらも 128 列ごとの倍率) の射影。環状の段と mbarrier の受け渡しは NemoChonk GB10 の
// csrc_gb10/tpf/tpf_gemm.cuh (Apache-2.0, Copyright 2026 NemoChonk GB10 contributors) を元に作り直した。
//   * 重みは VRAM の INT8 [N][K] をそのまま読む。DRAM への展開はしない。
//   * タイル = 128 トークン x 128 列。8 ワープが 64 x 32 ずつ受け持ち、cp.async も同じワープが出す
//     (レジスターを 1 スレッド 255 個まで使うため、専用の読み込みワープは置けない)。
//   * 段 = k 64 列。m16n8k32 の I32 で正確に足し、2 段 (128 列 = 倍率の 1 単位) ごとに sx * sw を掛けて FP32 へ足す。
//   * 共有メモリーは sm_120 の 1 ブロックの上限 99 KB に収める: 段 4 本 64 KB + 出力タイル 32 KB + 倍率 2 組。
//   * 1 回の起動で複数の射影 (Seg) をまとめて計算する。1 SM に 1 CTA が居続け、タイルを順に取る。
#include "common.cuh"
constexpr int TB = 128, NST = 4;
// CLIP: q の頭ごとの正規化 (BF16)、REL: 16 列ごと (FP32)、ROUTER: p = sigmoid(y)、p + 偏り (sc) の上位 8 個。
// ROUTER の out = 番号 int64 [S][8]、ls = 重み 8 p / Σp f32 [S][8] の書き先
enum Op { PLAIN = 0, CLIP = 1, REL = 2, ROUTER = 3 };

struct Seg {
  const s8* x; const float* xs;   // [S][K], [S][K / 128]
  const s8* w; const u16* ws;     // [N][K], [N][K / 128] (binary16)
  void* out;                      // [S][ldo]
  const float* sc;                // CLIP / REL: 列ごとの倍率 [N]
  float* ls;                      // トークンごとの倍率 [S] (0 = 1)
  float clip;
  int K, N, ldo, op;
};
constexpr int MAXSEG = 8;
struct Args { Seg s[MAXSEG]; int nseg, S, MC; };   // MC: 1 まとまりの行タイル数

struct Sm {
  uint4 a[NST][TB][4], b[NST][TB][4];
  float sx[2][TB]; u32 sw[2][TB];
  uint4 e[TB][16];
  u64 full[NST], empty[NST];
};
struct Where { const Seg* s; int row0, n0; };
DI int swz(int r, int c) { return c ^ ((r >> 1) & 3); }  // 64 バイト間隔の行で ldmatrix のバンクを散らす
DI Where where(const Args& a, int tile, int NM, int NN) {
  const int c = tile / (a.MC * NN), mc = min(a.MC, NM - c * a.MC), i = tile - c * a.MC * NN;
  int n = i / mc, s = 0;
  while (n >= (a.s[s].N + TB - 1) / TB) { n -= (a.s[s].N + TB - 1) / TB; ++s; }
  return {&a.s[s], (c * a.MC + i % mc) * TB, n * TB};
}
DI void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(d)), "l"(s) : "memory"); }
DI void cp4(void* d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(d)), "l"(s) : "memory"); }
#if __CUDA_ARCH__ >= 900 && !defined(MB_SOFT)
DI void mb_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DI void mb_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
DI void mb_cp(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory"); }
DI void mb_wait(u64* b, u32 par) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(su(b)), "r"(par) : "memory");
}
#define MB_STATE
#define MB_READY asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#else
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
DI void mma8z(int (&d)[4], const u32* a, const u32* b) {  // 0 から始める版
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
DI float half2f(u32 h) { float f; asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.f32.f16 %0, t;\n}" : "=f"(f) : "r"(h)); return f; }

// 段 h (k = 64 h ..) の自分の分を読み始める。倍率は 128 列の後半の段と一緒に読む (2 組で足りる)
#ifdef mb_init
#define MB_ARG , Mb& mbq
#define MB_PASS , mbq
#else
#define MB_ARG
#define MB_PASS
#endif
DI void load(Sm& sm, int st, const Where& w, int h, int S MB_ARG) {
  const int tid = threadIdx.x, ch = tid & 3;
  const Seg& s = *w.s;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = (tid >> 2) + 64 * i, R = w.row0 + r, q = swz(r, ch);
    if (R < S) cp16(&sm.a[st][r][q], s.x + (long long)R * s.K + h * 64 + ch * 16);
    if (w.n0 + r < s.N) cp16(&sm.b[st][r][q], s.w + (long long)(w.n0 + r) * s.K + h * 64 + ch * 16);
  }
  if (h & 1) {
    const int r = tid & 127, G = s.K >> 7, g = h >> 1;
    if (tid < 128) { if (w.row0 + r < S) cp4(&sm.sx[(st >> 1) & 1][r], s.xs + (long long)(w.row0 + r) * G + g); }
    else if (w.n0 + r < s.N) cp4(&sm.sw[(st >> 1) & 1][r], s.ws + (w.n0 + r) * G + (g & ~1));
  }
  mb_cp(&sm.full[st]);
}
struct Frag { u32 a[4][4], b[2][4]; };
DI void frag(Frag& f, const Sm& sm, int st, int ks, int mw, int nw, int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = 64 * mw + 16 * i + (lane & 15); ldsm4(f.a[i], &sm.a[st][r][swz(r, 2 * ks + (lane >> 4))]);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = 32 * nw + 16 * i + (lane & 7) + 8 * (lane >> 4); ldsm4(f.b[i], &sm.b[st][r][swz(r, 2 * ks + ((lane >> 3) & 1))]);
  }
}

DI void epilogue(Sm& sm, const Where& w, int S) {
  const int tid = threadIdx.x, c = (tid & 15) * 8;
  const Seg& s = *w.s;
  float sc[8];
  if (s.op != PLAIN) {
    const float4 p = *(const float4*)(s.sc + w.n0 + c), q = *(const float4*)(s.sc + w.n0 + c + 4);
    sc[0] = p.x; sc[1] = p.y; sc[2] = p.z; sc[3] = p.w; sc[4] = q.x; sc[5] = q.y; sc[6] = q.z; sc[7] = q.w;
  }
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    const int r = 8 * (tid >> 4) + i, R = w.row0 + r;
    if (R >= S) break;                       // 16 スレッドで同じ行を見るので、半ワープ単位でそろう
    const uint4 v = sm.e[r][(c >> 3) ^ (r & 7)];
    const u32 mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    if (s.op == ROUTER) {
      const u32 vw[4] = {v.x, v.y, v.z, v.w};
      u32 key[8], pk[8];
      float pv[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {  // 上位 25 bit = p + 偏り + 2、下位 7 bit = 127 - 番号 (同点は小さい番号が先)
        const u32 f = (e & 1) ? vw[e >> 1] >> 16 : vw[e >> 1] & 0xFFFFu;
        key[e] = ((u32)(((float)f * (1.f / 65535.f) + sc[e] + 2.f) * 8388608.f) << 7) | (127 - c - e);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        u32 m = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) m = max(m, key[e]);
#pragma unroll
        for (int k = 1; k < 16; k <<= 1) m = max(m, __shfl_xor_sync(mask, m, k));
        const int id = 127 - (int)(m & 127);
        u32 f = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (key[e] == m) { key[e] = 0; f = (e & 1) ? vw[e >> 1] >> 16 : vw[e >> 1] & 0xFFFFu; }
        pv[j] = (float)__shfl_sync(mask, f, (tid & 16) + (id >> 3)); sum += pv[j]; pk[j] = id;
      }
      const float f = 8.f / fmaxf(sum, 1e-20f);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if ((tid & 15) == j) { ((long long*)s.out)[(long long)R * 8 + j] = pk[j]; s.ls[(long long)R * 8 + j] = pv[j] * f; }
      continue;
    }
    const long long o = (long long)R * s.ldo + w.n0 + c;
    if (s.op == PLAIN) {
      if (w.n0 + c < s.N) *(uint4*)((u16*)s.out + o) = v;
      continue;
    }
    float y[8], n = 0.f;
    ld8(y, v);
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= sc[e]; n += y[e] * y[e]; }
    // 行が半ワープなので、相手の半ワープが先に抜けても壊れない形 (16 レーンのマスク) で足す
#pragma unroll
    for (int k = 1; k < 16; k <<= 1)
      if (k == 1 || s.op == CLIP) n += __shfl_xor_sync(mask, n, k);
    float f = fminf(1.f, s.clip / (sqrtf(n) + 1e-6f));
    if (s.ls) f *= s.ls[R];
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] *= f;
    if (w.n0 + c >= s.N) continue;
    if (s.op == CLIP) *(uint4*)((u16*)s.out + o) = pk8(y);
    else {
      ((float4*)((float*)s.out + o))[0] = make_float4(y[0], y[1], y[2], y[3]);
      ((float4*)((float*)s.out + o))[1] = make_float4(y[4], y[5], y[6], y[7]);
    }
  }
}

extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void gemm(const Args a) {
  extern __shared__ __align__(128) char smem[];
  Sm& sm = *(Sm*)smem;
  MB_STATE;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mw = warp >> 2, nw = warp & 3, fr = lane >> 2, fq = lane & 3;
  int NN = 0;
  for (int i = 0; i < a.nseg; ++i) NN += (a.s[i].N + TB - 1) / TB;
  const int NM = (a.S + TB - 1) / TB, tiles = NM * NN;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) { mb_init(&sm.full[i], 256); mb_init(&sm.empty[i], 8); }
    MB_READY;
  }
  __syncthreads();
  // 読み込み側の位置 (タイル tl、段 gl、通し番号 sl) は計算側の NST - 1 段先を進む
  int tl = blockIdx.x, gl = 0, sl = 0;
  if (tl >= tiles) return;
  Where wl = where(a, tl, NM, NN), w = wl;
  auto feed = [&]() {
    if (tl >= tiles) return;
    const int i = sl % NST;
    if (sl >= NST) mb_wait(&sm.empty[i], (sl / NST - 1) & 1);
    load(sm, i, wl, gl, a.S MB_PASS);
    ++sl;
    if (++gl == wl.s->K >> 6) { gl = 0; tl += gridDim.x; if (tl < tiles) wl = where(a, tl, NM, NN); }
  };
#pragma unroll 1
  for (int i = 0; i < NST - 1; ++i) feed();
  // 計算側: 今の断片 f[cur] で MMA を出す前に次の断片の ldmatrix を出しておく。FP32 への換算は、次の組の最初の
  // MMA を出す直前に (i, j) ごとに行い、MMA と重ねる。
  int s = 0;                     // 断片を読み終えた段の通し番号 (次に待つ段)
  Frag f[2];
  float sw[8], sx[8];
  auto stage0 = [&](Frag& F) { mb_wait(&sm.full[s % NST], (s / NST) & 1); frag(F, sm, s % NST, 0, mw, nw, lane); };
  auto stage1 = [&](Frag& F) { frag(F, sm, s % NST, 1, mw, nw, lane); };
  auto done = [&]() { if (lane == 0) mb_arrive(&sm.empty[s % NST]); ++s; feed(); };
  auto scales = [&](int g) {
    const int z = (s >> 1) & 1;  // NST = 4 なので段番号の 2 で割った偶奇に等しい
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const u32 h = sm.sw[z][32 * nw + 8 * j + 2 * fq + e];
        sw[2 * j + e] = half2f((g & 1) ? h >> 16 : h & 0xFFFFu);
        sx[2 * j + e] = sm.sx[z][64 * mw + 16 * j + 8 * e + fr];
      }
  };
  stage0(f[0]);
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    if (tile != blockIdx.x) w = where(a, tile, NM, NN);
    const int NG = w.s->K >> 7;
    const bool more = tile + (int)gridDim.x < tiles;
    float d[4][4][4];
    int v[4][4][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) d[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
    auto conv = [&](int i, int j) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float t = __int_as_float(v[i][j][k] + 0x4B400000) - 12582912.f;  // |和| < 2^22 なので正確
        d[i][j][k] = __fmaf_rn(t * sw[2 * j + (k & 1)], sx[2 * i + (k >> 1)], d[i][j][k]);
      }
    };
#pragma unroll 1
    for (int g = 0; g < NG; ++g) {
      stage1(f[1]); done();
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (g) conv(i, j);
          mma8z(v[i][j], f[0].a[i], &f[0].b[j >> 1][2 * (j & 1)]);
        }
      stage0(f[0]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma8(v[i][j], f[1].a[i], &f[1].b[j >> 1][2 * (j & 1)]);
      stage1(f[1]); scales(g); done();
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma8(v[i][j], f[0].a[i], &f[0].b[j >> 1][2 * (j & 1)]);
      if (g + 1 < NG || more) stage0(f[0]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma8(v[i][j], f[1].a[i], &f[1].b[j >> 1][2 * (j & 1)]);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) conv(i >> 2, i & 3);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = 64 * mw + 16 * i + 8 * h + fr, c = 32 * nw + 8 * j + 2 * fq;
          u32 z;
          if (w.s->op == ROUTER) z = (u32)(65535.f * (.5f + .5f * tanha(.5f * d[i][j][2 * h])) + .5f) | (u32)(65535.f * (.5f + .5f * tanha(.5f * d[i][j][2 * h + 1])) + .5f) << 16;
          else z = pack2(d[i][j][2 * h], d[i][j][2 * h + 1]);
          ((u32*)&sm.e[r][(c >> 3) ^ (r & 7)])[fq] = z;
        }
    __syncthreads();
    epilogue(sm, w, a.S);
  }
}
