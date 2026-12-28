// SPDX-License-Identifier: Apache-2.0
// デコード用のエキスパート計算 (1-8 行)。重みはトレリス符号のまま読み、レジスターの中で展開して INT8 の行列演算に入れる。出力は moe1.cu / moe2.cu と同じ。
//   mo_gu : 入力側 (gate / up)。CTA = 仕事 1 つ x h の 64 ZG 行。16 ワープ = [h の 32 ZG 行 x 2][gate, up][列タイル 4]
//   mo_h  : h の回転と int8 化。CTA = 仕事 x トークン
//   mo_dn : 出力側。CTA = 出力 32 行 x 仕事 8 つ。16 ワープ = [仕事 8][列タイル 2]
// 仕事 = 1 つのエキスパートと、それを使うトークン (JM 本まで)。符号の形式と式は prefill/ENGINE.md の 7 章。
// moe2.cu との違い: 行列演算の 16 行の側に重みを置く。1 回で重み 16 行 x 32 列が進むので、行列演算の回数が半分になる (トークンは 8 列の側)
#include "dcommon.cuh"
#include "trellis5.cuh"
#ifndef JM
#define JM 1                 // 仕事 1 つのトークン数の上限 (1 行のとき 1、それ以外は 4)
#endif
#ifndef ZG
#define ZG 1                 // 入力側: 1 ワープが続けて受け持つタイルの数 (1、2)
#endif
constexpr int D = 2304, HD = 1152;
struct Side { const u8* pay; const i64* off; const u8* bits; const u16* rs; const float *sg, *q9; };
#if JM == 1
struct Item { int e, n, tok[JM]; float w[JM]; };
#else
struct Item { int e, n, tok[JM]; float w[JM]; int slot[JM]; };         // slot = そのトークンの上位 8 個の何番目か (足す順番を固定するため)
#endif
struct MoA { Side g, d; const u32* lut; const s8* xq; const float* sx; const Item* it; float* h; s8* hq; float* hs; float* out; float* part; int* cnt; int S, ni; };   // part [S][72][8][32] と cnt [72]: 2 行以上のときの途中の値
DI float rs2(u16 h) { return fmaxf(h2f(h), 1e-6f); }
DI void mma_w(int (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {          // a: 重み u8 (値 + 128) 16 行、b: 入力 s8 8 本
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifndef DEP
#define DEP 1                // 何ラウンド先まで読んでおくか
#endif
// 1 タイル (32 行 x 576 列) と入力の積。レーン = (r = lane / 4、q = lane % 4)。acc[p][2 h + i] = 重みの行 16 p + 8 h + r、トークン 2 q + i
// 重みの側では、レーン q が 1 ラウンド 16 状態のうち 4 q .. 4 q + 3 を持つ。その 4 つの窓は、4 q + 3 の終わりで揃えた (H : L) から決まったシフトで取れる。
// 語はレーンごとに番地を変えて読むので、選択の命令が要らない (16 ビットの端数がある 5、7 ビットだけ 2 個)
#ifndef PF
#define PF 0                 // 1 ビット目: 始めに最初の段を先に読み始める。2 ビット目: 次のタイルの頭を、いまのタイルの途中で読み始める。どちらも遅い (同じ番地を 2 度読むため)。0 のまま使う
#endif
#ifndef PFR
#define PFR 4                // 次のタイルを読み始める段
#endif
#ifndef PFN
#define PFN 1                // 先読みの量 (KB)
#endif
DI void touch(const u8* p) {                                           // 値は使わない。L1 / L2 に持ってくるだけ
#pragma unroll
  for (int i = 0; i < PFN; ++i) { u32 v; asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(v) : "l"(p + (threadIdx.x & 31) * 32 + i * 1024)); }
}
template <int B> DI void tile(const u8* t, u32 k64, u32 xp, int (&acc)[2][4], const u8* nxt) {
  constexpr int RB = 64 * B; constexpr bool ODD = B == 5 || B == 7;
  const int lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3, E = 4 * B * (q + 1), wi = (E - 1) >> 5, z = 32 * (wi + 1) - E, nw = B == 4 ? 2 : B < 7 ? 3 : 4;   // nw: 1 ラウンドの語の数
  auto off = [&](int i, int row) __attribute__((always_inline)) { return B == 8 ? row * 16 + 4 * i : i < 2 ? row * 8 + 4 * i : i == 2 && B != 5 ? 256 + row * 4 : row * 8; };                     // 端数の語はここでは読まない (ダミー)
  const bool wrap = wi == 0; int ol[4], oh[4]; const int ot = B == 5 ? 256 : 384;
#pragma unroll
  for (int g = 0; g < 4; ++g) { ol[g] = off(wi, g * 8 + r); oh[g] = wrap ? off(nw - 1, g * 8 + r) - RB : off(wi - 1, g * 8 + r); }
#pragma unroll
  for (int g = 0; g < 8; ++g) acc[g >> 2][g & 3] = 0;
  struct Rd { u32 l[4], h[4]; };
#ifndef LD64
#define LD64 1               // 1: 読み出しの回数を減らす。B = 4 は 8 バイトを 1 回 (前の段の後ろの語は取っておく)、B = 5、7 は 4 バイトを 2 回 (端数の 2 バイトは隣の行と一緒に読む)
#endif
  constexpr bool W2 = LD64 && B == 4, O2 = LD64 && ODD; const u32 sr = q == 0 ? 16 * (r & 1) : 0, sl = q == 3 ? 16 * (~r & 1) : 0; int al[4], ah[4];
  if (O2)
#pragma unroll
    for (int g = 0; g < 4; ++g) { const int row = g * 8 + r, e = ot + (row & ~1) * 2; al[g] = q == 3 ? e : ol[g]; ah[g] = q == 0 ? e - RB : oh[g]; }
  auto load = [&](Rd& n, int R) __attribute__((always_inline)) {
    const u8 *p = t + R * RB, *ph = wrap && R == 0 ? p + 9 * RB : p;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      if (W2) { asm volatile("ld.global.v2.b32 {%0,%1}, [%2];" : "=r"(n.l[g]), "=r"(n.h[g]) : "l"(p + (g * 8 + r) * 8)); continue; }      // l = 前の語、h = 後ろの語 (使うときに並べ替える)
      if (O2) { n.l[g] = *(const u32*)(p + al[g]); n.h[g] = *(const u32*)(ph + ah[g]); continue; }
      n.l[g] = *(const u32*)(p + ol[g]);
      if (!ODD) n.h[g] = *(const u32*)(ph + oh[g]);
      else {
        const u32 e = *(const u16*)((q == 0 ? ph - RB : p) + ot + (g * 8 + r) * 2), h = *(const u32*)(q == 0 ? p + ol[g] : p + oh[g]);
        n.h[g] = q == 0 ? e : h; n.l[g] = q == 3 ? e << 16 : n.l[g];
      }
    }
  };
  u32 pv[4];                                                           // B = 4: 前の段の後ろの語 (最初の段の前は、最後の段)
  if (W2)
#pragma unroll
    for (int g = 0; g < 4; ++g) pv[g] = *(const u32*)(t + 8 * RB + (g * 8 + r) * 8 + 4);
  Rd nx[DEP];
#pragma unroll
  for (int i = 0; i < DEP; ++i) load(nx[i], i);
  constexpr int UN = DEP == 1 ? 1 : 9;
#pragma unroll UN
  for (int R = 0; R < 9; ++R) {
    Rd w = nx[R % DEP];
    if ((PF & 2) && R == PFR && nxt) touch(nxt);
    if (W2)
#pragma unroll
      for (int g = 0; g < 4; ++g) { const u32 a = w.l[g], c = w.h[g]; w.l[g] = q < 2 ? a : c; w.h[g] = q < 2 ? pv[g] : a; pv[g] = c; }
    if (O2)
#pragma unroll
      for (int g = 0; g < 4; ++g) { w.l[g] <<= sl; w.h[g] >>= sr; }
    if (R + DEP < 9) load(nx[R % DEP], R + DEP);
    u32 L[4], H[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) { L[g] = B == 8 ? w.l[g] : __funnelshift_r(w.l[g], w.h[g], z); H[g] = B == 8 ? w.h[g] : w.h[g] >> z; }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      u32 a0, a2; asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(a0), "=r"(a2) : "r"(xp + R * 64 + 16 * q + 8 * k));
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        u32 b[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int g = 2 * p + h, s = B * (3 - 2 * k - i);           // s: 窓の右端までのビット数
            const u32 f = s == 0 ? L[g] : s <= 16 ? L[g] >> s : __funnelshift_r(L[g], H[g], s), f8 = s <= 16 ? L[g] >> (s + 8) : s < 24 ? __funnelshift_r(L[g], H[g], s + 8) : H[g] >> (s - 24);
            b[h][i] = dec(f, f8, k64);
          }
        mma_w(acc[p], b[0][0], b[1][0], b[0][1], b[1][1], a0, a2);
      }
    }
  }
}
DI void run(int bits, const u8* t, u32 lut, u32 xp, int (&acc)[2][4], const u8* nxt = nullptr) {
  if (bits == 4) tile<4>(t, lut, xp, acc, nxt); else if (bits == 5) tile<5>(t, lut, xp, acc, nxt); else if (bits == 6) tile<6>(t, lut, xp, acc, nxt);
  else if (bits == 7) tile<7>(t, lut, xp, acc, nxt); else tile<8>(t, lut, xp, acc, nxt);
}
DI float act(float g, float u) {                                       // 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25)
  g = fmaxf(g, -40.f); u = fminf(fmaxf(u, -300.f), 300.f);
  const float E = exp2f(g * -0.72134752f), F = exp2f(u * -0.11541560f);
  return 100.f * (1.f - E) * (1.f - F) * __frcp_rn((1.f + E) * (1.f + E * E) * (1.f + F));
}
constexpr int SX = 2336;                                               // 1 行の間隔 (銀行の衝突を避けて 32 B ずらす)
struct SG { Tab T; int xs[4][JM]; int sum[16][ZG][32][JM]; s8 x[JM][SX]; };
#ifndef CPS
#define CPS 2                // 1 SM に同時に載せる CTA の数。2 ならレジスターは 64 個まで
#endif
DI void ldu16(u32& v, const u16* p) { asm volatile("ld.global.u16 %0, [%1];" : "=r"(v) : "l"(p)); }
#if JM == 1                  // 共有変数は 1 つだけ。番地 SB から始まる
#define SHV(T) static __shared__ __align__(256) T sm
#else                        // 48 KB を超えるので、大きさは起動のときに渡す
#define SHV(T) extern __shared__ __align__(256) char raw[]; T& sm = *(T*)raw
#endif
extern "C" __global__ __launch_bounds__(512, CPS) void mo_gu(const MoA a) {
  SHV(SG);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3, b = blockIdx.x, i = b % a.ni, hb = b / a.ni;
  const Item& I = a.it[i]; const int n = I.n, e = I.e; if (n == 0) return;
  if (su(&sm) != SB) __trap();
  // 読みを先に全部出す: 表の元、x、重みの番地、重みの最初の段。共有メモリーへ書くのはその後
  const u32 k64 = blockDim.x >> 3; u32 l0[2]; ldl(l0, a.lut, tid); uint4 xv[2] = {};
  if (tid < 72) { const uint4* p = (const uint4*)(a.xq + (i64)I.tok[0] * D + tid * 32); xv[0] = p[0]; xv[1] = p[1]; }
  const int c = warp & 3, side = (warp >> 2) & 1, hs = warp >> 3, rg = (hb * 2 + hs) * ZG + 36 * side, bits = a.g.bits[e]; const u8* t = a.g.pay + a.g.off[e] + (i64)(rg * 4 + c) * bits * 576;
  if (PF & 1) touch(t);
  const int row = (hb * 2 * ZG + warp) * 32 + lane; u32 rg0 = 0, ru0 = 0;             // 最後の倍率 (後で待たないように先に読む)
  if (warp < 2 * ZG) { ldu16(rg0, a.g.rs + (i64)e * D + row); ldu16(ru0, a.g.rs + (i64)e * D + HD + row); }
  mktab(sm.T, l0, tid);
  if (tid < 72) { ((uint4*)&sm.x[0][tid * 32])[0] = xv[0]; ((uint4*)&sm.x[0][tid * 32])[1] = xv[1]; }
  if (JM > 1)
#pragma unroll 1
  for (int k = tid; k < (n - 1) * 72; k += blockDim.x) {               // 2 本目からの x
    const int j = k / 72 + 1, c = k % 72; const uint4* p = (const uint4*)(a.xq + (i64)I.tok[j] * D + c * 32);
    ((uint4*)&sm.x[j][c * 32])[0] = p[0]; ((uint4*)&sm.x[j][c * 32])[1] = p[1];
  }
  __syncthreads();
  if (warp < 4)                                                        // + 128 の補正に使う、タイルごとの x の和
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
      int s = 0;
#pragma unroll
      for (int k = 0; k < 18; ++k) s += sm.x[j][c * 576 + lane * 18 + k];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) s += __shfl_xor_sync(ALL, s, d);
      if (lane == 0) sm.xs[c][j] = s * 128;
    }
  const u32 xp = su(sm.x[r < n ? r : 0]) + c * 576;
#pragma unroll 1
  for (int z = 0; z < ZG; ++z) {
    int acc[2][4]; run(bits, t + (i64)z * 4 * bits * 576, k64, xp, acc, z + 1 < ZG ? t + (i64)(z + 1) * 4 * bits * 576 : nullptr);
#pragma unroll
    for (int k = 0; k < 8; ++k) { const int j = 2 * q + (k & 1); if (j < n && j < JM) sm.sum[warp][z][(k >> 2) * 16 + ((k >> 1) & 1) * 8 + r][j] = acc[k >> 2][k & 3]; }
  }
  __syncthreads();
  if (warp < 2 * ZG)
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
      const int w0 = warp / ZG * 8, z = warp % ZG; int g = 0, u = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) { g += sm.sum[w0 + k][z][lane][j] - sm.xs[k][j]; u += sm.sum[w0 + 4 + k][z][lane][j] - sm.xs[k][j]; }
      const float s = a.sx[I.tok[j]] * (1.f / 36.f);
      a.h[((i64)i * JM + j) * HD + row] = act(s * rs2(rg0) * (float)g, s * rs2(ru0) * (float)u);
    }
}
extern "C" __global__ void mo_h(const MoA a) {                         // 288 スレッド: ワープ = 128 個の組、レーン = 4 個
  __shared__ __align__(16) float W[9][128]; __shared__ float mx[9];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i = blockIdx.x / JM, j = blockIdx.x % JM, c0 = warp * 128 + lane * 4;
  const Item& I = a.it[i]; if (j >= I.n) return;
  float4 h = *(const float4*)(a.h + (i64)blockIdx.x * HD + c0);        // 出荷と同じく BF16 に丸めてから回す
  const u32 h0 = pack2(h.x, h.y), h1 = pack2(h.z, h.w); h = make_float4(bflo(h0), bfhi(h0), bflo(h1), bfhi(h1));
  const float4 s = *(const float4*)(a.d.sg + c0); float y[4] = {h.x * s.x, h.y * s.y, h.z * s.z, h.w * s.w};
#pragma unroll
  for (int k = 1; k < 4; k <<= 1)
#pragma unroll
    for (int e = 0; e < 4; ++e) if (!(e & k)) { const float u = y[e], v = y[e | k]; y[e] = u + v; y[e | k] = u - v; }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const float sg = (lane & d) ? -1.f : 1.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) y[e] = xs(y[e], d) + sg * y[e]; }
  *(float4*)&W[warp][lane * 4] = make_float4(y[0], y[1], y[2], y[3]); float Q[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) Q[k] = a.d.q9[warp * 9 + k] * 0.08838834764831845f;
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) y[e] = 0;
#pragma unroll
  for (int k = 0; k < 9; ++k) { const float4 v = *(const float4*)&W[k][lane * 4]; y[0] += Q[k] * v.x; y[1] += Q[k] * v.y; y[2] += Q[k] * v.z; y[3] += Q[k] * v.w; }
  float m = 1e-8f;
#pragma unroll
  for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(y[e]));
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) m = fmaxf(m, xs(m, d));
  if (lane == 0) mx[warp] = m;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 9; ++k) m = fmaxf(m, mx[k]);
  const float inv = 127.f / m; u32 o = 0;
#pragma unroll
  for (int e = 0; e < 4; ++e) o |= (u32)(__float2int_rn(y[e] * inv) & 255) << (8 * e);
  *(u32*)(a.hq + (i64)blockIdx.x * HD + c0) = o;
  if (tid == 0) a.hs[blockIdx.x] = m * (1.f / 127.f / 36.f) * I.w[j];
}
struct SD { Tab T; int sum[16][32][JM], xs[8][2][JM]; float part[8][32]; int end, pad[3]; s8 x[8 * JM * (HD + 32)]; };
extern "C" __global__ __launch_bounds__(512, CPS) void mo_dn(const MoA a) {
  SHV(SD); constexpr int SH = HD + 32, J = JM;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3, rg = blockIdx.x % 72, i0 = blockIdx.x / 72 * 8, iw = warp >> 1, c = warp & 1;
  s8* X = sm.x;
  if (su(&sm) != SB) __trap();
  const u32 k64 = blockDim.x >> 3; u32 l0[2]; ldl(l0, a.lut, tid);
  uint4 xv[2] = {};                                                    // J = 1: 8 本 x 72 個 = 576 個なので、1 スレッドに 2 個まで
  if (J == 1)
#pragma unroll
    for (int i = 0; i < 2; ++i) { const int k = tid + 512 * i; if (k < 8 * 72) xv[i] = *(const uint4*)(a.hq + (i64)(i0 + k / 72) * HD + k % 72 * 16); }
  const Item& I = a.it[i0 + iw]; const int n = I.n, e = I.e; u32 rs = 0; const int bits = n ? a.d.bits[e] : 0; const u8* t = n ? a.d.pay + a.d.off[e] + (i64)(rg * 2 + c) * bits * 576 : nullptr;
  if ((PF & 1) && n) touch(t);
  if (c == 0 && n) ldu16(rs, a.d.rs + (i64)e * D + rg * 32 + lane);
  mktab(sm.T, l0, tid);
  if (J == 1)
#pragma unroll
    for (int i = 0; i < 2; ++i) { const int k = tid + 512 * i; if (k < 8 * 72) *(uint4*)(X + k / 72 * SH + k % 72 * 16) = xv[i]; }
  else
#pragma unroll 1
    for (int k = tid; k < 8 * J * 72; k += blockDim.x) { const int o = k / 72, c = k % 72; *(uint4*)(X + o * SH + c * 16) = *(const uint4*)(a.hq + ((i64)i0 * J + o) * HD + c * 16); }
  __syncthreads();
  if (n) {
    const s8* x = X + iw * J * SH + c * 576;
#pragma unroll 1
    for (int j = 0; j < n; ++j) {                                      // + 128 の補正
      int s = 0;
#pragma unroll
      for (int k = 0; k < 18; ++k) s += x[j * SH + lane * 18 + k];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) s += __shfl_xor_sync(ALL, s, d);
      if (lane == 0) sm.xs[iw][c][j] = s * 128;
    }
    int acc[2][4]; run(bits, t, k64, su(x) + (r < n ? r : 0) * SH, acc);
#pragma unroll
    for (int k = 0; k < 8; ++k) { const int j = 2 * q + (k & 1); if (j < n && j < JM) sm.sum[warp][(k >> 2) * 16 + ((k >> 1) & 1) * 8 + r][j] = acc[k >> 2][k & 3]; }
  }
  __syncthreads();
  if (c == 0) {
    if (J == 1) sm.part[iw][lane] = n ? a.hs[i0 + iw] * rs2(rs) * (float)(sm.sum[warp][lane][0] + sm.sum[warp + 1][lane][0] - sm.xs[iw][0][0] - sm.xs[iw][1][0]) : 0.f;
#if JM > 1
    else
#pragma unroll 1
      for (int j = 0; j < n; ++j) a.part[((I.tok[j] * 72 + rg) * 8 + I.slot[j]) * 32 + lane] = a.hs[(i0 + iw) * J + j] * rs2(rs) * (float)(sm.sum[warp][lane][j] + sm.sum[warp + 1][lane][j] - sm.xs[iw][0][j] - sm.xs[iw][1][j]);
#endif
  }
  __syncthreads();
  if (J > 1) {                                                         // 同じ 32 行を受け持つ S 個の CTA のうち、最後に終わった物が 8 個を順番どおりに足す (原子加算だと順番が変わり、結果が毎回変わる)
    if (tid == 0) { __threadfence(); sm.end = atomicAdd(a.cnt + rg, 1) == a.S - 1; __threadfence(); }
    __syncthreads();
    if (sm.end)
#pragma unroll 1
      for (int k = tid; k < a.S * 32; k += blockDim.x) {
        const int t = k >> 5; const volatile float* p = a.part + (t * 72 + rg) * 256 + (k & 31); float y = 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) y += p[s * 32];
        a.out[(i64)t * D + rg * 32 + (k & 31)] = y;
      }
    return;
  }
  if (tid < 32) { float y = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) y += sm.part[k][lane];
    a.out[rg * 32 + lane] = y; }
}
// 上位 8 個 (idx, w) → 仕事の一覧。1 行のときは 8 個がそのまま仕事になる
extern "C" __global__ void mo_plan(const i64* idx, const float* w, Item* it, int* cnt, int S, int ni) {
  const int tid = threadIdx.x;
  if (tid < 72) cnt[tid] = 0;
  if (tid) return;
  int k = 0; short at[128];
  if (S > 1) for (int i = 0; i < 128; ++i) at[i] = -1;
  for (int t = 0; t < S; ++t)
    for (int j = 0; j < 8; ++j) {
      const int e = (int)idx[t * 8 + j]; int p = S > 1 ? at[e] : -1;
      if (p < 0 || it[p].n == JM) { p = k++; it[p].e = e; it[p].n = 0; if (S > 1) at[e] = (short)p; }
      const int m = it[p].n; it[p].tok[m] = t; it[p].w[m] = w[t * 8 + j]; it[p].n = m + 1;
#if JM > 1
      it[p].slot[m] = j;
#endif
    }
  for (; k < ni; ++k) it[k].n = 0;
}
