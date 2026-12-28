// SPDX-License-Identifier: Apache-2.0
// デコード用の注意 (1-8 行)。確率は sink の logit を基準にした exp のまま足し (値は 2^±90 に収まる)、最大値を引く操作も 2 段の softmax も使わない。
// 部分和 acc [部分][S][24][128] と den [部分][S][24] を書き、次のカーネル (trunk.cu の ogr) が acc の和 / (1 + den の和) にする。
//   at_near : 圧縮していないキー。CTA = KV ヘッド x 256 個の区切り。MODE 0 = スライド層の環 (BF16)、MODE 1 = グローバル層の half の置き場
//   at_far  : fkv5 の封印済みブロック。係数の座標のまま、q を 1 回だけ変換して掛ける (K を展開しない)
#include "dcommon.cuh"
DI float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
constexpr float ISQ = 0.08838834764831845f;
DI void mma_b(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
struct NearA {
  const u16 *q; const float *rs, *rel; const u16* sink;         // q BF16 [S][3072]、rs f32 [S][24][16]、rel f32 [1024][16]、sink BF16 [S][24]
  const u16 *k, *v; i64 hs;                                      // 過去の置き場 [8][hs / 128][128]
  const u16 *nk, *nv;                                            // 今の行 BF16 [8][S][128]
  const u32* sealed; const int* ppos;                            // 封印済みブロックの数 (MODE 1)、最初の行の位置
  float *acc, *den; int S, nseg, nr, r0;                         // nseg = 過去の置き場の区切りの数。クエリーは行 r0 から nr 行 (8 まで)。q、rs、sink、acc、den は行 r0 の番地
};
#ifdef NQ                                                        // 1 回の行列演算で扱うクエリーの組 (8 本) の数 = (3 S + 7) / 8
extern "C" __global__ __launch_bounds__(512, 1) void at_near(const NearA a) {              // 512 スレッド: 16 ワープ x 16 キー
  constexpr int MS = NQ * 8 / 3;                                 // 行数の上限
  __shared__ __align__(16) u16 q[NQ * 8][128 + 8]; __shared__ __align__(16) u16 rs[NQ * 8][24]; __shared__ float w[NQ * 8][256], part[NQ * 8][128], sk[NQ * 8], dn[16][NQ * 8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, c = lane & 3, kvh = blockIdx.x & 7, seg = blockIdx.x >> 3, S = a.S, nr = a.nr, nq = 3 * nr;
  const int pos = *a.ppos; const bool fresh = seg == a.nseg;     // fresh = 今の行だけの区切り (スライド層で 2 行以上のとき)
  const int add = MODE || S == 1 ? S : 0;                        // 今の行を過去の置き場の続きの番号で扱う (環では、1 行なら入れ替わる古いキーが窓の外なので同じ番号でよい)
  float* acc = a.acc + (i64)seg * S * 3072; float* den = a.den + seg * S * 24;
  const int ns = MODE ? 64 * (int)*a.sealed : 0, last = pos - 1 + add, cap = MODE ? pos - ns + S : min(1024, last + 1);
  // 位置: 置き場の番号 s → 絶対位置 (無ければ -1)
  auto where = [&](int i) __attribute__((always_inline)) {
    if (fresh) return i < S ? pos + i : -1;
    const int s = seg * 256 + i; if (s >= cap && (MODE || last < 1023)) return -1;
    if (MODE) return s < 64 ? s : s + ns;         // pos < 64 のとき ns = 0
    return last - ((last - s) & 1023);
  };
  const bool any = fresh || seg * 256 < cap;
  if (!any) {
    for (int i = tid; i < nq * 32; i += 512) ((float4*)(acc + (i / 96) * 3072 + (kvh * 3 + (i / 32) % 3) * 128))[i & 31] = make_float4(0, 0, 0, 0);
    if (tid < nq) den[(tid / 3) * 24 + kvh * 3 + tid % 3] = 0; return;
  }
  // クエリー: 128 次元を 4 レーンに 32 個ずつ (テンソルコアの列の並びは自由)
#pragma unroll 1
  for (int i = tid; i < NQ * 8 * 16; i += 512) { const int j = i >> 4; uint4 z = j < nq ? *(const uint4*)(a.q + (i64)(j / 3) * 3072 + (kvh * 3 + j % 3) * 128 + (i & 15) * 8) : make_uint4(0, 0, 0, 0);
    if (MODE && !fresh) { float x[8]; bld8(x, z); z = hpk8(x); }   // 相手が half なので合わせる
    *(uint4*)&q[j][(i & 15) * 8] = z; }
#pragma unroll 1
  for (int i = tid; i < NQ * 8 * 8; i += 512) { const int j = i >> 3; float2 z = {0, 0}; if (j < nq) z = *(const float2*)(a.rs + (j / 3) * 384 + (kvh * 3 + j % 3) * 16 + (i & 7) * 2); *(u32*)&rs[j][(i & 7) * 2] = hpack(z.x, z.y); }
#pragma unroll 1
  for (int i = tid; i < NQ * 8 * 32; i += 512) ((float4*)part)[i] = make_float4(0, 0, 0, 0);
  if (tid < NQ * 8) sk[tid] = tid < nq ? bflo(a.sink[(tid / 3) * 24 + kvh * 3 + tid % 3]) : 0.f;
  const u16 *K = fresh ? a.nk + (i64)kvh * S * 128 : a.k + kvh * a.hs + seg * 256 * 128, *V = fresh ? a.nv + (i64)kvh * S * 128 : a.v + kvh * a.hs + seg * 256 * 128;
  const bool hf = MODE && !fresh;
  // 今の行は nk / nv から読み、half の置き場と混ぜるときは half に直す
  auto row = [&](const u16* past, const u16* now, int slot, int p, int d) __attribute__((always_inline)) {
    if (p < 0) return make_uint4(0, 0, 0, 0);
    if (fresh || p < pos) return *(const uint4*)(past + (MODE || fresh ? slot : slot + (p & ((int)(a.hs >> 7) - 1) & 1024)) * 128 + d);          // 環は 1024 行か 2048 行
    const uint4 z = *(const uint4*)(now + ((i64)kvh * S + p - pos) * 128 + d); if (!hf) return z;
    float x[8]; bld8(x, z); return hpk8(x);
  };
  // K: 自分の 2 行 x 32 次元、V: 自分の 8 行 x 8 次元。先に全部読み始める
  const int k0 = warp * 16 + r; const int pk[2] = {where(k0), where(k0 + 8)}; uint4 kr[2][4], vr[8]; int pv[8];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) kr[h][e] = row(K, a.nk, k0 + 8 * h, pk[h], c * 32 + e * 8);
  const int vd = (warp & 3) * 32 + c * 8, vk = (warp >> 2) * 64 + r;
  auto loadv = [&]() __attribute__((always_inline)) {
  #pragma unroll
    for (int i = 0; i < 8; ++i) { pv[i] = where(vk + 8 * i); vr[i] = row(V, a.nv, vk + 8 * i, pv[i], vd); }
  };
  if (!MODE) loadv();                                            // MODE 1 はレジスターが足りないので、K を使い終わってから読む
  __syncthreads();
  float d[NQ][4];
#pragma unroll
  for (int j = 0; j < NQ; ++j) {
    d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint4 b = *(const uint4*)&q[j * 8 + r][c * 32 + e * 8]; const uint4 &x = kr[0][e], &y = kr[1][e];
      if (hf) { mma_h(d[j], x.x, y.x, x.y, y.y, b.x, b.y); mma_h(d[j], x.z, y.z, x.w, y.w, b.z, b.w); }
      else { mma_b(d[j], x.x, y.x, x.y, y.y, b.x, b.y); mma_b(d[j], x.z, y.z, x.w, y.w, b.z, b.w); }
    }
  }
  if (MODE) loadv();
  float ds[NQ][2];
#pragma unroll
  for (int j = 0; j < NQ; ++j) ds[j][0] = ds[j][1] = 0;
  // 相対位置: 行ごとに距離が違うので、行ごとに表を引いて掛ける
#pragma unroll
  for (int n = 0; n < MS; ++n) if (n < nr) {
    float g[4] = {0, 0, 0, 0}; u32 t[2][2]; int D[2]; const int jq = n * 3 + (r < 3 ? r : 0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      D[h] = pos + a.r0 + n - pk[h]; float4 z = {0, 0, 0, 0};
      if (pk[h] >= 0 && (u32)D[h] < 1024u) z = *(const float4*)(a.rel + D[h] * 16 + c * 4);
      t[h][0] = hpack(z.x, z.y); t[h][1] = hpack(z.z, z.w);
    }
    const u32* b = (const u32*)&rs[jq][c * 4]; mma_h(g, t[0][0], t[1][0], t[0][1], t[1][1], b[0], b[1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {                                // クエリー 2 c + (i & 1)、キー r + 8 (i >> 1)。g の列は行の中の頭の番号
      const int m = 2 * c + (i & 1); if (m >= 3) continue;
      const int j = n * 3 + m, h = i >> 1; float s = g[i];
      // q・k は別の並びにあるので、共有メモリーを通して足す
      w[j][k0 + 8 * h] = (pk[h] >= 0 && D[h] >= 0 && (MODE || D[h] < 1024)) ? s - sk[j] : -1e30f;
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NQ; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int m = j * 8 + 2 * c + (i & 1); if (m >= nq) continue;
      float& z = w[m][k0 + 8 * (i >> 1)]; const float s = z; const float p = s < -1e29f ? 0.f : __expf(fminf(s + d[j][i] * ISQ, 80.f)); z = p; ds[j][i & 1] += p;
    }
#pragma unroll
  for (int j = 0; j < NQ; ++j)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) ds[j][i] += xs(ds[j][i], x);
      if (r == 0) dn[warp][j * 8 + 2 * c + i] = ds[j][i];
    }
  __syncthreads();
#pragma unroll 1
  for (int j = 0; j < nq; j += 3) {                              // 1 行 (3 頭) ずつ。足す順番を決めて、毎回同じ値にする
    float o[3][8];
#pragma unroll
    for (int m = 0; m < 3; ++m)
#pragma unroll
      for (int e = 0; e < 8; ++e) o[m][e] = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x[8]; if (hf) hld8(x, vr[i]); else bld8(x, vr[i]);
#pragma unroll
      for (int m = 0; m < 3; ++m) { const float p = w[j + m][vk + 8 * i];
#pragma unroll
        for (int e = 0; e < 8; ++e) o[m][e] += p * x[e]; }
    }
#pragma unroll
    for (int m = 0; m < 3; ++m)
#pragma unroll
      for (int x = 4; x < 32; x <<= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[m][e] += xs(o[m][e], x);
#pragma unroll 1
    for (int g = 0; g < 4; ++g) {
      if (r == 0 && (warp >> 2) == g)
#pragma unroll
        for (int m = 0; m < 3; ++m)
#pragma unroll
          for (int e = 0; e < 8; ++e) part[j + m][vd + e] += o[m][e];
      __syncthreads();
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int i = tid; i < nq * 32; i += 512) {
    const int j = i >> 5, e = (i & 31) * 4; *(float4*)(acc + (j / 3) * 3072 + (kvh * 3 + j % 3) * 128 + e) = *(const float4*)&part[j][e];
  }
  if (tid < nq) { float s = 0;
#pragma unroll
    for (int g = 0; g < 16; ++g) s += dn[g][tid];
    den[(tid / 3) * 24 + kvh * 3 + tid % 3] = s; }
}
#endif
// 今の行を環へ書く (確定した n 行)。1 スレッド = 32 B
extern "C" __global__ void at_ring(const u16* k, const u16* v, u16* rk, u16* rv, const int* ppos, int S, int n) {
  const int pos = *ppos, i = blockIdx.x * blockDim.x + threadIdx.x, d = (i & 7) * 16, h = (i >> 3) & 7, s = i >> 6; if (s >= n) return;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint4* a = (const uint4*)((w ? v : k) + ((i64)h * S + s) * 128 + d); uint4* b = (uint4*)((w ? rv : rk) + ((i64)h * 1024 + ((pos + s) & 1023)) * 128 + d);
    b[0] = a[0]; b[1] = a[1];
  }
}
// ---- 封印済みブロック (形式は prefill/attn/fkdec.cu と fk_ref.py)。1 レコード = 16 トークン、係数 = 時間 DCT-16 x 次元 Hadamard-64 が 2 群。
//   q・k(t) = sum_f DCT[t][f] 倍率[f][g] (sum_j 符号[f][j] q^[g][j]) + q・平均、q^ = 符号つき Hadamard を q の側に 1 回だけ掛けた物。
//   V も同じで、確率に DCT の転置を掛けてから符号と掛け、Hadamard は最後に 1 回だけ。
struct FarA {
  const u16 *q; const float *rs, *rel; const u16* sink;
  const u8 *k0, *k1; const u16* ks; const u8 *v0, *v1; const u16* vs; const u8 *kperm, *vperm; const float* kstd; const s8* kmean; const u16* kms; const u32* sealed;
  const int* ppos; float *acc, *den; int S, nb64, nb16, seed_k, seed_v, nc; float eps; int nr, r0, pad;
};
#if defined(NQ) && MODE == 1
DI float sgn8(int g, u32 seed, int head, int j) {
  u32 h = ((g * 0x83u + seed) * 0x9E3779B1u) ^ ((g * 16u + head * 32u + (j >> 2)) * 0x85EBCA77u);
  h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; return (h >> (j & 3)) & 1 ? -0.125f : 0.125f;
}
DI void had64(float (&x)[2], int l) {                            // 1 ワープ = 64 点 (レーンが連続する 2 個)。正規化なし
  { const float a = x[0], b = x[1]; x[0] = a + b; x[1] = a - b; }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const float s = (l & d) ? -1.f : 1.f; x[0] = xs(x[0], d) + s * x[0]; x[1] = xs(x[1], d) + s * x[1]; }
}
DI float dct(int t, int f) { return f ? 0.35355339059327373f * cospif((float)((2 * t + 1) * f) * (1.f / 32.f)) : 0.25f; }
extern "C" __global__ __launch_bounds__(512, NQ == 1 ? 2 : 1) void at_far(const FarA a) {                // 512 スレッド。1 ワープが 64 トークンのブロックを 1 つずつ
  constexpr int MS = NQ * 8 / 3;
  __shared__ __align__(16) u16 qh[NQ * 8][128 + 8], tr[16][2][NQ * 8][16]; __shared__ __align__(16) u16 rs[NQ * 8][24]; __shared__ float qn[NQ * 8][128], sk[NQ * 8], dn[NQ * 8]; __shared__ u32 L4[256], L2[16];
  static const __constant__ u16 M4[16] = {0xc15b, 0xc011, 0xbe5c, 0xbcef, 0xbb65, 0xb925, 0xb611, 0xb002, 0x3002, 0x3611, 0x3925, 0x3b65, 0x3cef, 0x3e5c, 0x4011, 0x415b}, M2[4] = {0xbe05, 0xb73c, 0x373c, 0x3e05};
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, c = lane & 3, head = blockIdx.x & 7, ch = blockIdx.x >> 3, S = a.nr, nq = 3 * S, nb = (int)*a.sealed, pos = *a.ppos + a.r0;
  float* acc = a.acc + (i64)ch * a.S * 3072; float* den = a.den + ch * a.S * 24; 
#ifdef NCFIX
  const int m = a.nc;
#else
  const int m = min(a.nc, max(1, (nb + 15) >> 4));             // 使う CTA。1 ワープに 1 ブロックより細かくは分けない (余りは 0 を書いて終わる)
#endif
  const int b0 = ch < m ? nb * ch / m : nb, b1 = ch < m ? nb * (ch + 1) / m : nb;
  if (b0 == b1) {
    for (int i = tid; i < nq * 32; i += 512) ((float4*)(acc + (i / 96) * 3072 + (head * 3 + (i / 32) % 3) * 128))[i & 31] = make_float4(0, 0, 0, 0);
    if (tid < nq) den[(tid / 3) * 24 + head * 3 + tid % 3] = 0; return;
  }
  if (tid < 256) L4[tid] = M4[tid & 15] | (u32)M4[tid >> 4] << 16; else if (tid < 272) L2[tid - 256] = M2[tid & 3] | (u32)M2[(tid >> 2) & 3] << 16;
#pragma unroll 1
  for (int i = tid; i < NQ * 8 * 16; i += 512) { const int j = i >> 4; float x[8] = {0, 0, 0, 0, 0, 0, 0, 0}; if (j < nq) bld8(x, *(const uint4*)(a.q + (i64)(j / 3) * 3072 + (head * 3 + j % 3) * 128 + (i & 15) * 8));
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= ISQ; st8f(&qn[j][(i & 15) * 8], x); }
#pragma unroll 1
  for (int i = tid; i < NQ * 8 * 8; i += 512) { const int j = i >> 3; float2 z = {0, 0}; if (j < nq) z = *(const float2*)(a.rs + (j / 3) * 384 + (head * 3 + j % 3) * 16 + (i & 7) * 2); *(u32*)&rs[j][(i & 7) * 2] = hpack(z.x, z.y); }
  if (tid < NQ * 8) { sk[tid] = tid < nq ? bflo(a.sink[(tid / 3) * 24 + head * 3 + tid % 3]) : 0.f; dn[tid] = 0; }
  __syncthreads();
#pragma unroll 1
  for (int w = warp; w < NQ * 16; w += 16) {                     // q を係数の座標へ
    const int j = w >> 1, g = w & 1; float x[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) { const int i = lane * 2 + e, p = a.kperm[head * 64 + g * 32 + (i & 31)]; x[e] = qn[j][p + (i & 32) * 2] * sgn8(g, a.seed_k, head, i) * a.kstd[head * 64 + p]; }
    had64(x, lane); *(u32*)&qh[j][g * 64 + lane * 2] = hpack(x[0], x[1]);
  }
  __syncthreads();
  u32 A[4], At[4];                                               // DCT [t][f] とその転置
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 2; ++e) { const int x = r + 8 * h, y = 2 * c + 8 * e; A[2 * e + h] = hpack(dct(x, y), dct(x, y + 1)); At[2 * e + h] = hpack(dct(y, x), dct(y + 1, x)); }
  float o[2][4][NQ][4], ds[NQ][2];
#pragma unroll
  for (int j = 0; j < NQ; ++j) { ds[j][0] = ds[j][1] = 0;
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
      for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[g][e][j][i] = 0; }
  u16 (&T)[2][NQ * 8][16] = tr[warp];
#pragma unroll 1
  for (int b = b1 - 1 - warp; b >= b0; b -= 16) {                // 新しいブロックから
    float mq[NQ][2];                                             // q・平均
    {
      const u32 m = *(const u32*)(a.kmean + ((i64)head * a.nb64 + b) * 128 + lane * 4); const float s = h2f(a.kms[(i64)head * a.nb64 + b]);
      const float x[4] = {(float)(s8)m * s, (float)(s8)(m >> 8) * s, (float)(s8)(m >> 16) * s, (float)((int)m >> 24) * s};
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 y = *(const float4*)&qn[j * 8 + i][lane * 4]; v[i] = x[0] * y.x + x[1] * y.y + x[2] * y.z + x[3] * y.w; }
        // 8 本の和を、レーンの組 c が 2 c, 2 c + 1 を持つ形に集める
#pragma unroll
        for (int i = 0; i < 4; ++i) { const bool hi = lane & 2; const float p = hi ? v[i + 4] : v[i], z = hi ? v[i] : v[i + 4]; v[i] = p + xs(z, 2); }
#pragma unroll
        for (int i = 0; i < 2; ++i) { const bool hi = lane & 1; const float p = hi ? v[i + 2] : v[i], z = hi ? v[i] : v[i + 2]; v[i] = p + xs(z, 1); }
#pragma unroll
        for (int i = 0; i < 2; ++i) { v[i] += xs(v[i], 4); v[i] += xs(v[i], 8); v[i] += xs(v[i], 16); mq[j][i] = v[i]; }
      }
    }
#pragma unroll 1
    for (int k = 3; k >= 0; --k) {
      const i64 rec = (i64)head * a.nb16 + b * 4 + k; const int tp = 64 + 64 * b + 16 * k;
      const uint4 x0 = *(const uint4*)(a.k0 + rec * 512 + lane * 16); const uint2 x1 = *(const uint2*)(a.k1 + rec * 256 + lane * 8);
      const u32 s0 = *(const u32*)(a.ks + rec * 32 + r * 2), s1 = *(const u32*)(a.ks + rec * 32 + r * 2 + 16);
      const u32 X0[4] = {x0.x, x0.y, x0.z, x0.w}; float d[2][NQ][4];
#pragma unroll
      for (int j = 0; j < NQ; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[0][j][i] = d[1][j][i] = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const u32 w = X0[e], z = (e < 2 ? x1.x : x1.y) >> (16 * (e & 1));
        const u32 p0 = L4[w & 255], p1 = L4[(w >> 8) & 255], p2 = L4[(w >> 16) & 255], p3 = L4[w >> 24], y0 = L2[z & 15], y1 = L2[(z >> 4) & 15], y2 = L2[(z >> 8) & 15], y3 = L2[(z >> 12) & 15];
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
          const u32* B = (const u32*)&qh[j * 8 + r][e * 16]; mma_h(d[0][j], p0, p1, p2, p3, B[c], B[c + 4]);
          const u32* B1 = (const u32*)&qh[j * 8 + r][64 + e * 16]; mma_h(d[1][j], y0, y1, y2, y3, B1[c], B1[c + 4]);
        }
      }
      // 倍率を掛け、2 個の f16 (上位と残り) にして時間方向の逆変換へ
#pragma unroll
      for (int j = 0; j < NQ; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u32 s = i >> 1 ? s1 : s0; const float f = h2f(s) * d[0][j][i] + h2f(s >> 16) * d[1][j][i]; const u32 h = hpack(f, 0.f) & 0xffff;
          const int q_ = j * 8 + 2 * c + (i & 1), fr = r + 8 * (i >> 1); T[0][q_][fr] = (u16)h; T[1][q_][fr] = (u16)hpack(f - h2f(h), 0.f);
        }
      __syncwarp();
      const bool near = pos + S - 1 - (tp + 15) < 1024; float p[NQ][4], mx[NQ][2];
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        p[j][0] = p[j][1] = p[j][2] = p[j][3] = 0;
#pragma unroll
        for (int e = 0; e < 2; ++e) { const u32* B = (const u32*)&T[e][j * 8 + r][0]; mma_h(p[j], A[0], A[1], A[2], A[3], B[c], B[c + 4]); }
      }
      if (near)
#pragma unroll 1
        for (int n = 0; n < S; ++n) {
          float g[4] = {0, 0, 0, 0}; u32 t[2][2];
#pragma unroll
          for (int h = 0; h < 2; ++h) { const int D = pos + n - (tp + r + 8 * h); float4 z = {0, 0, 0, 0}; if ((u32)D < 1024u) z = *(const float4*)(a.rel + D * 16 + c * 4); t[h][0] = hpack(z.x, z.y); t[h][1] = hpack(z.z, z.w); }
          const u32* B = (const u32*)&rs[n * 3 + (r < 3 ? r : 0)][c * 4]; mma_h(g, t[0][0], t[1][0], t[0][1], t[1][1], B[0], B[1]);
          // g の列 m (0-2) をクエリー 3 n + m の持ち主のレーンへ渡す
#pragma unroll
          for (int j = 0; j < NQ; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int m = j * 8 + 2 * c + i - 3 * n; const int src = m >= 0 && m < 3 ? (lane & ~3) + (m >> 1) : lane;
              const float u0 = __shfl_sync(ALL, g[0], src), u1 = __shfl_sync(ALL, g[1], src), v0 = __shfl_sync(ALL, g[2], src), v1 = __shfl_sync(ALL, g[3], src);
              if (m >= 0 && m < 3) { p[j][i] += m & 1 ? u1 : u0; p[j][2 + i] += m & 1 ? v1 : v0; }
            }
        }
      bool need = false;
#pragma unroll
      for (int j = 0; j < NQ; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int m = j * 8 + 2 * c + i; const float bias = mq[j][i] - sk[m]; float s = 0, t = 0;
#pragma unroll
          for (int h = 0; h < 2; ++h) { float& z = p[j][2 * h + i]; z = m < nq ? __expf(fminf(z + bias, 80.f)) : 0.f; s += z; t = fmaxf(t, z); }
#pragma unroll
          for (int x = 4; x < 32; x <<= 1) { s += xs(s, x); t = fmaxf(t, xs(t, x)); }
          ds[j][i] += s; mx[j][i] = fmaxf(t, 1e-30f); need |= s > a.eps * (1.f + ds[j][i]);
        }
      if (!__any_sync(ALL, need)) continue;
      const uint4 z0 = *(const uint4*)(a.v0 + rec * 512 + lane * 16); const u8* R1 = a.v1 + rec * 288; const uint2 z1 = *(const uint2*)(R1 + lane * 8); const u32 z2 = c == 0 ? *(const u32*)(R1 + 256 + r * 4) : 0;
      const u32 v0 = *(const u32*)(a.vs + rec * 32 + r * 2), v1 = *(const u32*)(a.vs + rec * 32 + r * 2 + 16);
#pragma unroll
      for (int j = 0; j < NQ; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) T[0][j * 8 + 2 * c + (i & 1)][r + 8 * (i >> 1)] = (u16)hpack(p[j][i] * rcpa(mx[j][i & 1]), 0.f);
      __syncwarp(); float W[NQ][4];
#pragma unroll
      for (int j = 0; j < NQ; ++j) { W[j][0] = W[j][1] = W[j][2] = W[j][3] = 0; const u32* B = (const u32*)&T[0][j * 8 + r][0]; mma_h(W[j], At[0], At[1], At[2], At[3], B[c], B[c + 4]); }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < NQ; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) { const u32 s = i >> 1 ? v1 : v0, u = hpack(W[j][i] * h2f(s), W[j][i] * h2f(s >> 16)); const int q_ = j * 8 + 2 * c + (i & 1), fr = r + 8 * (i >> 1); T[0][q_][fr] = (u16)u; T[1][q_][fr] = (u16)(u >> 16); }
      __syncwarp();
      const u32 Z0[4] = {z0.x, z0.y, z0.z, z0.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {                              // 次元 16 個ずつ (m = 2 e, 2 e + 1)
        const u32 w = Z0[e], a0 = L4[w & 255], a1 = L4[(w >> 8) & 255], a2 = L4[(w >> 16) & 255], a3 = L4[w >> 24]; u32 g0, g1, g2, g3;
        if (c == 0) { const u32 y = (e < 2 ? z1.x : z1.y) >> (16 * (e & 1)), n = z2 >> (8 * e); g0 = L4[y & 255]; g1 = L4[(y >> 8) & 255]; g2 = L2[n & 15]; g3 = L2[(n >> 4) & 15]; }
        else { const u32 y = (e < 2 ? z1.x : z1.y) >> (16 * (e & 1)); g0 = L2[y & 15]; g1 = L2[(y >> 4) & 15]; g2 = L2[(y >> 8) & 15]; g3 = L2[(y >> 12) & 15]; }
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
          float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0}; const u32 *B0 = (const u32*)&T[0][j * 8 + r][0], *B1 = (const u32*)&T[1][j * 8 + r][0];
          mma_h(t0, a0, a1, a2, a3, B0[c], B0[c + 4]); mma_h(t1, g0, g1, g2, g3, B1[c], B1[c + 4]);
#pragma unroll
          for (int i = 0; i < 4; ++i) { o[0][e][j][i] += mx[j][i & 1] * t0[i]; o[1][e][j][i] += mx[j][i & 1] * t1[i]; }
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();                                               // 出力の和は、使い終わった tr の場所に置く
  float (*ov)[2][64] = (float (*)[2][64])tr;
#pragma unroll 1
  for (int i = tid; i < NQ * 8 * 32; i += 512) ((float4*)ov)[i] = make_float4(0, 0, 0, 0);
  __syncthreads();
#pragma unroll 1
  for (int w = 0; w < 16; ++w) {                                 // ワープの順に足す (毎回同じ値にするため)
    if (w == warp) {
#pragma unroll
  for (int j = 0; j < NQ; ++j)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (r == 0) dn[j * 8 + 2 * c + i] += ds[j][i];
#pragma unroll
      for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) { ov[j * 8 + 2 * c + i][g][e * 16 + r] += o[g][e][j][i]; ov[j * 8 + 2 * c + i][g][e * 16 + 8 + r] += o[g][e][j][2 + i]; }
    }
    }
    __syncthreads();
  }
#pragma unroll 1
  for (int w = warp; w < nq * 2; w += 16) {
    const int j = w >> 1, g = w & 1; float x[2] = {ov[j][g][lane * 2], ov[j][g][lane * 2 + 1]}; had64(x, lane); float* A_ = acc + (j / 3) * 3072 + (head * 3 + j % 3) * 128;
#pragma unroll
    for (int e = 0; e < 2; ++e) { const int i = lane * 2 + e; A_[a.vperm[head * 128 + g * 64 + i]] = x[e] * sgn8(g, a.seed_v, head, i); }
  }
  if (tid < nq) den[(tid / 3) * 24 + head * 3 + tid % 3] = dn[tid];
}
#endif
