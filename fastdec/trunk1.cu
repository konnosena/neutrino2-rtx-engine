// SPDX-License-Identifier: Apache-2.0
// 射影と注意と MoE の間をつなぐカーネル (trunk.cu の後継)。中間値はすべて f32 で持つ。
//   pre    : 前の副層の更新に conv を掛けて h に足す → 残差ソースと混ぜる → (メッセージ無し) 正規化して回転、(有り) ゲートの入力を書く
//   part   : f16 の行列積の部分和 / g2: ゲートの後半。y = x (1 - tanh(W2 g)) + m tanh(W3 g) / rot: y を正規化して回転
//   qkv    : 射影の後処理 (q / rel の頭ごとの上限、k / v の conv と正規化)
//   ogr    : 注意の出力 x sigmoid(o_gate) を回転 (o_proj の入力)
//   top    : ルーターの上位 8 個
//   commit : 進めた n 行ぶんの状態 (conv 48 x 4、環 40 x 2) を最後にまとめて書く
// 1 トークンを複数の CTA で分ける。どの CTA も入力から同じ値を計算し、違う部分だけを書く (SM は余っていて、待ち時間は 1 個分で済む)。
//   役 0..NJ-1 = 射影の入力 j の回転、続く 4 つ = eora の B x の 8 行ずつ (回転は直交なので、回転前の x に元の B を掛けても同じ)
// 読み込みは必ず先頭でまとめて出す。書き込みが間に入ると、別名の疑いで読み込みが直列になる。状態は途中で書かないので、S 行でもそのまま使える。
// 式は prefill/trunk の mix.cu / gate.cu / kv.cu / gemm.cu と同じ (あちらは出荷の関数と照合済み)。
#include "dcommon.cuh"
constexpr int C = 2304, NW = 9;
constexpr float D = 1.f / 2304.f, KAP = 0.4472135901451111f, TEMP = 0.02083333395421505f;
template <int N, int WS = NW> DI void reduce(float (&v)[N], float* red, int warp, int lane) {
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) v[i] += xs(v[i], s);
#pragma unroll
  for (int i = 0; i < N; ++i) if (lane == i) red[warp * 32 + i] = v[i];
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < WS; ++w) t += lane < N ? red[w * 32 + lane] : 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = __shfl_sync(ALL, t, i);
  __syncthreads();                // red をすぐ次に使えるように
}
struct Rot {                      // 回転と、その書き先
  const float *sg, *Q;            // 符号 [2304]、直交行列 [9][9]
  u16* u;                         // f16 [行][LDU]。C 列目から先は B x (32 個)
  const u16* B;                   // eora の B、f16 [32][2304] (0 = 無し)
  u16* xb;                        // 回転前の x を BF16 で (0 = 書かない)
  s8* xq; float* xs;              // 回転後を INT8 と倍率で (MoE の入力。0 = 書かない)
  int ldu, pad;
};
struct RotIn { float s[8], Q[9]; };
DI void rot_load(RotIn& r, const Rot& a, int warp, int lane) {
  ld8f(r.s, a.sg + warp * 256 + lane * 8);
#pragma unroll
  for (int j = 0; j < 9; ++j) r.Q[j] = a.Q[warp * 9 + j];
}
// x (1 スレッド 8 列、288 スレッド) を回転して書く
DI void rotate(const Rot& a, const RotIn& in, float (&x)[8], int n, float (*W)[256], float* red, int warp, int lane) {
  const int c0 = lane * 8;
  if (a.xb) { const uint4 b = bpk8(x); *(uint4*)(a.xb + (i64)n * C + warp * 256 + c0) = b; if (a.xq) bld8(x, b); }   // MoE の入力は出荷と同じく BF16 に丸めてから回す
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= in.s[e];
  fwht256(x, lane); st8f(&W[warp][c0], x);
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = 0;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    float w[8]; ld8f(w, &W[j][c0]); const float f = in.Q[j] * 0.0625f;
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] += f * w[e];
  }
  *(uint4*)(a.u + (i64)n * a.ldu + warp * 256 + c0) = hpk8(x);
  if (a.xq) {
    float m = 1e-8f;
#pragma unroll
    for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(x[e]));
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) m = fmaxf(m, xs(m, d));
    if (lane == 0) red[warp] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 9; ++w) m = fmaxf(m, red[w]);
    const float inv = 127.f / m; u32 o[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e >> 2] |= (u32)(__float2int_rn(x[e] * inv) & 0xff) << (8 * (e & 3));
    *(uint2*)(a.xq + (i64)n * C + warp * 256 + c0) = make_uint2(o[0], o[1]);
    if (warp == 0 && lane == 0) a.xs[n] = m * (1.f / 127.f);
  }
}
// B x の 8 行ぶん。b は先に読んでおく
DI void b_load(uint4 (&b)[8], const u16* B, int k, int cols, int c0) {
#pragma unroll
  for (int i = 0; i < 8; ++i) b[i] = *(const uint4*)(B + (i64)(k * 8 + i) * cols + c0);
}
template <int WS> DI void b_mul(const uint4 (&b)[8], const float (&x)[8], u16* u, float* red, int warp, int lane) {
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float y[8], z = 0; hld8(y, b[i]);
#pragma unroll
    for (int e = 0; e < 8; ++e) z += y[e] * x[e];
    v[i] = z;
  }
  reduce<8, WS>(v, red, warp, lane);
  if (warp == 0)
#pragma unroll
    for (int i = 0; i < 8; ++i) if (lane == i) u[i] = (u16)hpack(v[i], 0.f);
}
// 更新に conv を掛けて h に足す。状態 [3][C] は古い順 (エンジンのスロットの並び)。t < 3 のときだけ状態を読む
struct Cv { float4 k[8]; float y[4][8]; };
DI void cv_load(Cv& v, const float* upd, const float* cw, const float* st, int t, int c0) {
#pragma unroll
  for (int e = 0; e < 8; ++e) v.k[e] = ((const float4*)cw)[c0 + e];
#pragma unroll
  for (int r = 0; r < 4; ++r) ld8f(v.y[r], t - 3 + r >= 0 ? upd + (i64)(t - 3 + r) * C + c0 : st + (t + r) * C + c0);
}
DI void cv_add(float (&h)[8], const Cv& v) {
#pragma unroll
  for (int e = 0; e < 8; ++e) h[e] += (v.k[e].x * v.y[0][e] + v.k[e].y * v.y[1][e] + v.k[e].z * v.y[2][e] + v.k[e].w * v.y[3][e] + v.y[3][e]) * KAP;
}
struct PreA {
  const float *prev, *upd, *cw, *st; float* hout;    // 更新前の h、更新 [S][C]、conv の重み [C][4]、状態 [3][C]、更新後の h (prev とは別の場所)
  const float* bs[4]; const float *q, *nw[3];        // 残差ソース、問い合わせ [NQ][C]、正規化の重み
  const float *ms[2], *mq; float* cf; u16* z;        // メッセージの元、問い合わせ [NM][C]、rms [S][3][2]、ゲートの入力 f16 [S][NM][2 C]
  Rot r[3]; int S, K;                                // K: 1 行あたりの CTA の数
};
#ifdef NB
constexpr int NS = NB + 1, NJ = NM ? NM : NQ;
extern "C" __global__ __launch_bounds__(288) void pre(const PreA a) {
  __shared__ float red[NW * 32]; __shared__ __align__(16) float W[9][256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = tid * 8, t = blockIdx.x / a.K, role = blockIdx.x % a.K, eb = role - NJ, j = eb >= 0 ? 0 : role, jq = NQ > 1 ? j : 0; const i64 o = (i64)t * C + c0;
  float s[NS][8], q[8], nw[8], mq[8], m[2][8]; float (&h)[8] = s[NB]; Cv cv; RotIn ri_; uint4 bb[8];
  // 読み込みを先に全部出す
  if (a.prev) ld8f(h, a.prev + o);
  else
#pragma unroll
    for (int e = 0; e < 8; ++e) h[e] = 0.f;
#pragma unroll
  for (int i = 0; i < NB; ++i) ld8f(s[i], a.bs[i] + o);
  if (NB) ld8f(q, a.q + jq * C + c0);
  if (NM) { ld8f(mq, a.mq + j * C + c0); ld8f(m[0], a.ms[0] + o); ld8f(m[1], a.ms[1] + o); }
  else if (a.nw[jq]) ld8f(nw, a.nw[jq] + c0);
  else
#pragma unroll
    for (int e = 0; e < 8; ++e) nw[e] = 1.f;
  if (a.upd) cv_load(cv, a.upd, a.cw, a.st, t, c0);
  if (!NM) { if (eb < 0) rot_load(ri_, a.r[jq], warp, lane); else b_load(bb, a.r[0].B, eb, C, c0); }
  if (a.upd) cv_add(h, cv);
  if (a.hout && role == 0) st8f(a.hout + o, h);
  float v[2 * NS + (NM ? 5 : 0)];
#pragma unroll
  for (int i = 0; i < NS; ++i) {
    float z = 0.f, y = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { z += s[i][e] * s[i][e]; if (NB) y += s[i][e] * q[e]; }
    v[2 * i] = z; v[2 * i + 1] = y;
  }
  if (NM) {
    float z[5] = {0, 0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 8; ++e) { z[0] += m[0][e] * m[0][e]; z[1] += m[1][e] * m[1][e]; z[2] += m[0][e] * m[1][e]; z[3] += m[0][e] * mq[e]; z[4] += m[1][e] * mq[e]; }
#pragma unroll
    for (int i = 0; i < 5; ++i) v[2 * NS + i] = z[i];
  }
  reduce(v, red, warp, lane);
  float ri[NS], p[NS], x[8], mx = -1e30f, sum = 0.f, r2[1] = {0.f};
#pragma unroll
  for (int i = 0; i < NS; ++i) { ri[i] = rsqa(v[2 * i] * D + EPS); p[i] = v[2 * i + 1] * ri[i] * TEMP; mx = fmaxf(mx, p[i]); }
#pragma unroll
  for (int i = 0; i < NS; ++i) { p[i] = __expf(p[i] - mx); sum += p[i]; }
  sum = 1.f / sum;
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = 0.f;
#pragma unroll
  for (int i = 0; i < NS; ++i) {
    const float c = p[i] * sum * ri[i];
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] += c * s[i][e];
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) r2[0] += x[e] * x[e];
  reduce(r2, red, warp, lane);
  const float g2 = r2[0] * D + EPS, r = rsqa(g2);
  if (NM) {
    const float* w = v + 2 * NS; const float r0 = rsqa(w[0] * D + EPS), r1 = rsqa(w[1] * D + EPS), cr = w[2] * D, l0 = w[3] * r0 * TEMP, l1 = w[4] * r1 * TEMP;
    const float p1 = 1.f / (1.f + __expf(l0 - l1)), ca = (1.f - p1) * r0, cb = p1 * r1, g = ca * ca * w[0] * D + cb * cb * w[1] * D + 2.f * ca * cb * cr + EPS, rm = rsqa(g);
    float y[8]; u16* z = a.z + ((i64)t * 3 + j) * 2 * C + c0;
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[e] *= r; y[e] = (ca * m[0][e] + cb * m[1][e]) * rm; }
    *(uint4*)z = hpk8(x); *(uint4*)(z + C) = hpk8(y);
    if (tid == 0) { a.cf[((i64)t * 3 + j) * 2] = g2 * r; a.cf[((i64)t * 3 + j) * 2 + 1] = g * rm; }
    return;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= r * nw[e];
  if (eb < 0) rotate(a.r[jq], ri_, x, t, W, red, warp, lane);
  else b_mul<NW>(bb, x, a.r[0].u + (i64)t * a.r[0].ldu + C + eb * 8, red, warp, lane);
}
#endif
#ifdef PLAIN
struct RotA { const float* y; const float* nw[3]; Rot r[3]; int S, J, K, pad; };   // y: f32 [S][3][C]。K = J + (B があれば 4)
extern "C" __global__ __launch_bounds__(288) void rot(const RotA a) {
  __shared__ float red[NW * 32]; __shared__ __align__(16) float W[9][256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = tid * 8, t = blockIdx.x / a.K, role = blockIdx.x % a.K, eb = role - a.J, j = eb >= 0 ? 0 : role;
  float x[8], w[8], r[1] = {0}; RotIn ri; uint4 bb[8];
  ld8f(x, a.y + ((i64)t * 3 + j) * C + c0); ld8f(w, a.nw[j] + c0);
  if (eb < 0) rot_load(ri, a.r[j], warp, lane); else b_load(bb, a.r[0].B, eb, C, c0);
#pragma unroll
  for (int e = 0; e < 8; ++e) r[0] += x[e] * x[e];
  reduce(r, red, warp, lane);
  const float f = rsqa(r[0] * D + EPS);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= w[e] * f;
  if (eb < 0) rotate(a.r[j], ri, x, t, W, red, warp, lane);
  else b_mul<NW>(bb, x, a.r[0].u + (i64)t * a.r[0].ldu + C + eb * 8, red, warp, lane);
}
// f16 の行列 [rows][cols] と f16 の入力の積を、列の塊 (384 列) ごとの部分和で書く。CTA = 64 行 x 384 列、トークン 8 本まで
struct PSeg { const u16 *w, *x; };
struct PartA { PSeg s[3]; float* out; int J, rows, cols, ldx, S; };        // x: [S][ldx]、out: [S][3][列の塊][rows]
extern "C" __global__ void part(const PartA a) {
  __shared__ __align__(16) u16 X[8][384];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, q = lane & 3;
  const int nc = a.cols / 384, nr = (a.rows + 63) / 64, b = blockIdx.x, cc = b % nc, rr = b / nc % nr, j = b / (nc * nr) % a.J, n0 = b / (nc * nr * a.J) * 8;
  const u16* x = a.s[j].x + cc * 384;
#pragma unroll 1
  for (int i = tid; i < 8 * 48; i += 128) { const int n = i / 48, c = i % 48; *(uint4*)&X[n][c * 8] = n0 + n < a.S ? *(const uint4*)(x + (i64)(n0 + n) * a.ldx + c * 8) : make_uint4(0, 0, 0, 0); }
  float d[4] = {0, 0, 0, 0}; const int row = rr * 64 + warp * 16 + r; uint4 A[3][2][4];
  if (rr * 64 + warp * 16 < a.rows) {
#pragma unroll
    for (int g = 0; g < 3; ++g)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) A[g][h][e] = *(const uint4*)(a.s[j].w + (i64)(row + 8 * h) * a.cols + cc * 384 + g * 128 + q * 32 + e * 8);
  }
  __syncthreads();
  if (rr * 64 + warp * 16 >= a.rows) return;
#pragma unroll
  for (int g = 0; g < 3; ++g)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint4 v = *(const uint4*)&X[r][g * 128 + q * 32 + e * 8]; const uint4 &p = A[g][0][e], &z = A[g][1][e];
      mma_h(d, p.x, z.x, p.y, z.y, v.x, v.y); mma_h(d, p.z, z.z, p.w, z.w, v.z, v.w);
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) { const int n = n0 + 2 * q + (i & 1); if (n < a.S) a.out[(((i64)n * 3 + j) * nc + cc) * a.rows + row + 8 * (i >> 1)] = d[i]; }
}
struct G2A { const u16 *w2[3], *w3[3]; const float* g; const u16* z; const float* cf; float* y; int J, S; };   // g: part の出力 [S][3][12][64]
extern "C" __global__ void g2(const G2A a) {                               // CTA = 64 列 (4 ワープ x 16 行)、トークン 8 本まで
  __shared__ __align__(16) u16 G[8][64];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, q = lane & 3;
  const int b = blockIdx.x, cb = b % 36, j = b / 36 % a.J, n0 = b / (36 * a.J) * 8, row = cb * 64 + warp * 16 + r;
  uint2 A[2][2][2];                                                        // [W2 / W3][行][16 列の塊 2 つ分]
  const u16* w[2] = {a.w2[j], a.w3[j]}; uint4 F[2][2];
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int h = 0; h < 2; ++h) F[k][h] = *(const uint4*)(w[k] + (row + 8 * h) * 64 + q * 16), A[k][h][0] = *(const uint2*)(w[k] + (row + 8 * h) * 64 + q * 16 + 8), A[k][h][1] = *(const uint2*)(w[k] + (row + 8 * h) * 64 + q * 16 + 12);
#pragma unroll 1
  for (int i = tid; i < 8 * 64; i += 128) {
    const int n = i >> 6, c = i & 63; float s = 0;
    if (n0 + n < a.S)
#pragma unroll
      for (int p = 0; p < 12; ++p) s += a.g[((((i64)(n0 + n)) * 3 + j) * 12 + p) * 64 + c];
    G[n][c] = (u16)hpack(s, 0.f);
  }
  __syncthreads();
  float d[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  const uint4 v0 = *(const uint4*)&G[r][q * 16], v1 = *(const uint4*)&G[r][q * 16 + 8];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    mma_h(d[k], F[k][0].x, F[k][1].x, F[k][0].y, F[k][1].y, v0.x, v0.y); mma_h(d[k], F[k][0].z, F[k][1].z, F[k][0].w, F[k][1].w, v0.z, v0.w);
    mma_h(d[k], A[k][0][0].x, A[k][1][0].x, A[k][0][0].y, A[k][1][0].y, v1.x, v1.y); mma_h(d[k], A[k][0][1].x, A[k][1][1].x, A[k][0][1].y, A[k][1][1].y, v1.z, v1.w);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int n = n0 + 2 * q + (i & 1), c = row + 8 * (i >> 1); if (n >= a.S) continue;
    const i64 o = (i64)n * 3 + j; const float x = h2f(a.z[o * 2 * C + c]) * a.cf[o * 2], m = h2f(a.z[o * 2 * C + C + c]) * a.cf[o * 2 + 1];
    a.y[o * C + c] = x * (1.f - tanha(d[0][i])) + m * tanha(d[1][i]);
  }
}
// ルーター: p = sigmoid(logits)、p + 偏り の上位 8 個、重み = 8 p / Σp
struct It1 { int e, n, tok; float w; };           // moe2.cu の Item (JM = 1) と同じ
extern "C" __global__ void top(const float* g, const float* bias, i64* idx, float* w, int S, It1* it) {   // g: [S][3][6][128]。it: 1 行のときの仕事の一覧 (0 = 書かない)
  __shared__ float K[128];
  const int tid = threadIdx.x, t = blockIdx.x; float s = 0;
#pragma unroll
  for (int p = 0; p < 6; ++p) s += g[((i64)t * 3 * 6 + p) * 128 + tid];
  s = 1.f / (1.f + __expf(-s)); K[tid] = s + bias[tid];
  __syncthreads();
  int rk = 0; const float k = K[tid];
  for (int i = 0; i < 128; ++i) rk += K[i] > k || (K[i] == k && i < tid);
  __shared__ float R[8]; __syncthreads();
  if (rk < 8) R[rk] = s;
  __syncthreads();
  if (rk < 8) { float z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) z += R[i];
    z = 8.f * s / z; idx[t * 8 + rk] = tid; w[t * 8 + rk] = z; if (it) it[rk] = {tid, 1, 0, z}; }
}
// 射影の後処理。CTA の種類 0: q (1 頭 = 16 スレッド x 8) と rel と sink、1 / 2: k / v
struct QkvA {
  const float *y, *yk[2];                       // 射影の出力 [S][LDY] (q, o_gate, -, -, rpb, sink, kwp, vwp の順) と、k / v の [S][ldk] (周回ごとに別の場所。conv の状態の元)
  const float *qs, *rs, *ls;                    // 倍率、グローバル層の log 倍率 [S]
  const float *w[2], *st[2];                    // k / v の conv
  u16 *q; float* r; u16* sk; u16* kv[2];        // q BF16 [S][3072]、rel f32 [S][384]、sink BF16 [S][24]、k / v BF16 [8][S][128]
  int S, dyn, ldk, ldy;
};
constexpr int OQ = 0, OG = 3072, OR = 8192, OS = 8576, OW = 8600;   // OW: kwp 32、vwp 32
extern "C" __global__ __launch_bounds__(512) void qkv(const QkvA a) {
  const int tid = threadIdx.x, lane = tid & 31, t = blockIdx.x / 3, kd = blockIdx.x % 3; const u32 mask = lane & 16 ? 0xffff0000u : 0xffffu; const float* y0 = a.y + (i64)t * a.ldy;
  if (kd == 0) {
    float y[8], s[8], n = 0; const bool rel = tid >= 384; const int c = rel ? (tid - 384) * 8 : tid * 8;
    if (tid >= 432) { if (tid < 456) a.sk[(i64)t * 24 + tid - 432] = (u16)(pack2(y0[OS + tid - 432], 0.f) & 0xffff); return; }
    ld8f(y, y0 + (rel ? OR : OQ) + c); ld8f(s, (rel ? a.rs : a.qs) + c); const float ls = a.ls ? a.ls[t] : 1.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= s[e]; n += y[e] * y[e]; }
    n += __shfl_xor_sync(mask, n, 1);
    if (!rel)
#pragma unroll
      for (int d = 2; d < 16; d <<= 1) n += __shfl_xor_sync(mask, n, d);
    const float f = fminf(1.f, (rel ? 8.f : 22.627416997969522f) / (sqrtf(n) + 1e-6f)) * ls;
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] *= f;
    if (rel) st8f(a.r + (i64)t * 384 + c, y); else *(uint4*)(a.q + (i64)t * 3072 + c) = bpk8(y);
    return;
  }
  if (tid >= 128) return;
  const int iv = kd - 1, c0 = tid * 8, hd = c0 >> 7; const float kap = a.dyn ? 0.3333333432674408f : KAP;
  float v[4][8], w[4][8], y[8], n = 0, dw[4] = {0, 0, 0, 0};
#pragma unroll
  for (int r = 0; r < 4; ++r) ld8f(v[r], t - 3 + r >= 0 ? a.yk[iv] + (i64)(t - 3 + r) * a.ldk + c0 : a.st[iv] + (t + r) * 1024 + c0);
  if (a.dyn) {
    const float4 p = *(const float4*)(y0 + OW + iv * 32 + hd * 4); dw[3] = p.x; dw[2] = p.y; dw[1] = p.z; dw[0] = p.w;
#pragma unroll
    for (int j = 0; j < 4; ++j) ld8f(w[3 - j], a.w[iv] + j * 1024 + c0);
  } else
#pragma unroll
    for (int e = 0; e < 8; ++e) { const float4 f = ((const float4*)a.w[iv])[c0 + e]; w[0][e] = f.x; w[1][e] = f.y; w[2][e] = f.z; w[3][e] = f.w; }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    y[e] = ((w[0][e] + dw[0]) * v[0][e] + (w[1][e] + dw[1]) * v[1][e] + (w[2][e] + dw[2]) * v[2][e] + (w[3][e] + dw[3]) * v[3][e] + v[3][e]) * kap;
    n += y[e] * y[e];
  }
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) n += __shfl_xor_sync(mask, n, d);
  const float f = iv ? rsqa(n * (1.f / 128.f) + 1e-6f) : fminf(1.f, 22.627416610717773f / (sqrtf(n) + 1e-6f));
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] *= f;
  *(uint4*)(a.kv[iv] + ((i64)hd * a.S + t) * 128 + (c0 & 127)) = bpk8(y);
}
// 注意の部分和 → 正規化 → sigmoid(gate) → 1024 点 x 3 の回転 → f16 [S][LDU]。役 0 = 回転、1-4 = B x
struct OgrA { const float *acc, *den, *y, *sg, *Q; const u16* B; u16* u; int ldy, np, S, K; };   // np 個の部分和 acc [np][S][3072] / (1 + den [np][S][24])
extern "C" __global__ __launch_bounds__(384) void ogr(const OgrA a) {
  __shared__ __align__(16) float W[12][256]; __shared__ float red[12 * 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.x / a.K, role = blockIdx.x % a.K, c0 = tid * 8, cl = lane * 8, k = warp >> 2, qq = warp & 3;
  float x[8], g[8], s[8], Q[3], n = 1.f; uint4 bb[8];
  ld8f(g, a.y + (i64)t * a.ldy + OG + c0);
  if (role) b_load(bb, a.B, role - 1, 3072, c0);
  else { ld8f(s, a.sg + c0);
#pragma unroll
    for (int j = 0; j < 3; ++j) Q[j] = a.Q[k * 3 + j]; }
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = 0;
#pragma unroll 4
  for (int p = 0; p < a.np; ++p) { float z[8]; ld8f(z, a.acc + ((i64)p * a.S + t) * 3072 + c0); n += a.den[(p * a.S + t) * 24 + (c0 >> 7)];
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] += z[e]; }
  n = 1.f / n;
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= n * (0.5f + 0.5f * tanha(0.5f * g[e]));
  u16* u = a.u + (i64)t * LDU;
  if (role) { b_mul<12>(bb, x, u + 3072 + (role - 1) * 8, red, warp, lane); return; }
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= s[e];
  fwht256(x, lane); st8f(&W[warp][cl], x);
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = 0;
#pragma unroll
  for (int w = 0; w < 12; ++w) {
    float v[8]; ld8f(v, &W[w][cl]); const float q = Q[w >> 2] * 0.03125f, f = (((w & qq) & 1) ^ (((w & qq) >> 1) & 1)) ? -q : q;
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] += f * v[e];
  }
  *(uint4*)(u + c0) = hpk8(x);
}
// conv だけ掛けて h を確定する (周の終わり)
extern "C" __global__ __launch_bounds__(288) void conv(const PreA a) {
  const int c0 = threadIdx.x * 8, t = blockIdx.x; const i64 o = (i64)t * C + c0; float h[8]; Cv v;
  ld8f(h, a.prev + o); cv_load(v, a.upd, a.cw, a.st, t, c0); cv_add(h, v); st8f(a.hout + o, h);
}
// 状態をまとめて進める。pn = {位置, 進める行数 n}。conv: 新しい状態 = [古い状態 3 行, 更新 n 行] の最後の 3 行。環: 行 r を (位置 + r) % 1024 へ
struct CvI { const float* src; float* st; int cols, lds; };
struct RgI { const u16* k; u16* r; i64 n; };                       // n = 環の行数 (1024 か 2048)
extern "C" __global__ __launch_bounds__(288) void commit(const CvI* ci, const RgI* rg, const int* pn, int nc, int S) {
  const int tid = threadIdx.x, b = blockIdx.x, pos = pn[0], n = pn[1]; if (n <= 0) return;
  if (b < nc) {
    const CvI i = ci[b]; const int c0 = tid * 8; if (c0 >= i.cols) return; float v[3][8];
#pragma unroll
    for (int j = 0; j < 3; ++j) { const int r = n - 3 + j; ld8f(v[j], r >= 0 ? i.src + (i64)r * i.lds + c0 : i.st + (i64)(3 + r) * i.cols + c0); }
#pragma unroll
    for (int j = 0; j < 3; ++j) st8f(i.st + j * i.cols + c0, v[j]);
    return;
  }
  const RgI i = rg[b - nc];
  for (int x = tid; x < 128 * n; x += blockDim.x) { const int hd = x & 7, c = (x >> 3) & 15, r = x >> 7; *(uint4*)(i.r + ((i64)hd * i.n + ((pos + r) & (int)(i.n - 1))) * 128 + c * 8) = *(const uint4*)(i.k + ((i64)hd * S + r) * 128 + c * 8); }
}
// 埋め込み (BF16、固定 RAM) → RMS 正規化 x 重み → h
extern "C" __global__ void emb(const int* tok, const u16* E, const float* nw, float* h, u64* best, int S) {
  __shared__ float red[NW * 32];
  const int tid = threadIdx.x, t = blockIdx.x, c0 = tid * 8; float x[8], w[8], r[1] = {0};
  if (tid == 0) best[t] = 0;                                 // lm_head の最大値の入れ物
  bld8(x, *(const uint4*)(E + (i64)tok[t] * C + c0)); ld8f(w, nw + c0);
#pragma unroll
  for (int e = 0; e < 8; ++e) r[0] += x[e] * x[e];
  reduce(r, red, tid >> 5, tid & 31);
  const float f = rsqa(r[0] * D + EPS);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= w[e] * f;
  st8f(h + (i64)t * C + c0, x);
}
// f32 -> f32 (BF16 で受け取る標準の MoE の出力を f32 へ)
extern "C" __global__ void b2f(const u16* x, float* y, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i * 8 < n; i += gridDim.x * blockDim.x) { float v[8]; bld8(v, ((const uint4*)x)[i]); st8f(y + i * 8, v); }
}
#endif
