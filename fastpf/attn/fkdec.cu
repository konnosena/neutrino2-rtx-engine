// SPDX-License-Identifier: Apache-2.0
// fkv5 の封印済みブロック (64 トークン) を、gattn.cu の INT8 タイルへ直接戻す。BF16 の全展開は作らない。
// 形式は fermion-research (Apache-2.0) の k_fkv5_read_sealed_n2<1> (kv_quant=2、3.48b) の動作から読み、numpy で照合した:
//   1 レコード = 16 トークン x 128 次元。係数 = 時間 DCT-16 x 次元 Hadamard-64 (符号つき)、2 群 x 64。
//   K: 群 0 = 4 ビット 512 B、群 1 = 2 ビット 256 B。V: 群 0 = 4 ビット 512 B、群 1 = 周波数 0,1 が 4 ビット、ほかは 2 ビットで 288 B。
//   倍率は half [16 周波数][2 群]。K はさらに次元ごとの標準偏差と、64 トークンごとの平均 (int8 x half) を持つ。
//   レコード r はトークン 64 + 16 r から。
#include "gattn_common.cuh"
struct Fk {
    const u8 *k0, *k1; const u16* ks;           // [head][nb16] x 512 B / 256 B / half[16][2]
    const u8 *v0, *v1; const u16* vs;           // 512 B / 288 B / half[16][2]
    const u8 *kperm, *vperm;                    // [head][64] / [128]
    const float* kstd;                          // [head][64]
    const signed char* kmean; const u16* kms;   // [head][nb64][128] / [nb64] half
    const float* bal;                           // [2][8][128] K と V の次元ごとの倍率の逆数
    Tile* dst;
    int nb64, nb16, seed_k, seed_v, stride, tile0, t_first, pad;
};
__constant__ u16 LM4[16] = {0xc15b, 0xc011, 0xbe5c, 0xbcef, 0xbb65, 0xb925, 0xb611, 0xb002, 0x3002, 0x3611, 0x3925, 0x3b65, 0x3cef, 0x3e5c, 0x4011, 0x415b};
__constant__ u16 LM2[4] = {0xbe05, 0xb73c, 0x373c, 0x3e05};
DI float h2f(u32 h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((u16)h)); return r; }
DI u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DI u32 hsub2(u32 a, u32 b) { return hadd2(a, b ^ 0x80008000u); }

extern "C" __global__ __launch_bounds__(512, 2) void fkdec(const Fk A) {
    __shared__ __align__(16) signed char code[2][64][128];
    __shared__ float mx[2][64][2], sc[2][64], mul[2][2][64], mean[128];
    __shared__ u8 dimof[2][2][64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, a = lane & 3, c = lane >> 2;
    const int t = A.t_first + blockIdx.x, head = blockIdx.y; 
    if (tid < 256) {                            // 表: 次元の並びと、符号 x 標準偏差 / 8
        const int kv = tid >> 7, g = (tid >> 6) & 1, j = tid & 63;
        const u32 seed = kv ? A.seed_v : A.seed_k;
        u32 h = ((g * 0x83u + seed) * 0x9E3779B1u) ^ ((g * 16u + head * 32u + (j >> 2)) * 0x85EBCA77u);
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
        float s = (h >> (j & 3)) & 1 ? -0.125f : 0.125f; int d;
        if (kv) d = A.vperm[head * 128 + g * 64 + j];
        else { const int p = A.kperm[head * 64 + g * 32 + (j & 31)]; d = p + (j & 32) * 2; s *= A.kstd[head * 64 + p]; }
        mul[kv][g][j] = s * A.bal[(kv * 8 + head) * 128 + d]; dimof[kv][g][j] = d;
    } else if (tid < 384) {
        const i64 b = i64(head) * A.nb64 + t - 1;
        mean[tid - 256] = float(A.kmean[b * 128 + (tid - 256)]) * h2f(A.kms[b]) * A.bal[head * 128 + tid - 256];
    }
    __syncthreads();
    const int g = warp & 1, kv = (warp >> 1) & 1, blk = warp >> 2; const i64 rec = i64(head) * A.nb16 + (t - 1) * 4 + blk;
    // 係数 (half 2 個組): w[m][0] = 周波数 2a, 2a+1、w[m][1] = 2a+8, 2a+9。次元の番号は c + 8m
    u32 w[8][2];
    const int odd = c & 1;
    uint4 x = make_uint4(0, 0, 0, 0), y = x; u32 e = 0;
    if (kv) {
        if (g == 0) x = *reinterpret_cast<const uint4*>(A.v0 + rec * 512 + lane * 16);
        else {
            const u8* r = A.v1 + rec * 288; const uint2 q = *reinterpret_cast<const uint2*>(r + lane * 8); x.x = q.x; x.y = q.y;
            if (a == 0) e = *reinterpret_cast<const u32*>(r + 256 + c * 4);
        }
    } else if (g == 0) {
        const uint4* r = reinterpret_cast<const uint4*>(A.k0 + rec * 512) + a * 8 + (c >> 1); x = r[0]; y = r[4];
    } else {
        const uint2* r = reinterpret_cast<const uint2*>(A.k1 + rec * 256) + a * 8 + (c >> 1); const uint2 q = r[0], z = r[4]; x.x = q.x; x.y = q.y; y.x = z.x; y.y = z.y;
    }
    const u32 X[4] = {x.x, x.y, x.z, x.w}, Y[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int m = 0; m < 8; m++) {
        u32 i0, i1, i2, i3; bool four0 = g == 0, four1 = g == 0;      // 周波数 2a, 2a+1, 2a+8, 2a+9 の符号
        if (kv) {
            if (g == 0) { const u32 B = X[m >> 1] >> (8 * (m & 1)); i0 = B & 15; i1 = (B >> 4) & 15; i2 = (B >> 16) & 15; i3 = (B >> 20) & 15; }
            else if (a == 0) { const u32 B = X[m >> 2] >> (8 * (m & 3)), n = e >> (4 * m); four0 = true; i0 = B & 15; i1 = (B >> 4) & 15; i2 = n & 3; i3 = (n >> 2) & 3; }
            else { const u32 B = X[m >> 2] >> (16 * ((m >> 1) & 1) + 4 * (m & 1)); i0 = B & 3; i1 = (B >> 2) & 3; i2 = (B >> 8) & 3; i3 = (B >> 10) & 3; }
        } else if (g == 0) {
            const u32 B = X[m >> 1] >> (16 * (m & 1) + 4 * odd), C = Y[m >> 1] >> (16 * (m & 1) + 4 * odd); i0 = B & 15; i2 = (B >> 8) & 15; i1 = C & 15; i3 = (C >> 8) & 15;
        } else {
            const u32 B = X[m >> 2] >> (8 * (m & 3) + 2 * odd), C = Y[m >> 2] >> (8 * (m & 3) + 2 * odd); i0 = B & 3; i2 = (B >> 4) & 3; i1 = C & 3; i3 = (C >> 4) & 3;
        }
        const u32 v0 = four0 ? LM4[i0] : LM2[i0], v1 = four0 ? LM4[i1] : LM2[i1], v2 = four1 ? LM4[i2] : LM2[i2], v3 = four1 ? LM4[i3] : LM2[i3];
        w[m][0] = v0 | v1 << 16; w[m][1] = v2 | v3 << 16;
    }
    // Hadamard-64: m の 3 段はレジスタ内、c の 3 段は lane の交換
#pragma unroll
    for (int s = 1; s < 8; s <<= 1)
#pragma unroll
        for (int m = 0; m < 8; m++) if (!(m & s))
#pragma unroll
            for (int e = 0; e < 2; e++) { const u32 x = w[m][e], y = w[m | s][e]; w[m][e] = hadd2(x, y); w[m | s][e] = hsub2(x, y); }
#pragma unroll
    for (int s = 4; s < 32; s <<= 1) {
        const u32 neg = lane & s ? 0x80008000u : 0;
#pragma unroll
        for (int m = 0; m < 8; m++)
#pragma unroll
            for (int e = 0; e < 2; e++) w[m][e] = hadd2(__shfl_xor_sync(ALL, w[m][e], s), w[m][e] ^ neg);
    }
    // DCT の行列に周波数ごとの倍率を掛けて A にする: 行 = トークン c, c+8、列 = 周波数 2a, 2a+1, +8
    const u16* sp = (kv ? A.vs : A.ks) + rec * 32;
    float fs[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { const int f = a * 2 + (i & 1) + (i >> 1) * 8; fs[i] = h2f(sp[f * 2 + g]) * (f ? 0.35355339059327373f : 0.25f); }
    u32 am[4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { const int f = a * 2 + (i & 1) + (i >> 1) * 8; v[i] = fs[i] * cospif(float((2 * (c + 8 * h) + 1) * f) * (1.0f / 32.0f)); }
        am[h] = half2(v[0], v[1]); am[2 + h] = half2(v[2], v[3]);
    }
    float xo[8][4], top[2] = {0, 0}; int dm[8][2];
#pragma unroll
    for (int n = 0; n < 8; n++) {
        xo[n][0] = xo[n][1] = xo[n][2] = xo[n][3] = 0;
        mma_hf(xo[n], am, w[n][0], w[n][1]);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int j = n * 8 + a * 2 + i; const float s = mul[kv][g][j]; const int d = dimof[kv][g][j]; dm[n][i] = d;
            const float mu = kv ? 0.0f : mean[d];
            xo[n][i] = fmaf(xo[n][i], s, mu); xo[n][2 + i] = fmaf(xo[n][2 + i], s, mu);
            top[0] = fmaxf(top[0], fabsf(xo[n][i])); top[1] = fmaxf(top[1], fabsf(xo[n][2 + i]));
        }
    }
    top[0] = qmax(top[0]); top[1] = qmax(top[1]);
    const int key[2] = {blk * 16 + c, blk * 16 + c + 8};
    if (a == 0) { mx[kv][key[0]][g] = top[0]; mx[kv][key[1]][g] = top[1]; }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const float m = fmaxf(fmaxf(mx[kv][key[h]][0], mx[kv][key[h]][1]), 1e-20f), inv = 127.0f / m;
        if (a == 0 && g == 0) sc[kv][key[h]] = m * (1.0f / 127.0f);
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int i = 0; i < 2; i++) code[kv][key[h]][dm[n][i]] = (signed char)__float_as_uint(fmaf(xo[n][h * 2 + i], inv, MAGIC));
    }
    __syncthreads();
    emit_tile<512>(A.dst + i64(head) * A.stride + (t - A.tile0), code, sc);
}
