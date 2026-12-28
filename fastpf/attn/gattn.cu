// SPDX-License-Identifier: Apache-2.0
// Neutrino-2 プリフィル用の注意カーネル (sm_120)。
// QK は INT8 x INT8、PV は UINT8 x INT8 の MMA。K/V は 64 トークンごとの「タイル」に、MMA の断片の並びのまま置く。
// 相対位置バイアスを「距離の行列との積 → 行ごとにずらす」で求める。
#include "gattn_common.cuh"
struct Args {
    const u16* q;          // [S, 24, 128] BF16
    const float* rs;       // [S, 24, 16]
    const float* rel;      // [1024, 16] 距離ごとの表
    const u16* sink;       // [S, 24] BF16
    const Tile* kv;        // [8][stride]
    u16* out;              // [S, 24, 128] BF16
    float* sums;           // [S, 24] 途中の分母 (分割するときだけ使う)
    u32* stat;             // PV を省いた数の記録 (0 なら無し)
    const float* bal;      // [4][8][128] 次元ごとの倍率: K に掛ける、V に掛ける、Q に掛ける、出力に掛ける
    int stride, tile0;     // kv の head 間の刻み (タイル数)、kv[..][0] の絶対タイル番号
    int S, q0;             // 問い合わせの数と先頭の位置
    int t_lo, t_hi;        // 処理するタイルの範囲 [t_lo, t_hi) (絶対番号)
    int k_lo, window;      // 有効な最初のキー、窓 (0 = 全体)
    int first, last;       // 最初 / 最後の分割か
    float scale, eps;      // 1/sqrt(128)、PV を省くしきい値
};
constexpr int WARPS = 12, THREADS = WARPS * 32;

extern "C" __global__ __launch_bounds__(384, 1) void gattn(const Args A) {
    extern __shared__ __align__(16) char smem_[];
    Tile* sm = reinterpret_cast<Tile*>(smem_);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, l4 = lane & 3;
    const int kvh = blockIdx.y, head = kvh * 3 + (warp >> 2);
    const int qtile = A.q0 / 64 + blockIdx.x, p0 = qtile * 64 + (warp & 3) * 16;   // この warp の先頭の位置
    const int pos[2] = {p0 + r, p0 + r + 8};
    const bool live[2] = {pos[0] >= A.q0 && pos[0] < A.q0 + A.S, pos[1] >= A.q0 && pos[1] < A.q0 + A.S};
    const i64 row[2] = {live[0] ? i64(pos[0] - A.q0) * 24 + head : 0, live[1] ? i64(pos[1] - A.q0) * 24 + head : 0};

    const int thi = min(A.t_hi - 1, qtile);
    const int tlo = A.window ? max(A.t_lo, (qtile * 64 - A.window + 1) >> 6) : A.t_lo;   // 窓の外のタイルは読まない
    const Tile* src = A.kv + i64(kvh) * A.stride - A.tile0;
    auto stage = [&](Tile* d, int t) {
        const uint4* s = reinterpret_cast<const uint4*>(src + t); uint4* o = reinterpret_cast<uint4*>(d);
#pragma unroll
        for (int i = tid; i < int(sizeof(Tile) / 16); i += THREADS) cp16(o + i, s + i);
        cp_commit();
    };
    if (thi >= tlo) stage(sm, thi);

    // Q を行ごとの倍率つきの INT8 にする
    u32 qa[4][4]; float sq[2]; float4 qb[4][2];
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
        for (int e = 0; e < 2; e++) qb[d][e] = *reinterpret_cast<const float4*>(A.bal + (16 + kvh) * 128 + d * 32 + e * 16 + l4 * 4);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float x[4][2][4], m = 0;
        const u16* qp = A.q + row[h] * 128;
#pragma unroll
        for (int d = 0; d < 4; d++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                uint2 w = *reinterpret_cast<const uint2*>(qp + d * 32 + e * 16 + l4 * 4);
                x[d][e][0] = bf(w.x) * qb[d][e].x; x[d][e][1] = __uint_as_float(w.x & 0xffff0000u) * qb[d][e].y;
                x[d][e][2] = bf(w.y) * qb[d][e].z; x[d][e][3] = __uint_as_float(w.y & 0xffff0000u) * qb[d][e].w;
#pragma unroll
                for (int i = 0; i < 4; i++) m = fmaxf(m, fabsf(x[d][e][i]));
            }
        m = fmaxf(qmax(m), 1e-20f);
        const float inv = 127.0f / m; sq[h] = m * (1.0f / 127.0f) * A.scale * LOG2E;
#pragma unroll
        for (int d = 0; d < 4; d++)
#pragma unroll
            for (int e = 0; e < 2; e++)
                qa[d][e * 2 + h] = pack4(fmaf(x[d][e][0], inv, MAGIC), fmaf(x[d][e][1], inv, MAGIC),
                                         fmaf(x[d][e][2], inv, MAGIC), fmaf(x[d][e][3], inv, MAGIC));
    }
    u32 ra[4];
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float2 w = *reinterpret_cast<const float2*>(A.rs + row[h] * 16 + e * 8 + l4 * 2);
            ra[e * 2 + h] = half2(w.x, w.y);
        }
    float out[16][4], sum[2] = {0, 0}, esink[2];
#pragma unroll
    for (int h = 0; h < 2; h++) esink[h] = ex2(bf(A.sink[row[h]]) * LOG2E);
    if (A.first) {
#pragma unroll
        for (int n = 0; n < 16; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) out[n][i] = 0;
    } else {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            sum[h] = A.sums[row[h]];
#pragma unroll
            for (int n = 0; n < 16; n++) {
                const u32 w = *reinterpret_cast<const u32*>(A.out + row[h] * 128 + n * 8 + l4 * 2);
                out[n][h * 2] = bf(w) * sum[h]; out[n][h * 2 + 1] = __uint_as_float(w & 0xffff0000u) * sum[h];
            }
        }
    }
    u32 skipped = 0;
    int cur = 0;
    for (int t = thi; t >= tlo; t--) {
        cp_wait<0>();
        __syncthreads();                       // 前のタイルを全員が読み終えてから、その場所へ次を読み込む
        if (t > tlo) stage(sm + (cur ^ 1), t - 1);
        const Tile& T = sm[cur];
        // --- QK
        int c[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[n][i] = 0;
#pragma unroll
        for (int d = 0; d < 4; d++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint4 b = T.k[d][n][lane];
                mma_ss(c[n * 2], qa[d], b.x, b.y);
                mma_ss(c[n * 2 + 1], qa[d], b.z, b.w);
            }
        // --- スコア → 確率。値の範囲は 2^±90 程度に収まるので、最大値を引く操作は要らない
        float p[8][4];
        const int ka = t * 64;
        const bool near = p0 - (ka + 63) < 1024 || ka < A.k_lo || A.window;
        float bias[8][4];
        if (near) {
            // m 列目 = 距離 (p0 - ka + 16 - m) の表。行 i、キー c の値は m = c + 16 - i にある
            float a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0};
            const int o = 8 - r;
            const bool odd = o & 1;
            const int s0 = ((l4 * 2 + o) & 7) >> 1, s1 = ((l4 * 2 + 1 + o) & 7) >> 1;
            auto proj = [&](float (&x)[4], int m) {
                const int D = p0 - ka + 16 - m * 8 - r;
                u32 b0 = 0, b1 = 0;
                if (u32(D) < 1024u) {
                    const float2 u = *reinterpret_cast<const float2*>(A.rel + D * 16 + l4 * 2);
                    const float2 w = *reinterpret_cast<const float2*>(A.rel + D * 16 + 8 + l4 * 2);
                    b0 = half2(u.x, u.y); b1 = half2(w.x, w.y);
                }
                x[0] = x[1] = x[2] = x[3] = 0;
                mma_hf(x, ra, b0, b1);
            };
            auto shear = [&](float lo0, float lo1, float hi0, float hi1, float& y0, float& y1) {
                const float x = l4 * 2 < o ? hi0 : lo0, y = l4 * 2 + 1 < o ? hi1 : lo1;
                y0 = __shfl_sync(ALL, odd ? y : x, s0, 4);
                y1 = __shfl_sync(ALL, odd ? x : y, s1, 4);
            };
            proj(a, 0); proj(b, 1);
#pragma unroll
            for (int n = 0; n < 8; n++) {
                float d[4]; proj(d, n + 2);
                shear(b[0], b[1], d[0], d[1], bias[n][0], bias[n][1]);
                shear(a[2], a[3], b[2], b[3], bias[n][2], bias[n][3]);
#pragma unroll
                for (int i = 0; i < 4; i++) { a[i] = b[i]; b[i] = d[i]; }
            }
            const int win = A.window ? A.window : 0x7fffffff;
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const float2 sk = *reinterpret_cast<const float2*>(T.sk + n * 8 + l4 * 2);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int kp = ka + n * 8 + l4 * 2 + (i & 1), dist = pos[i >> 1] - kp;
                    const float s = fmaf(float(c[n][i]) * (i & 1 ? sk.y : sk.x), sq[i >> 1], bias[n][i] * LOG2E);
                    p[n][i] = (dist >= 0 && dist < win && kp >= A.k_lo) ? ex2(s) : 0.0f;
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const float2 sk = *reinterpret_cast<const float2*>(T.sk + n * 8 + l4 * 2);
                const float s0 = sk.x, s1 = sk.y;
                p[n][0] = ex2(float(c[n][0]) * (s0 * sq[0])); p[n][1] = ex2(float(c[n][1]) * (s1 * sq[0]));
                p[n][2] = ex2(float(c[n][2]) * (s0 * sq[1])); p[n][3] = ex2(float(c[n][3]) * (s1 * sq[1]));
            }
        }
        float mass[2] = {0, 0}, top[2] = {0, 0};
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const float2 sv = *reinterpret_cast<const float2*>(T.sv + n * 8 + l4 * 2);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                mass[h] += p[n][h * 2] + p[n][h * 2 + 1];
                p[n][h * 2] *= sv.x; p[n][h * 2 + 1] *= sv.y;
                top[h] = fmaxf(top[h], fmaxf(p[n][h * 2], p[n][h * 2 + 1]));
            }
        }
#pragma unroll
        for (int h = 0; h < 2; h++) { mass[h] = qsum(mass[h]); top[h] = qmax(top[h]); sum[h] += mass[h]; }
        const bool need = (live[0] && mass[0] > A.eps * (sum[0] + esink[0])) || (live[1] && mass[1] > A.eps * (sum[1] + esink[1]));
        if (__any_sync(ALL, need)) {
            // --- P を行ごとの倍率つき UINT8 にして PV
            u32 pa[2][4]; float ps[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float m = fmaxf(top[h], 1e-36f), inv = 255.0f / m; ps[h] = m * (1.0f / 255.0f);
#pragma unroll
                for (int b = 0; b < 2; b++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int n = b * 4 + e * 2;
                        pa[b][e * 2 + h] = pack4(fmaf(p[n][h * 2], inv, MAGIC), fmaf(p[n][h * 2 + 1], inv, MAGIC),
                                                 fmaf(p[n + 1][h * 2], inv, MAGIC), fmaf(p[n + 1][h * 2 + 1], inv, MAGIC));
                    }
            }
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const uint4 b0 = T.v[0][n][lane], b1 = T.v[1][n][lane];
                int x[4] = {0, 0, 0, 0}, y[4] = {0, 0, 0, 0};
                mma_us(x, pa[0], b0.x, b0.y); mma_us(y, pa[0], b0.z, b0.w);
                mma_us(x, pa[1], b1.x, b1.y); mma_us(y, pa[1], b1.z, b1.w);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    out[n * 2][i] = fmaf(float(x[i]), ps[i >> 1], out[n * 2][i]);
                    out[n * 2 + 1][i] = fmaf(float(y[i]), ps[i >> 1], out[n * 2 + 1][i]);
                }
            }
        } else skipped++;
        cur ^= 1;
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (!live[h]) continue;
        const float den = A.last ? sum[h] + esink[h] : sum[h], inv = den > 0 ? 1.0f / den : 0.0f;
        if (!A.last && l4 == 0) A.sums[row[h]] = sum[h];
#pragma unroll
        for (int n = 0; n < 16; n++) {
            u32 w; float a = out[n][h * 2] * inv, b = out[n][h * 2 + 1] * inv;
            if (A.last) { const float2 z = *reinterpret_cast<const float2*>(A.bal + (24 + kvh) * 128 + n * 8 + l4 * 2); a *= z.x; b *= z.y; }
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(b), "f"(a));
            *reinterpret_cast<u32*>(A.out + row[h] * 128 + n * 8 + l4 * 2) = w;
        }
    }
    if (A.stat && lane == 0) { atomicAdd(A.stat, skipped); atomicAdd(A.stat + 1, u32(max(0, thi - tlo + 1))); }
}

// 圧縮されていない K/V → タイル。位置 q0 以降は今のブロック (BF16 [8, S, 128])、それより前は過去の置き場から読む:
//   mod > 0: 長さ mod の環 (BF16)。mod = 0: fkv5 の half の置き場 (先頭 64 と、封印 nseal ブロックより後ろ)
struct Kq {
    const u16 *ck, *cv; i64 cstride; const u16 *hk, *hv; i64 hstride; const float* bal; Tile* dst;
    int mod, nseal, q0, k_lo, k_hi, stride, tile0, t_first;
};
DI float hf(u32 h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((u16)h)); return r; }
extern "C" __global__ __launch_bounds__(256) void kvq8(const Kq A) {
    __shared__ __align__(16) signed char code[2][64][128];
    __shared__ float sc[2][64];
    const int tid = threadIdx.x, t = A.t_first + blockIdx.x, kvh = blockIdx.y;
    // 1 スレッドが 8 値: 64 キー x 128 次元 x 2 = 2,048 組
#pragma unroll 1
    for (int i = tid; i < 2048; i += 256) {
        const int which = i >> 10, key = (i >> 4) & 63, d = (i & 15) * 8, pos = t * 64 + key;
        uint4 w = make_uint4(0, 0, 0, 0);
        const bool half = pos < A.q0 && !A.mod;
        if (pos >= A.k_lo && pos < A.k_hi) {
            const u16* s = pos >= A.q0 ? (which ? A.cv : A.ck) + kvh * A.cstride + i64(pos - A.q0) * 128
                                       : (which ? A.hv : A.hk) + kvh * A.hstride + i64(A.mod ? pos % A.mod : pos < 64 ? pos : pos - 64 * A.nseal) * 128;
            w = *reinterpret_cast<const uint4*>(s + d);
        }
        const u32 u[4] = {w.x, w.y, w.z, w.w}; float x[8], m = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 z = *reinterpret_cast<const float2*>(A.bal + (which * 8 + kvh) * 128 + d + j * 2);
            x[j * 2] = (half ? hf(u[j] & 0xffff) : bf(u[j])) * z.x; x[j * 2 + 1] = (half ? hf(u[j] >> 16) : __uint_as_float(u[j] & 0xffff0000u)) * z.y;
        }
#pragma unroll
        for (int j = 0; j < 8; j++) m = fmaxf(m, fabsf(x[j]));
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) m = fmaxf(m, __shfl_xor_sync(ALL, m, s));
        m = fmaxf(m, 1e-20f); const float inv = 127.0f / m;
        if ((i & 15) == 0) sc[which][key] = m * (1.0f / 127.0f);
        *reinterpret_cast<uint2*>(&code[which][key][d]) = make_uint2(
            pack4(fmaf(x[0], inv, MAGIC), fmaf(x[1], inv, MAGIC), fmaf(x[2], inv, MAGIC), fmaf(x[3], inv, MAGIC)),
            pack4(fmaf(x[4], inv, MAGIC), fmaf(x[5], inv, MAGIC), fmaf(x[6], inv, MAGIC), fmaf(x[7], inv, MAGIC)));
    }
    __syncthreads();
    emit_tile<256>(A.dst + i64(kvh) * A.stride + (t - A.tile0), code, sc);
}

// 今のブロックの最後の min(S, n) 個を環へ書く。位置 pos は環の pos % n
extern "C" __global__ void ringw(const u16* k, const u16* v, u16* rk, u16* rv, int pos0, int S, int n) {
    const int i = blockIdx.x * 128 + threadIdx.x, m = min(S, n), tok = i >> 3, d = (i & 7) * 16;   // 1 スレッド = 32 B
    if (tok >= m) return;
    const int kvh = blockIdx.y, s = S - m + tok, r = (pos0 + s) % n;
#pragma unroll
    for (int w = 0; w < 2; w++) {
        const uint4* a = reinterpret_cast<const uint4*>((w ? v : k) + (i64(kvh) * S + s) * 128 + d); uint4* b = reinterpret_cast<uint4*>((w ? rv : rk) + (i64(kvh) * n + r) * 128 + d);
        b[0] = a[0]; b[1] = a[1];
    }
}
