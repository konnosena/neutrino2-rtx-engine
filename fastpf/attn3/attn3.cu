// SPDX-License-Identifier: Apache-2.0
// Neutrino-2 プリフィル用の注意カーネル、第 3 版 (sm_120)。式、計算の順番、タイルの並びは attn の gattn.cu (窓) / gattn2.cu (全体) と同じで、
// 結果もビット単位で同じになる。計算の順番を変えるときは、結果を比べて確かめる。
// 違い: ワープどうしの待ち合わせが無い。タイルは共有メモリーに写さず、L1 キャッシュ越しに直接読む (12 ワープが同じタイルを読む)。
// ワープの進み方が自然にずれるので、ある 1 本が指数を計算している間も、ほかの 2 本が行列演算を使う。
// 相対位置バイアスを「距離の行列との積 → 行ごとにずらす」で求める。
#include "gattn_common.cuh"
struct Args {
    const u16* q;          // [S, 24, 128] BF16
    const float* rs;       // [S, 24, 16]
    const uint4* rel;      // [76][32] 距離の表を MMA の断片の並びにした物 (relfrag が作る)
    const u16* sink;       // [S, 24] BF16
    const Tile* kv;        // [8][stride]
    u16* out;              // [S, 24, 128] BF16
    float* sums;           // [S, 24] 途中の分母 (分割するときだけ使う)
    const float* bal;      // [4][8][128] 次元ごとの倍率: K に掛ける、V に掛ける、Q に掛ける、出力に掛ける
    int stride, tile0;     // kv の head 間の刻み (タイル数)、kv[..][0] の絶対タイル番号
    int S, q0;             // 問い合わせの数と先頭の位置
    int t_lo, t_hi;        // 処理するタイルの範囲 [t_lo, t_hi) (絶対番号)
    int window;            // 窓 (1,024 か、0 = 全体)
    int first, last;       // 最初 / 最後の分割か
    int nq, qb;            // 64 問い合わせのまとまりの数、ブロックの先頭のタイル番号 (問い合わせを一部の行だけにしても変えない)
    float scale;           // 1/sqrt(128)
    int nul;               // 必ず 0。先読みの値を捨てさせないための偽の依存
};
constexpr int WARPS = 12, THREADS = WARPS * 32, RT = 16;     // 1 ブロック = KV ヘッドを共有する 3 ヘッド x 64 問い合わせ。RT = 距離の表が届くタイル数
constexpr int SEC = sizeof(Tile) / 32;                       // タイルの 32 B の区画の数 (528)
#ifndef X_WIDE
#define X_WIDE 1    // 試験用: 0 = 全体の注意で、相対項を足すタイルの範囲を attn に合わせない
#endif
DI int fresh(int x) { int y; asm volatile("mov.u32 %0, %1;" : "=r"(y) : "r"(x)); return y; }   // コンパイラーに別の値と思わせる
template <int N> struct Tag { static constexpr int v = N; };
DI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI uint4 ld4(const uint4* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }

extern "C" __global__ __launch_bounds__(THREADS, 1) void attn3(const Args A) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, l4 = lane & 3;
    const int kvh = blockIdx.y, head = kvh * 3 + (warp >> 2);
    const int qtile = A.q0 / 64 + A.nq - 1 - int(blockIdx.x), p0 = qtile * 64 + (warp & 3) * 16;   // この warp の先頭の位置。仕事の多い後ろの行から始める
    auto rowof = [&](int pos) { return pos >= A.q0 && pos < A.q0 + A.S ? i64(pos - A.q0) * 24 + head : i64(-1); };      // 範囲の外の行は -1
    const int thi = min(A.t_hi - 1, qtile), tlo = A.window ? max(A.t_lo, (qtile * 64 - A.window + 1) >> 6) : A.t_lo;
    const Tile* src = A.kv + i64(kvh) * A.stride - A.tile0;

    // 先読み: 384 スレッドで手分けして、タイルの 32 B の区画を 1 回ずつ触る。読んだ値は捨てる。
    // 値を受けるレジスターは次の先読みまで生きているので 2 個だけにする (増やすとほかの値があふれて遅くなる)
    u32 junk = 0, pf0 = 0, pf1 = 0;
    auto touch = [&](int t) {
        if (t < tlo) return;
        const char* g = reinterpret_cast<const char*>(src + t) + tid * 32;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(pf0) : "l"(g));
        if (tid < SEC - THREADS) asm volatile("ld.global.u32 %0, [%1];" : "=r"(pf1) : "l"(g + THREADS * 32));
    };
    touch(thi); junk |= pf0 | pf1;

    // Q を行ごとの倍率つきの INT8 にする
    u32 qa[4][4], ra[4]; float sq[2], out[16][4], sum[2] = {0, 0};
    {
    const i64 row[2] = {max(rowof(p0 + r), i64(0)), max(rowof(p0 + r + 8), i64(0))};      // 範囲の外の行は 0 行目で計算して捨てる
    float4 qb[4][2];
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
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float2 w = *reinterpret_cast<const float2*>(A.rs + row[h] * 16 + e * 8 + l4 * 2);
            ra[e * 2 + h] = half2(w.x, w.y);
        }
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
    }

    // 相対項。rel の i 行目 = 距離 16 i - r と 16 i - 8 - r の 2 組。タイルごとに 8 列 x 8 本が要り、次の (古い) タイルの最後の 2 本は今の最初の 2 本と同じ
    const int o = 8 - r, s0 = ((l4 * 2 + o) & 7) >> 1, s1 = ((l4 * 2 + 1 + o) & 7) >> 1;
    const bool odd = o & 1;
    float ca[4], cb[4];
    auto proj = [&](float (&x)[4], float (&y)[4], int i) {
        const uint4 u = A.rel[(i + 3) * 32 + lane];
        x[0] = x[1] = x[2] = x[3] = 0; y[0] = y[1] = y[2] = y[3] = 0;
        mma_hf(x, ra, u.x, u.y); mma_hf(y, ra, u.z, u.w);
    };
    auto shear = [&](float lo0, float lo1, float hi0, float hi1, float& y0, float& y1) {
        const float x = l4 * 2 < o ? hi0 : lo0, y = l4 * 2 + 1 < o ? hi1 : lo1;
        y0 = __shfl_sync(ALL, odd ? y : x, s0, 4);
        y1 = __shfl_sync(ALL, odd ? x : y, s1, 4);
    };

    auto later = [&](const Tile* p, int z) { return reinterpret_cast<const Tile*>(reinterpret_cast<const char*>(p) + (u32(z) & u32(A.nul))); };   // p のまま。z が決まるまで使えない

    // 1 枚分。NEAR: 相対項あり。EDGE: 未来のキーか窓の外が混ざる
    auto step = [&](int t, auto NEAR, auto EDGE) {
        const Tile& T = src[t];
        junk |= pf0 | pf1; touch(t - 1);       // 2 枚以上先を読むと、レジスターがあふれて遅くなる
        int c[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[n][i] = 0;
#pragma unroll
        for (int d = 0; d < 4; d++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint4 b = ld4(&T.k[d][n][lane]);
                mma_ss(c[n * 2], qa[d], b.x, b.y);
                mma_ss(c[n * 2 + 1], qa[d], b.z, b.w);
            }
        float p[8][4], mass[2] = {0, 0}, top[2] = {0, 0};
        const int ka = t * 64;
        float a[4], b[4], na[4], nb[4], d0[4], d1[4]; const int j = (p0 - ka) >> 4;
        if constexpr (NEAR.v) {
            proj(a, b, j + 1);
#pragma unroll
            for (int i = 0; i < 4; i++) { na[i] = a[i]; nb[i] = b[i]; }
        }
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const float2 sk = *reinterpret_cast<const float2*>(T.sk + n * 8 + l4 * 2);
            if constexpr (NEAR.v) {
                if (!(n & 1)) {
                    if (n < 6) proj(d0, d1, j - n / 2);
                    else {
#pragma unroll
                        for (int i = 0; i < 4; i++) { d0[i] = ca[i]; d1[i] = cb[i]; }
                    }
                }
                float (&d)[4] = n & 1 ? d1 : d0; float y[4];
                shear(b[0], b[1], d[0], d[1], y[0], y[1]);
                shear(a[2], a[3], b[2], b[3], y[2], y[3]);
#pragma unroll
                for (int i = 0; i < 4; i++) { a[i] = b[i]; b[i] = d[i]; }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float s = fmaf(float(c[n][i]) * (i & 1 ? sk.y : sk.x), sq[i >> 1], y[i] * LOG2E);
                    if constexpr (EDGE.v) {
                        const int dist = p0 + r + (i >> 1) * 8 - (ka + n * 8 + l4 * 2 + (i & 1));
                        p[n][i] = dist >= 0 && (!A.window || dist < A.window) ? ex2(s) : 0.0f;
                    } else p[n][i] = ex2(s);
                }
            } else {
#pragma unroll
                for (int h = 0; h < 2; h++) { p[n][h * 2] = ex2(float(c[n][h * 2]) * (sk.x * sq[h])); p[n][h * 2 + 1] = ex2(float(c[n][h * 2 + 1]) * (sk.y * sq[h])); }
            }
            const float2 sv = *reinterpret_cast<const float2*>(T.sv + n * 8 + l4 * 2);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                mass[h] += p[n][h * 2] + p[n][h * 2 + 1];
                p[n][h * 2] *= sv.x; p[n][h * 2 + 1] *= sv.y;
                top[h] = fmaxf(top[h], fmaxf(p[n][h * 2], p[n][h * 2 + 1]));
            }
        }
        if constexpr (NEAR.v) {
#pragma unroll
            for (int i = 0; i < 4; i++) { ca[i] = na[i]; cb[i] = nb[i]; }
        }
        // P を行ごとの倍率つき UINT8 にして PV
        u32 pa[2][4]; float ps[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            sum[h] += qsum(mass[h]);
            const float m = fmaxf(qmax(top[h]), 1e-36f), inv = A.window ? 255.0f / m : 255.0f * rcp(m);     // attn と同じ使い分け
            ps[h] = m * (1.0f / 255.0f);
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int n = b * 4 + e * 2;
                    pa[b][e * 2 + h] = pack4(fmaf(p[n][h * 2], inv, MAGIC), fmaf(p[n][h * 2 + 1], inv, MAGIC),
                                             fmaf(p[n + 1][h * 2], inv, MAGIC), fmaf(p[n + 1][h * 2 + 1], inv, MAGIC));
                }
        }
        // V の読み出しを、P が決まる前に始めさせない (早すぎるとレジスターがあふれる)
        const Tile* tv = later(&T, pa[1][1]);
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const uint4 b0 = ld4(&tv->v[0][n][lane]), b1 = ld4(&tv->v[1][n][lane]);
            int x[4] = {0, 0, 0, 0}, y[4] = {0, 0, 0, 0};
            mma_us(x, pa[0], b0.x, b0.y); mma_us(y, pa[0], b0.z, b0.w);
            mma_us(x, pa[1], b1.x, b1.y); mma_us(y, pa[1], b1.z, b1.w);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                out[n * 2][i] = fmaf(float(x[i]), ps[i >> 1], out[n * 2][i]);
                out[n * 2 + 1][i] = fmaf(float(y[i]), ps[i >> 1], out[n * 2 + 1][i]);
            }
        }
    };
    int t = thi;
    // ここまでは相対項を足す (距離 1,023 以下)。全体の注意では、attn は 128 問い合わせを 1 組にするので、組の上半分では 1 枚多い。
    // その 1 枚の相対項は 0 だが、掛け算の順番が (c sk) sq と c (sk sq) で違い、最後の桁が変わることがある。そこも合わせる
    const int tn = max(tlo, qtile - RT - (X_WIDE && !A.window ? (qtile - A.qb) & 1 : 0));
    if (t >= tn) {
        float x[4], y[4]; proj(x, y, ((p0 - t * 64) >> 4) - 3);     // 最初のタイルの最後の 2 本
#pragma unroll
        for (int i = 0; i < 4; i++) { ca[i] = x[i]; cb[i] = y[i]; }
        if (t == qtile) step(t--, Tag<1>(), Tag<1>());
        const int te = A.window ? max(tn, qtile - RT + 1) : tn;
        for (; t >= te; t--) step(t, Tag<1>(), Tag<0>());
        if (A.window && t >= tn) step(t--, Tag<1>(), Tag<1>());
    }
    if (!A.window) for (; t >= tlo; t--) step(t, Tag<0>(), Tag<0>());
    sum[0] += float((junk | pf0 | pf1) & A.nul);          // nul = 0 なので値は変わらない
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const i64 row = rowof(fresh(p0) + r + h * 8); if (row < 0) continue;
        const float den = A.last ? sum[h] + ex2(bf(A.sink[row]) * LOG2E) : sum[h], inv = den > 0 ? 1.0f / den : 0.0f;
        if (!A.last && l4 == 0) A.sums[row] = sum[h];
#pragma unroll
        for (int n = 0; n < 16; n++) {
            u32 w; float a = out[n][h * 2] * inv, b = out[n][h * 2 + 1] * inv;
            if (A.last) { const float2 z = *reinterpret_cast<const float2*>(A.bal + (24 + kvh) * 128 + n * 8 + l4 * 2); a *= z.x; b *= z.y; }
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(b), "f"(a));
            *reinterpret_cast<u32*>(A.out + row * 128 + n * 8 + l4 * 2) = w;
        }
    }
}

// 距離の表 [1024, 16] を MMA の断片にする: rel[i + 3][lane] = {距離 16 i - r, 距離 16 i - 8 - r} の 16 次元のうち、この lane が持つ 4 個ずつ
extern "C" __global__ void relfrag(const float* rel, uint4* dst) {
    const int i = int(blockIdx.x) - 3, lane = threadIdx.x, r = lane >> 2, l4 = lane & 3; u32 w[4] = {0, 0, 0, 0};
    for (int k = 0; k < 2; k++) {
        const int D = 16 * i - 8 * k - r;
        if (u32(D) < 1024u) for (int e = 0; e < 2; e++) { const float* s = rel + D * 16 + e * 8 + l4 * 2; w[k * 2 + e] = half2(s[0], s[1]); }
    }
    dst[blockIdx.x * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
}
