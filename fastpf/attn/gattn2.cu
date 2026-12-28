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
    float scale, eps;      // 1/sqrt(128)、未使用
    int nul;               // 必ず 0。命令の順番を守らせる偽の依存に使う
};
// 1 ブロック = ヘッド HD 個 x 問い合わせ 64 QT 個。HD = 3 なら KV ヘッドを共有する 3 つが同じタイルを使う
#ifndef X_HD
#define X_HD 1
#endif
#ifndef X_QT
#define X_QT 2
#endif
constexpr int HD = X_HD, QT = X_QT, WARPS = HD * QT * 4, THREADS = WARPS * 32;
#ifndef X_AH
#define X_AH 4      // 遠いタイルでは t の間に t - X_AH を読む (3 か 4)
#endif
constexpr int LA = 2, AH = X_AH, NB = AH + 2;        // NB = smem に置くタイルの数。LA = 近いタイルで何枚先を読み始めるか

// x をそのまま返すが、コンパイラには z を待つように見える (nul は 0)
DI float dep(float x, int z, int nul) { return __uint_as_float(__float_as_uint(x) | u32(z & nul)); }
#ifndef X_DL
#define X_DL 3      // 指数の n 組目は、次のタイルの MMA のうち X_DL 組前までが出たあとに始める
#endif
DI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
extern "C" __global__ __launch_bounds__(HD * QT * 128, 1) void gattn(const Args A) {
    extern __shared__ __align__(16) char smem_[];
    Tile* sm = reinterpret_cast<Tile*>(smem_);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, l4 = lane & 3;
    const int kvh = blockIdx.y * HD / 3, head = blockIdx.y * HD + warp / (QT * 4);
    const int qtile = A.q0 / 64 + blockIdx.x * QT, p0 = qtile * 64 + warp % (QT * 4) * 16;   // この warp の先頭の位置
    const int pos[2] = {p0 + r, p0 + r + 8};
    const bool live[2] = {pos[0] >= A.q0 && pos[0] < A.q0 + A.S, pos[1] >= A.q0 && pos[1] < A.q0 + A.S};
    const i64 row[2] = {live[0] ? i64(pos[0] - A.q0) * 24 + head : 0, live[1] ? i64(pos[1] - A.q0) * 24 + head : 0};

    const int thi = min(A.t_hi - 1, qtile + QT - 1);
    const int tlo = A.window ? max(A.t_lo, (qtile * 64 - A.window + 1) >> 6) : A.t_lo;   // 窓の外のタイルは読まない
    const Tile* src = A.kv + i64(kvh) * A.stride - A.tile0;
    auto stage = [&](Tile* d, int t) {
        const uint4* s = reinterpret_cast<const uint4*>(src + t); uint4* o = reinterpret_cast<uint4*>(d);
#pragma unroll
        for (int i = 0; i < int(sizeof(Tile) / 16 + THREADS - 1) / THREADS; i++)
            if (tid + i * THREADS < int(sizeof(Tile) / 16)) cp16(o + tid + i * THREADS, s + tid + i * THREADS);
        cp_commit();
    };
    auto slot = [&](int t) { return sm + u32(thi - t) % NB; };
    if (thi >= tlo) stage(slot(thi), thi);
    for (int i = 1; i < LA; i++) if (thi - i >= tlo) stage(slot(thi - i), thi - i);
    // これより前のタイルは、位置バイアスも窓も端も関係ない (距離 1,024 以上)
    const int tfar = A.window ? tlo : max(tlo, min(thi + 1, qtile - 16));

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
    auto next = [&](int t) {                   // t と t - 1 を読める状態にして、t - 2 を読み始める
        cp_wait<LA - 2>();                     // t - 1 までの分だけ待つ
        __syncthreads();                       // t + 1 を全員が読み終えてから、その場所へ読み込む
        if (t - LA >= tlo) stage(slot(t - LA), t - LA); else cp_commit();
    };
    // --- 近いタイル
    for (int t = thi; t >= (A.window ? tlo : tfar); t--) {
        next(t);
        const Tile& T = *slot(t);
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
        float bias[8][4];
        {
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
        {
            // --- P を行ごとの倍率つき UINT8 にして PV
            u32 pa[2][4]; float ps[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float m = fmaxf(top[h], 1e-36f), inv = 255.0f * rcp(m); ps[h] = m * (1.0f / 255.0f);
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
        }
    }
    // --- 遠いタイル: 次のタイルの QK を、今のタイルの指数と量子化の間に挟んで、MMA を遊ばせない
    if (!A.window && tfar - 1 >= tlo) {
        int c[8][4], z[8][4];
        auto qk = [&](int (&a)[8][4], const Tile& T, int u) {      // u = 0-15: 1 組 = MMA 2 個
            const int d = u >> 2, n = u & 3;
            const uint4 b = T.k[d][n][lane];
            mma_ss(a[n * 2], qa[d], b.x, b.y);
            mma_ss(a[n * 2 + 1], qa[d], b.z, b.w);
        };
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[n][i] = 0;
        // 同期は 2 タイルに 1 回。そこで t - 1 と t - 2 が読めることを保証する。
        // t - AH の読み込み (t + 2 の場所へ) は 1 周の中に散らす。同期の直後にまとめて出すと、QK の読み出しがその後ろに並んで MMA が空く
        auto sync2 = [&]() {
            cp_wait<AH - 3>();                 // 最後に出した t + 1 - AH までのうち、t - 2 より先の分は待たない
            __syncthreads();
        };
        auto part = [&](Tile* d, const Tile* g, bool on, int i) {
            const int k = tid + i * THREADS;
            if (on && k < int(sizeof(Tile) / 16)) cp16(reinterpret_cast<uint4*>(d) + k, reinterpret_cast<const uint4*>(g) + k);
        };
        constexpr int NCP = (sizeof(Tile) / 16 + THREADS - 1) / THREADS;
        for (int i = LA + 1; i <= AH; i++) if (tfar - i >= tlo) stage(slot(tfar - i), tfar - i); else cp_commit();      // 近いタイルのループが読み始めたのは tfar - LA まで
        cp_wait<AH - 3>();
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 16; u++) qk(c, *slot(tfar - 1), u);
        for (int t = tfar - 1; t >= tlo; t--) {
            if (t < tfar - 1 && !((tfar - 1 - t) & 1)) sync2();
            const bool on = t - AH >= tlo; Tile* const cd = slot(t - AH); const Tile* const cg = src + t - AH;
            const Tile& T = *slot(t); const Tile& N = *slot(t > tlo ? t - 1 : t);      // 最後の回の N は捨てる
            float p[8][4], mass[2] = {0, 0}, top[2] = {0, 0};
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int i = 0; i < 4; i++) z[n][i] = 0;
#pragma unroll
            for (int n = 0; n < 8; n++) {
                // 16 組のうち 11 組を指数の間に、2 組を集計の間に、3 組を量子化の間に出す
#pragma unroll
                for (int u = (n * 11 + 7) / 8; u < (n * 11 + 18) / 8; u++) qk(z, N, u);
#pragma unroll
                for (int i = 0; i < NCP; i++) if (i * 8 / NCP == n) part(cd, cg, on, i);
                if (n == 7) cp_commit();
                float2 sk = *reinterpret_cast<const float2*>(T.sk + n * 8 + l4 * 2);
                const float2 sv = *reinterpret_cast<const float2*>(T.sv + n * 8 + l4 * 2);
                if (n >= X_DL) { const int w = z[((n - X_DL) * 11 + 10) / 8 % 4 * 2 + 1][0]; sk.x = dep(sk.x, w, A.nul); sk.y = dep(sk.y, w, A.nul); }
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const float a = ex2(float(c[n][h * 2]) * (sk.x * sq[h])), b = ex2(float(c[n][h * 2 + 1]) * (sk.y * sq[h]));
                    mass[h] += a + b;
                    p[n][h * 2] = a * sv.x; p[n][h * 2 + 1] = b * sv.y;
                    top[h] = fmaxf(top[h], fmaxf(p[n][h * 2], p[n][h * 2 + 1]));
                }
            }
            float a0 = mass[0] + __shfl_xor_sync(ALL, mass[0], 1), a1 = mass[1] + __shfl_xor_sync(ALL, mass[1], 1);
            float b0 = fmaxf(top[0], __shfl_xor_sync(ALL, top[0], 1)), b1 = fmaxf(top[1], __shfl_xor_sync(ALL, top[1], 1));
            qk(z, N, 11); a0 = dep(a0, z[1][0], A.nul); b0 = dep(b0, z[3][0], A.nul);
            a0 += __shfl_xor_sync(ALL, a0, 2); a1 += __shfl_xor_sync(ALL, a1, 2);
            b0 = fmaxf(b0, __shfl_xor_sync(ALL, b0, 2)); b1 = fmaxf(b1, __shfl_xor_sync(ALL, b1, 2));
            qk(z, N, 12);
            sum[0] += a0; sum[1] += a1;
            u32 pa[2][4]; float ps[2]; const float m[2] = {fmaxf(b0, 1e-36f), fmaxf(b1, 1e-36f)};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float inv = dep(255.0f * rcp(m[h]), z[h ? 1 : 7][0], A.nul); ps[h] = m[h] * (1.0f / 255.0f);
#pragma unroll
                for (int b = 0; b < 2; b++) {
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int n = b * 4 + e * 2;
                        pa[b][e * 2 + h] = pack4(fmaf(p[n][h * 2], inv, MAGIC), fmaf(p[n][h * 2 + 1], inv, MAGIC),
                                                 fmaf(p[n + 1][h * 2], inv, MAGIC), fmaf(p[n + 1][h * 2 + 1], inv, MAGIC));
                    }
                    if (h + b) qk(z, N, 12 + h * 2 + b);
                }
            }
            int x[8][4];
#pragma unroll
            for (int n = 0; n < 9; n++) {      // n 番目の MMA を出しながら n - 1 番目を足し込む
                if (n < 8) {
                    const uint4 b0 = T.v[0][n][lane], b1 = T.v[1][n][lane]; const int j = n & 1;
#pragma unroll
                    for (int i = 0; i < 4; i++) x[j * 2][i] = x[j * 2 + 1][i] = 0;
                    mma_us(x[j * 2], pa[0], b0.x, b0.y); mma_us(x[j * 2 + 1], pa[0], b0.z, b0.w);
                    mma_us(x[j * 2], pa[1], b1.x, b1.y); mma_us(x[j * 2 + 1], pa[1], b1.z, b1.w);
                }
                if (n) {
                    const int j = (n - 1) & 1;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        out[n * 2 - 2][i] = fmaf(float(x[j * 2][i]), ps[i >> 1], out[n * 2 - 2][i]);
                        out[n * 2 - 1][i] = fmaf(float(x[j * 2 + 1][i]), ps[i >> 1], out[n * 2 - 1][i]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int i = 0; i < 4; i++) c[n][i] = z[n][i];
        }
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
}

