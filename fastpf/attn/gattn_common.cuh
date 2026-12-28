#pragma once
// SPDX-License-Identifier: Apache-2.0
// Neutrino-2 プリフィル用の注意カーネル (sm_120)。
// QK は INT8 x INT8、PV は UINT8 x INT8 の MMA。K/V は 64 トークンごとの「タイル」に、MMA の断片の並びのまま置く。
// 相対位置バイアスを「距離の行列との積 → 行ごとにずらす」で求める。
typedef unsigned short u16; typedef unsigned u32; typedef unsigned char u8; typedef long long i64;
#define DI __device__ __forceinline__
constexpr u32 ALL = 0xffffffffu;
constexpr float LOG2E = 1.4426950408889634f, MAGIC = 12582912.0f;

struct alignas(16) Tile {          // 16,896 B: 64 キー x 128 次元の K と V
    uint4 k[4][4][32];             // [32 次元ずつ][キー 16 個ずつ][lane]
    uint4 v[2][8][32];             // [キー 32 個ずつ][16 次元ずつ][lane]
    float sk[64], sv[64];          // キーごとの倍率
};

DI float bf(u32 b) { return __uint_as_float(b << 16); }
DI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI u32 pack4(float a, float b, float c, float d) {   // MAGIC を足した値の下位バイトを集める
    return __byte_perm(__byte_perm(__float_as_uint(a), __float_as_uint(b), 0x0040),
                       __byte_perm(__float_as_uint(c), __float_as_uint(d), 0x0040), 0x5410);
}
DI void mma_ss(int (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma_us(int (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma_hf(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI u32 half2(float a, float b) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r;   // 下位 = a
}
DI float qmax(float x) { x = fmaxf(x, __shfl_xor_sync(ALL, x, 1)); return fmaxf(x, __shfl_xor_sync(ALL, x, 2)); }
DI float qsum(float x) { x += __shfl_xor_sync(ALL, x, 1); return x + __shfl_xor_sync(ALL, x, 2); }
DI void cp16(void* d, const void* s) {
    u32 a = (u32)(size_t)__cvta_generic_to_shared(d);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(s));
}
DI void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DI void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// smem の INT8 [K/V][キー][次元] をタイルの並びに直して書く
template <int NT> DI void emit_tile(Tile* D, const signed char (&code)[2][64][128], const float (&sc)[2][64]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, c8 = lane >> 2, l4 = lane & 3;
#pragma unroll 1
    for (int w = tid >> 5; w < 16; w += NT / 32) {   // K: 4 x 4 組
        const int d = w >> 2, n = w & 3; u32 o[4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int e = 0; e < 2; e++) o[i * 2 + e] = *reinterpret_cast<const u32*>(&code[0][(n * 2 + i) * 8 + c8][d * 32 + e * 16 + l4 * 4]);
        D->k[d][n][lane] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#pragma unroll 1
    for (int w = tid >> 5; w < 16; w += NT / 32) {   // V: 2 x 8 組 (キーの並びは P の断片に合わせる)
        const int b = w >> 3, n = w & 7; u32 o[4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = b * 32 + e * 16 + l4 * 2, dim = (n * 2 + i) * 8 + c8;
                const u8* C = reinterpret_cast<const u8*>(&code[1][0][0]);
                o[i * 2 + e] = u32(C[key * 128 + dim]) | u32(C[(key + 1) * 128 + dim]) << 8 |
                               u32(C[(key + 8) * 128 + dim]) << 16 | u32(C[(key + 9) * 128 + dim]) << 24;
            }
        D->v[b][n][lane] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (tid < 64) { D->sk[tid] = sc[0][tid]; D->sv[tid] = sc[1][tid]; }
}
