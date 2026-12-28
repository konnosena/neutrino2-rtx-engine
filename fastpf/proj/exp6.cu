// SPDX-License-Identifier: Apache-2.0
// 4 / 5 ビットの射影 (docs/ENGINE.md) を、パスごとに作業領域へ INT8 で展開する。exp5.cu と同じ計算で、書く並びだけが違う。
//   並び (pj.cu 用): [128 行の組][k 64 列の段][128 行、perm の順][64]
//   W[r, c] = cb[符号] * sc[r, c / gsize] + sum_k A[r, k] Bt[c, k]      Bt は回転後の座標に直した B の転置 (LR = 1 のときだけ)
//   out = round(W / sw[r])。行の倍率 sw は読み込み時に exp4.cu で 1 回だけ求めておく (行全体の最大が要らなくなる)。
// 低ランクの積は FP16 のテンソルコア。1 CTA = 128 行 x 768 列、1 ワープ = 16 行。
// 符号は 16 行 x 128 列のタイルの並び (w4.upload(tile=True))。1 ワープの 1 回分がちょうど 1 タイル (連続 1 KB) になる。
#include "common.cuh"
#ifndef LR
#define LR 0
#endif
struct Seg { const u32* q; const unsigned char* hi; const u16* sc; const u16 *A, *B; const float* cb; s8* out; const float* sw; int N, C, bits, pad; };
struct Args { Seg s[6]; int n, tiles; };
struct Sm { uint4 A[128][4], B[768][4]; float4 Z[128][16]; float tb[32]; };
DI float half2f(u32 h) { float f; asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.f32.f16 %0, t;\n}" : "=f"(f) : "r"(h)); return f; }
DI int swx(int r, int c) { return c ^ ((r >> 1) & 3); }
DI void mmah(float (&d)[4], const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DI int perm(int i) { return (i & 0x61) | ((i >> 2) & 6) | ((i & 6) << 2); }      // pj.cu と同じ
extern "C" __global__ void smem_size(int* p) { *p = sizeof(Sm); }
extern "C" __global__ void exp6(const Args a) {
#if LR
  extern __shared__ __align__(16) char smem[];
  Sm& sm = *(Sm*)smem;
  float* tb = sm.tb;
#else
  __shared__ float tb[32];
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int last = -1;
  for (int g = blockIdx.x; g < a.tiles; g += gridDim.x) {
    int i = 0, z = g;
    for (;; ++i) { const int m = (a.s[i].N >> 7) * (a.s[i].C / 768); if (z < m) break; z -= m; }
    const Seg& s = a.s[i];
    const int CT = s.C / 768, r0 = (z / CT) * 128, c0 = (z % CT) * 768;
    if (i != last) {
      __syncthreads();
      if (tid < 32) tb[tid] = tid < (1 << s.bits) ? s.cb[tid] : 0.f;
      last = i;
    }
#if LR
    const uint4 *pa = (const uint4*)(s.A + r0 * 32), *pb = (const uint4*)(s.B + c0 * 32);
#pragma unroll
    for (int k = tid; k < 512; k += 256) sm.A[k >> 2][swx(k >> 2, k & 3)] = pa[k];
#pragma unroll
    for (int k = tid; k < 3072; k += 256) sm.B[k >> 2][swx(k >> 2, k & 3)] = pb[k];
#endif
    __syncthreads();
#if LR
    u32 fa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) { const int r = 16 * warp + (lane & 15); ldsm4(fa[ks], &sm.A[r][swx(r, 2 * ks + (lane >> 4))]); }
#endif
    const int R = r0 + 16 * warp + 4 * (lane >> 3), cl = 8 * (lane & 7);     // 自分の 4 行、128 列ごとに 2 か所 x 8 列
    float iv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) iv[e] = 1.f / s.sw[R + e];
#pragma unroll 1
    for (int c = 0; c < 768; c += 128) {
      u32 q[4][2], hi[4][2] = {};
      float f[4][2];
#pragma unroll
      for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int cc = c0 + c + 64 * h, o = (((R + e) >> 4) * (s.C >> 7) + (cc >> 7)) * 256 + ((R + e) & 15) * 16 + (((cc & 127) + cl) >> 3);
          q[e][h] = s.q[o];
          if (s.bits == 5) { hi[e][h] = s.hi[o]; f[e][h] = half2f(s.sc[(R + e) * (s.C >> 6) + (cc >> 6)]); }
          else f[e][h] = h ? f[e][0] : half2f(s.sc[(R + e) * (s.C >> 7) + (cc >> 7)]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#if LR
        float d[8][4];
#pragma unroll
        for (int j = 0; j < 32; ++j) d[j >> 2][j & 3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = c + 64 * h + 16 * j + (lane & 7) + 8 * (lane >> 4);
            u32 fb[4];
            ldsm4(fb, &sm.B[r][swx(r, 2 * ks + ((lane >> 3) & 1))]);
            mmah(d[2 * j], fa[ks], fb); mmah(d[2 * j + 1], fa[ks], fb + 2);
          }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int y = 0; y < 2; ++y) ((float2*)sm.Z[16 * warp + (lane >> 2) + 8 * y])[4 * j + (lane & 3)] = make_float2(d[j][2 * y], d[j][2 * y + 1]);
        __syncwarp();
#endif
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float w[8];
#pragma unroll
          for (int b = 0; b < 8; ++b) w[b] = tb[((q[e][h] >> (4 * b)) & 15) | (((hi[e][h] >> b) & 1) << 4)] * f[e][h];
#if LR
          const float4* p = &sm.Z[16 * warp + 4 * (lane >> 3) + e][2 * (lane & 7)];
          const float4 x = p[0], y = p[1];
          w[0] += x.x; w[1] += x.y; w[2] += x.z; w[3] += x.w; w[4] += y.x; w[5] += y.y; w[6] += y.z; w[7] += y.w;
#endif
          *(uint2*)(s.out + (long long)r0 * s.C + (c0 + c + 64 * h) * 128 + perm(R - r0 + e) * 64 + cl) = make_uint2(s8x4(w, iv[e]), s8x4(w + 4, iv[e]));
        }
#if LR
        __syncwarp();
#endif
      }
    }
    __syncthreads();
  }
}
