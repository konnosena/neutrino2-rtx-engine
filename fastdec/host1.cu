// SPDX-License-Identifier: Apache-2.0
// 1 歩の結果をホストへ渡し、次の歩の入力を GPU の上で用意する。
//   cand : 標本化の候補 (logits >= f32(最大 - 18 温度)) を固定 RAM へ書き出す。順番は不定 (ホストで並べ直す)
//   pub  : 最大のトークンと候補の数を固定 RAM へ書き、tok / pos / ls を次の歩の値にする (ホストからの転送を待たずに次の歩を始めるため)
#include "dcommon.cuh"
constexpr int NV = 200058;
struct Out { u64 best; float mx; u32 cnt; u32 pad[12]; };                // この後ろに候補 {番号 u32, 値 f32} が cap 個まで続く
DI float thr(const u64* best, const float* lg, double t) { return (float)((double)lg[0xffffffffu - (u32)*best] - 18.0 * t); }      // runtime.sample_logits と同じ丸め
extern "C" __global__ void cand(const u64* best, const float* lg, u32* cnt, u32* list, double t, int cap) {        // 256 スレッド。1 スレッド = 連続する 16 個
  const float h = thr(best, lg, t); const int i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
#pragma unroll 1
  for (int k = 0; k < 16; k += 4) {
    if (i0 + k >= NV) return; const float4 v = *(const float4*)(lg + i0 + k); const float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) if (a[e] >= h && i0 + k + e < NV) { const u32 s = atomicAdd(cnt, 1u); if (s < (u32)cap) *(uint2*)(list + 2 * s) = make_uint2(i0 + k + e, __float_as_uint(a[e])); }
  }
}
extern "C" __global__ void pub(const u64* best, const float* lg, u32* cnt, Out* o, int* tok, int* pos, float* ls, const float* lstab, int nmax) {
  const u64 b = *best; const u32 id = 0xffffffffu - (u32)b; o->mx = lg[id]; o->cnt = *cnt; o->best = b; *cnt = 0;
  const int p = pos[0] + 1; tok[0] = (int)id; pos[0] = p; pos[1] = 1; ls[0] = lstab[p < nmax ? p : nmax - 1];
}
// 静的な共有変数が始まる番地 (世代で違う: sm_120 は 1024、古い世代は 0 のはず)。moe5.cu は番地を定数として命令に埋めるので、起動時に 1 回調べて SB に渡す
extern "C" __global__ void sbase(u32* o) { static __shared__ __align__(256) char c[256]; o[0] = su(c); }
