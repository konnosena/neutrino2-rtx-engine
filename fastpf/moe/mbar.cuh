// mbarrier の代わり (sm_86 / sm_89 用)。sm_90 以降の命令と同じ約束を、共有メモリーの計数で守る。
//   番地 p の 8 バイト = {届いた数の累計 c, ceil(2^31 / m)}。m = 1 巡の数 (2 のべきでなくてもよい)。巡の番号 = c / m は掛け算で求める (c が 3 千万まで正確)
//   cp: ここまでに出した cp.async が終わったら、ワープの 32 スレッド分だけ届いたことにする。ワープの全レーンが呼ぶこと
//   cp.async の終わりを知る方法が「出したスレッドが待つ」しかないので、組を覚えておき、自分がその段を待つときに終わりを確かめて知らせる。
//   別の段を待っている間も、終わった組を順に知らせる
#pragma once
#ifndef MBI
#define MBI __device__ __forceinline__
#endif
#ifndef MB_LAG
#define MB_LAG 8
#endif
struct Mb {
  unsigned long long lo = 0, hi = 0; int n = 0;      // まだ知らせていないコピーの組: 番地 / 8 を 16 ビットずつ、古い順に 8 個まで
  MBI void init(unsigned p, unsigned m) { asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(p), "r"(0u), "r"((0x80000000u + m - 1) / m) : "memory"); }
  MBI static void add(unsigned p, unsigned k) { __threadfence_block(); asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(p), "r"(k) : "memory"); }
  MBI void arrive(unsigned p) { add(p, 1); }
  MBI void cp(unsigned p) {
    asm volatile("cp.async.commit_group;" ::: "memory");
    const unsigned long long k = p >> 3; if (n < 4) lo |= k << (16 * n); else hi |= k << (16 * (n - 4));
    if (++n > 8) asm volatile("trap;");
#if MB_LAG < 8
    // 新しい MB_LAG 組より古い組は、もう届いているはずなので、ここで知らせる (自分の待ちまで知らせないと、全ワープが足並みをそろえて待つことになる)
    if (n > MB_LAG) { const unsigned x = next(); asm volatile("cp.async.wait_group %0;" ::"n"(MB_LAG) : "memory"); __threadfence_block(); __syncwarp(); if ((threadIdx.x & 31) == 0) add(x, 32); }
#endif
  }
  // ワープの全レーンで同じ答えになるように投票する (レーンごとに答えが違うと、下の待ちが止まる)
  MBI bool test(unsigned p, unsigned par) {
    unsigned c, s; asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(c), "=r"(s) : "r"(p) : "memory");
    const bool ok = __all_sync(0xffffffffu, (__umulhi(c << 1, s) & 1) != par); __threadfence_block(); return ok;
  }
  MBI unsigned next() { const unsigned x = (unsigned)lo & 0xffff; lo = lo >> 16 | hi << 48; hi >>= 16; --n; return x << 3; }
  MBI void wait(unsigned p, unsigned par) {
    const unsigned k = p >> 3; bool in = false;      // p の組を自分が出していれば、そこまでの終わりを待って知らせる
#pragma unroll
    for (int i = 0; i < 8; ++i) in |= i < n && (unsigned)((i < 4 ? lo >> (16 * i) : hi >> (16 * (i - 4))) & 0xffff) == k;
    while (in) {
      const unsigned x = next();
#if MB_LAG == 1
      asm volatile("cp.async.wait_group 0;" ::: "memory");      // 残りは多くても 1 組
#else
      switch (n) {
        case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
        case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
        case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 5;" ::: "memory");
      }
#endif
      __threadfence_block(); __syncwarp(); if ((threadIdx.x & 31) == 0) add(x, 32);
      in = x != p;
    }
    // 待ちが長いときは、残りの組も終わらせて知らせる。知らせないまま待つと、それを待つほかのワープが進めず、互いに待って止まる
    for (int i = 0; !test(p, par); ++i) {
      if (i < 64) continue;
      if (n) { asm volatile("cp.async.wait_all;" ::: "memory"); __threadfence_block(); __syncwarp(); while (n) { const unsigned x = next(); if ((threadIdx.x & 31) == 0) add(x, 32); } }
      else if (i > (1 << 20)) asm volatile("trap;");      // 止まったままにしない
    }
  }
};
