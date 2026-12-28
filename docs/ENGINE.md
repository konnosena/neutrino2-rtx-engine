# Technical description

How the add-on works, which formats it uses, what was measured and what was only expected.

Unless stated otherwise, numbers were measured on one GeForce RTX 5060 Ti 8 GB (Blackwell, `sm_120`, 36 SMs, 32 MB L2)
under Windows 11 with `fermion-research` 0.3.43. "Expected" marks what was not measured. 1K means 1,024 tokens, MiB is
2^20 bytes. Speeds given per part or per version come from the development and can differ by a few percent from the
numbers in the README, which were taken through the HTTP server.

Contents: [Overview](#overview) | [The model](#the-model-as-the-engine-sees-it) | [Prefill](#prefill-fastpf) | [Decode](#decode-fastdec) |
[Weight formats](#weight-formats) | [KV cache](#kv-cache) | [Conversation snapshots](#conversation-snapshots-n2rewind) |
[Copy drafting](#copy-drafting-n2copy) | [Adapting to the card](#adapting-to-the-card) | [What was verified](#what-was-verified-on-which-card) |
[Agreement](#agreement-with-the-shipped-kernels) | [Memory](#memory) | [Failures](#behavior-on-failure) | [Switches](#switches) |
[Building](#building-the-kernels) | [Names](#names-used-in-the-sources)

## Overview

The package loads the model, serves HTTP and calls its GPU library through `ctypes`. The add-on changes functions of
the package at run time, in the same process and on the same CUDA context. No file of the package is changed.

| File | Task |
|---|---|
| `n2serve.py`, `n2serve.cmd` | Start: sets folders and variables, chooses the configuration, calls `fermion serve` |
| `n2gpu.py` | Chooses the GPU through NVML before CUDA is touched |
| `n2plan.py` | Decides the memory plan and installs the other modules after the model is loaded |
| `n2mem.py` | Chooses the context length by free VRAM, checks after loading and while running that nothing has left VRAM |
| `fastpf/` | Prefill |
| `fastdec/` | Decode, and loading of the projections in 4/5 bits |
| `n2copy.py` | Drafts copied from earlier text |
| `n2rewind.py` | Conversation snapshots in RAM |
| `n2front.py` | Tokenization and work between requests |
| `n2once.py` | Stops an answer that would be given twice when reasoning is off |
| `n2int8.py` | The older way to save VRAM: projections as INT8 only. Used by `vram` and `copy`, and when `fastdec` cannot be prepared |

Order at the start: choose the GPU, `fastdec.prepare()` (or `n2int8.install()`), choose the context length, load the model, `n2copy`, `n2rewind`,
`fastdec.install()`, `fastpf.install()`, `n2once`, `n2front`, check the VRAM.

## The model as the engine sees it

- 24 layers. Layers 6-17 run three times, so one token goes through 48 passes. Execution order: layers 0-5, then 6-17 three
  times, then 18-23.
- The pass number `p` used for the KV cache and the convolution states is not the execution order: 0-23 is the first
  run of layers 0-23, 24-35 the second run of layers 6-17, 36-47 the third.
- Hidden size 2,304. 24 query heads and 8 key/value heads of 128 dimensions.
- Attention looks at the last 1,024 tokens, except in the global layers 5, 11, 17 and 23 (8 passes), which look at
  everything. A bias by relative position is added (16 numbers per head and query, a table for distances up to 1,024), and
  every head has a sink term.
- Causal convolutions of length 4 on K and V, after attention and after the experts.
- The input of each half of a layer is a softmax-weighted sum of `h` and up to 4 earlier states ("mixing"). In the second and
  third run of the loop, a message of the previous run is mixed in through a gate.
- 128 experts per layer with hidden size 1,152; the 8 best are used per token.

## Prefill (`fastpf`)

### Levels

| `N2_FASTPF` | Replaced |
|---|---|
| 1 | Mixing, projections, convolutions, router |
| 2 | Also attention (only with the `fkv5` KV cache) and the experts |
| 3 | Also the block length: 8,192 tokens or more with the 4/5-bit projections, 4,096 with INT8 projections. The package uses 1,024 |

The same prompt gives the same bits on every run, also with another number of SMs. The block length does change the rounding.

### One pass

1. **Mixing** (`mixgate/mix3.cu`): the previous convolution, the sum with `h`, the weighted sum and the RMS normalization in one
   kernel. In passes without a gate, the rotation and the conversion to INT8 for the projections happen here too.
2. **Gate** (`mixgate/gate4.cu`), in the second and third run of the loop: `g = W1 [x ; m]`, `y = x (1 - tanh W2 g) + m tanh W3 g`,
   with normalized `x` and `m`. Mixing, gate and rotation (`rot3.cu`) take turns on 768 tokens at a time (2,304 on the expert side), so that the
   values in between stay in the L2 cache.
3. **Projections** (`proj/exp6.cu`, `proj/pj.cu`): the weights of the pass are unpacked from 4/5 bits to INT8 into a workspace of 20 MB and multiplied
   with the INT8 input. One matrix product gives q, k, v, the output gate, the position query and the sink.
4. **Convolution and normalization** of K and V (`kv.cu`).
5. **Attention** (`attn3/attn3.cu`, older versions in `attn/`): Q x K as INT8 x INT8 and P x V as UINT8 x INT8. K and V are kept in tiles of 64 tokens in
   the order of the matrix unit's registers. Twelve warps read the same tiles through the L1 cache without waiting for each other. The position
   bias is a matrix product with the distance table, shifted per row.
6. **Output gate and projection** (`ogq.cu`, `pj.cu`), then mixing and gate for the expert side, then the **router** with the choice of 8 experts.
7. **Experts** (`moe/moe.cu`): the tokens are grouped by expert. The weights are unpacked from the trellis code inside the
   kernel, directly into the register order of the INT8 matrix instruction. The output is summed in 32-bit integers with steps of 2^-18, so the result does not
   depend on the order. Sums beyond +-8,192 would overflow; the largest value seen was 117.

### Last pass

In the last pass (`p = 23`) only K and V are needed for all tokens. Everything else is computed for the last 7 to about 134 rows only. At
126,708 tokens this saves 6.9 ms per 1K tokens. The rows are cut at the same boundaries as in the full computation, so the results that are used stay the same bit for bit.

### Work around the blocks

`host.py` builds the index for copy drafting while the GPU works, and leaves out an index that the CUDA engine never uses.
`n2front.py` splits long prompts at safe line breaks and tokenizes the parts in parallel. The tokens are the same as without it.

### Where the time goes

8,192 tokens, block 8,192, measured with a synchronization after each part (an earlier version, 9,642 tokens/s without synchronization):

| Part | ms per 1K | Part | ms per 1K |
|---|---:|---|---:|
| Experts | 58.64 | Convolution and normalization | 1.31 |
| Mixing | 11.56 | Rotation before the output projection | 1.90 |
| Input projections | 11.26 | Rotation in passes with a gate | 1.23 |
| Attention | 10.96 | Unpacking of the projections | 0.96 |
| Gate | 4.31 | Router | 0.79 |
| Output projection | 3.85 | Embedding | 0.36 |
| After the block | 2.29 | Before the block | 0.56 |

For long prompts, global attention grows with the length: 3.4 ms per 1K at 8K tokens, 12.1 at 32K and 46.8 at 127K.

## Decode (`fastdec`)

One step of the model is one CUDA graph that works on the 4/5-bit weights. It replaces the package's functions for a greedy step, a step with
logits, and the check of drafts (up to 16 rows). KV cache, ring, convolution states and logits stay where the package keeps them, so
prefill, snapshots and drafting work with it.

- The next step is started early: the first 6 passes run with the most likely token while the CPU still chooses. If another token is chosen,
  this work is thrown away. It does not write any state.
- With a temperature above 0, only the candidates that matter are selected on the GPU and transferred, not all 200,058 logits. In a test of 60 tokens, all 60
  were the same as with all logits.
- For sealed KV blocks (see below), the transformation is applied to the query instead of unpacking the keys.

Time of the graph per token: 6.73 ms with a short context, 7.46 ms at 8K and 9.59 ms at 126K. An earlier version, which took 7.07, 7.93 and 9.99 ms, was divided into parts:

| Part (ms per token) | Short | 8K | 126K |
|---|---:|---:|---:|
| Experts | 2.55 | 2.62 | 2.61 |
| Input projections | 1.49 | 1.49 | 1.49 |
| Output projections | 0.63 | 0.64 | 0.64 |
| Attention to recent keys | 0.28 | 0.64 | 0.64 |
| Global attention, sealed blocks | 0.01 | 0.42 | 2.47 |
| Mixing, gates, router (about 380 small kernels) | 1.56 | 1.57 | 1.60 |
| `lm_head` | 0.41 | 0.41 | 0.41 |
| Gaps between kernels | 0.13 | 0.13 | 0.13 |

A step reads about 1.72 GB with a short context. At the 420 GB/s this card reaches, that alone takes 4.1 ms. At 126K, 900 MB of KV cache are added.

Two rules for changes: `n2_set_pos` must not be called while a graph runs if the position reaches a multiple of 64, because it seals a KV block without waiting. And any function that changes
the state has to be listed in `fastdec.STATE`, so that work started early is dropped.

## Weight formats

These are the formats of the published weights as the add-on uses them in VRAM. The add-on does not read the weight file itself; it takes the codes from the package's
loading functions, and tables from the package at run time.

### Projections: 4 and 5 bits

    y = V u + A (B x)        u = R(x)
    V[r, c] = cb[bits][code[r, c]] * sc[r, c // gsize]

`R` is a rotation in K groups of B elements: signs, then a Hadamard transform inside each group (with the factor 1/sqrt(B)), then an
orthogonal K x K matrix across the groups. The last two can be exchanged.

| Projection | Rows x columns | Rotation | B | K |
|---|---|---|---:|---:|
| q | 3072 x 2304 | `attn_in` | 256 | 9 |
| k, v | 1024 x 2304 | `attn_in` | 256 | 9 |
| rpb (position query) | 384 x 2304 | `attn_in` | 256 | 9 |
| output gate | 3072 x 2304 | `attn_in` | 256 | 9 |
| output | 2304 x 3072 | `o_in` | 1024 | 3 |

- k and v of the looped layers (6-17) have 5 bits with `gsize` 64. Everything else has 4 bits with `gsize` 128.
- The low-rank part `A (B x)` (rank 32) exists only for q and output of the looped layers. It uses `x` before the rotation.
- `attn_in` is shared by the five projections of a layer. In the global layers, q, k and v have different inputs.

Layout in VRAM (332.7 MiB in total):

- `q`: tiles of 16 rows x 128 columns (1 KB), ordered `[row / 16][column / 128]`, row by row inside. Even columns are in the lower 4 bits.
- `hi`: only for 5 bits. The highest bit, in the same tiles of 256 bytes.
- `sc`, `A`, `B`: binary16. `cb`: float32, ascending and symmetric around 0.

Check: the weights restored for layers 0, 5 and 11 differ from the BF16 weights of the package by 1.7e-3 (relative). 89-90 % of the values are the same bit for bit;
most of the rest is the rounding to BF16. The INT8 copies of the package differ by 7.2e-3.

In prefill, the input is INT8 with one scale per token in the rotated coordinates. Its rounding error is 0.83-0.88 % on average.

### Output matrix (`lm_head`)

Same rotation (B = 256, K = 9). The rows are in four groups, with a table back to the token numbers. 150.5 MiB.

| Group | Rows | Form |
|---|---:|---|
| 4 bits | 32,768 | as above, scale per 128 columns |
| 3 bits | 65,536 | as above, scale per 128 columns |
| Trellis | 101,696 | 8-bit symbols for 4 columns, scale per row, a table of its own |
| Raw | 58 | special tokens 200,000-200,057, binary16 |

The logits differ from those of the package's INT8 matrix by 3.0e-3 (relative).

### Experts

The input side has rows 0-1151 for the gate and 1152-2303 for the up projection, with 2,304 columns. The output side is 2304 x 1152.

- Only the input side is rotated, in the same way for all experts of a layer: signs, a 9 x 9 orthogonal matrix, Hadamard inside groups.
- Output = integer product x input scale / 36 x max(row scale, 1e-6).
- `h = 4 tanh(g / 4) * sigmoid(g) * 25 tanh(u / 25)`. With `E = exp(-g / 2)` and `F = exp(-2u / 25)` this is
  `100 (1 - E)(1 - F) / ((1 + E)(1 + E^2)(1 + F))`: two exponentials and one reciprocal.
- Tiles of 32 rows x 576 columns. A tile starts at `payload + offset[e] + (row group * tiles per row + tile column) * bits * 576`, with 4 tiles per row on the input side and 2 on the output side.
- A tile has 9 rounds of 64 x `bits` bytes. A round holds 64 weights = 16 states per row, interleaved by rows. `bits` is 4 to 8 for 4 weights, per expert and side.
  Words: 4 bits `u64[32]`; 5: also `u16[32]`; 6: also `u32[32]`; 7: also `u32[32]` and `u16[32]`; 8: 16 bytes x 32.
- The bits of a row are read in address order, highest bit of each word first. State `t` is the 16-bit window that ends with group `t`. The window before the
  first group continues at the end of the same tile (a ring).

From a state to 4 weights:

    s &= 0xffff;  b = ((s ^ (s >> 8)) * 0x88b5) & 0xffff;  b ^= b >> 7;  c = (b * 0xdb2d) & 0xffff;
    v = lut32[(c ^ (c >> 9)) & 0x3ff];  v = rotr32(v, 8 * (c >> 14));
    m = (((c >> 10) & 15) * 0x204081) & 0x01010101;                      // sign per byte
    v ^= m * 255;  v = ((v & 0x7f7f7f7f) + m) ^ (v & 0x80808080);        // no carry into the next byte

`lut32` has 1,024 entries of 4 signed bytes and comes from the package at run time. Bytes 0-3 are four consecutive columns.

## KV cache

`fkv5` (3.48 bits) is the package's compressed format for the global layers. Writing and sealing are left to the package. Blocks of 64 tokens are sealed; the newest rows are
BF16 until then. One record holds 16 tokens x 128 dimensions of one head:

- Coefficients: DCT over 16 tokens x Hadamard over 64 dimensions with signs, two groups of 64.
- K: group 0 in 4 bits (512 B), group 1 in 2 bits (256 B). V: group 0 in 4 bits (512 B), group 1 in 4 bits for the frequencies 0 and 1 and in 2 bits for the rest (288 B).
- A binary16 scale per frequency and group. K also has a standard deviation per dimension and a mean per 64 tokens.

`fastpf` turns sealed blocks into INT8 tiles in a buffer of 64 MiB, part by part. The package unpacks the whole context to BF16 instead, which takes 512 MiB at 128K.
To make 8 bits enough, each of the 128 dimensions of K and V is scaled by a factor from `fastpf/attn/bal_p.npy` (48 passes x 4 x 8 heads x 128): sqrt(RMS of Q / RMS of K) for K,
1 / RMS for V, and the reciprocals of both. The RMS values were measured while the model read 6,000 tokens. This file is under the Fermion Community License 1.1, see [NOTICE](../NOTICE).

The sliding layers keep K and V as BF16 in a ring (2,048 tokens when drafting is on, otherwise 1,024).

## Conversation snapshots (`n2rewind`)

The package can continue the last conversation if only a little text was added. Otherwise it needs a copy of the whole KV cache in VRAM, which does not
fit on an 8 GB card. `n2rewind` keeps copies in pinned RAM instead:

- State that later tokens overwrite (ring, convolution states, logits, unsealed rows) is copied for each point.
- The global KV cache only grows, so only the new part is copied and shared by the points of a conversation.
- The transfer runs in the background after the answer, in pieces of 8 MB. State that would be overwritten soon is first put aside in VRAM (about 25 MB).
- A point takes 194 MB plus 57 MB per 8,192 tokens.

With several points per conversation, the history does not have to be read again when the reasoning of the last turn is removed from it.

## Copy drafting (`n2copy`)

An index of n-grams (8 and 4 tokens) over prompt and answer proposes up to 15 tokens. The model computes all of them in one step. A drafted token is accepted only if it equals the token
that was drawn from the model's own distribution at that place, with one random number per token (checked on 1,440 tokens). Computing several rows at once changes the
rounding a little, so with the `fkv5` cache a greedy answer can differ from the one without drafts (2 of 4 in one test). Over 3,000 positions the difference in negative log-likelihood with and without drafts was -0.0001 +- 0.0009.

The length of drafts is chosen with a table of step times (`COST` in `fastdec/__init__.py`), measured on the RTX 5060 Ti and corrected while running. On a card more than
three times slower the correction does not work, and the length would not be the best one. The answers do not depend on it.

## Adapting to the card

At the start, name, architecture, number of SMs and free VRAM are read from the driver.

| Decided | How |
|---|---|
| Kernels | `sm_120`, `sm_89` or `sm_86`, compiled in advance. Any other architecture uses the package's own path |
| Launch grids | From the number of SMs. The results do not depend on it |
| Context length | From free VRAM, see [Memory](#memory) |
| Block length | Starts at 8,192 (INT8 projections: 4,096). Doubled up to 16,384 when there are 1.42 times as many SMs, and only if 512 MiB of VRAM stay free. Never above 8,192 on the 30 series. Halved down to 1,024 when VRAM is short |

`sm_86` and `sm_89` do not have `mbarrier`. There, a counter in shared memory (`mbar.cuh`) replaces it. A wait that does not end is stopped after 2^20 tries with an error, so the screen does not freeze.

`moe5.cu` contains the address where static shared memory starts, because it is part of an instruction. It is 1024 on `sm_120` and 0 on `sm_86` (both measured). For `sm_89` it was never
measured, so kernels for both values are included. A small kernel reads the real value at every start, before the model is loaded. If it does not fit, the package's decode is used.

Block lengths that would be chosen with the 4/5-bit projections (calculated, never run): RTX 5070 (46 SMs) 8,192, RTX 5070 Ti (70) and RTX 5080 (84) 16,384.

## What was verified on which card

| Where | Result |
|---|---|
| RTX 5060 Ti, `sm_120` | Everything in this document. 128,367 tokens with 9 of 9 hidden facts found |
| RTX 5060 Ti, code for `sm_86` and `sm_89` as PTX, compiled by the driver | Prefill of the whole model gives the same bytes as `sm_120`. The server starts and answers correctly with either. Greedy answers and draft checks of decode are the same as with `sm_120`. Time to the first token at 12,569 tokens: 1,308 ms becomes 1,552 (`sm_86`) and 1,567 ms (`sm_89`), about 19 % more, because of the replaced barrier |
| RTX 3050 (`sm_86`, 20 SMs) | Single kernels only, with recorded real inputs. Prefill: experts, projections, mixing and rotation gave the same bytes. Attention, gate and `fkdec` differ in the rounding of a few values (for example 4,525 of 2.93 million bytes in `fkdec`; in the gate 1.2e-4 relative). Decode: all 30 kernels load; the expert kernels gave the same bits, projections differ by 1e-6. The attention and the small kernels of decode were not computed there |
| RTX 40 series | **Never run.** The compiled `sm_89` files were not executed on any card |

The PTX tests show that the source and the choice of instructions are right. They do not show how such a card computes or how fast it is.

Not known:

- Speed on every card but the RTX 5060 Ti. It is expected to grow roughly with the number of SMs and the memory bandwidth. On the 30 series, with 2-6 MB of L2, small kernels are expected to be slower.
- Whether the rounding differences seen on the RTX 3050 matter for answers. The whole model never ran on a 30 series card.
- On the RTX 3050, one expert kernel took 4.81 ms per 1K at 4,096 tokens. The same kernel as `sm_86` code on the RTX 5060 Ti took 2.32 ms.

## Agreement with the shipped kernels

The formulas are the same, the rounding is not. The package itself also gives other values when its block length changes, and this is the scale to compare with.

**Prefill.** 7 texts of 8,808 to 29,284 tokens, compared with the package's prefill (block 1,024):

| | Same most likely token | KL divergence |
|---|---:|---:|
| Package, block 512 | 0.976 | 12.6e-3 |
| `fastpf`, block 8,192 | 0.979 | 11.7e-3 |
| `fastpf`, block 16,384 | 0.970 | 11.3e-3 |
| `fastpf`, block 32,768 (only by hand) | 0.982 | 13.6e-3 |

**Whole configuration.** Compared with BF16 weights and an uncompressed KV cache, over 3,000 forced positions after 8K to 16K tokens (Japanese texts, tables, lists, code), and with 100 short questions.
This was measured with an earlier version: INT8 weights, the package's decode, prefill level 2.

| | Difference in negative log-likelihood | KL | Same most likely token | Correct answers |
|---|---:|---:|---:|---:|
| Reference | | | | 89 |
| Reference, block 512 | +0.0003 +- 0.0018 | 1.6e-3 | 0.987 | not measured |
| INT8 weights only | +0.0012 +- 0.0021 | 1.9e-3 | 0.988 | 88 |
| `fkv5` only | +0.0000 +- 0.0025 | 4.3e-3 | 0.985 | 88 |
| INT8 + `fkv5` + `fastpf` + copy drafting | +0.0073 +- 0.0031 | 4.4e-3 | 0.986 | 89 |

All combinations with INT8 weights were slightly on the worse side (about +0.005 on average), which may be a small loss. The present default uses the 4/5-bit codes directly and has no INT8 copy of the weights.

**Small differences spread.** Moving 15 values of one expert output in the first pass by one step gave a KL divergence of 5.8e-3 and 7.3e-3 over 1,500 positions. Going from prefill level 2 to
level 3 gave 4.9e-3 to 9.2e-3 (an earlier version). A changed answer is therefore no sign of an error by itself.

Not measured: `fkv5` against an uncompressed cache beyond 16K tokens.

## Memory

Peak of dedicated VRAM in the default configuration: 6,950 MiB. After the start, with a block of 8,192:

| Context | 131,072 | 98,304 | 65,536 | 32,768 |
|---|---:|---:|---:|---:|
| MiB | 6,946 | 6,738 | 6,506 | 6,292 |

The largest parts are the experts (3,871 MiB) and the KV cache for 128K (872 MiB, 6,980 bytes per token). The workspace for a block of 8,192 is about 617 MiB.

### When VRAM is short

Windows lets a program allocate more VRAM than there is and then moves parts to RAM without an error, so a failed allocation cannot be used as a sign. `n2mem.py` looks at three points:

1. **Before loading**, the free memory is read through NVML, and the longest context that fits is chosen from 131,072, 98,304, 65,536 and 32,768 (`copy`: from 98,304). One line is printed when it is shortened.
   If none fits, the program ends and names the missing amount.
2. **After loading**, it ends with a message if a part has left VRAM, or if the workspace that is still to be allocated does not fit. `N2P_FORCE=1` prints the message and goes on.
3. **While running**, it looks every 10 seconds and prints one line when VRAM starts to overflow because of another program. It does not stop the server and cannot prevent the overflow.

By hand: `--ctx` (8,192 to 131,072) is used instead of the automatic choice, `N2P_CTX_MIN` is its lower limit. When no context fits, `N2P_FORCE=1` alone does not start the server; the length has to be given with `--ctx` too.

Memory used by each configuration (MiB; block 1,024, the highest value while reading a text of 95 % of the context):

| Configuration | 131,072 | 98,304 | 65,536 | 32,768 |
|---|---:|---:|---:|---:|
| `full` | 6,552 | 6,337 | 6,122 | 5,907 |
| `full`, decode of the package | 7,144 | 6,929 | 6,714 | 6,499 |
| `vram` | 6,940 | 6,725 | 6,510 | 6,295 |
| `copy` | - | 7,434 | 7,044 | 6,654 |
| `full`, prefill and decode of the package | 7,932 | 7,594 | 7,256 | 6,918 |
| `vram`, prefill of the package | 7,746 | 7,408 | 7,070 | 6,732 |
| `copy`, prefill of the package | - | 7,720 | 7,330 | 6,940 |

Not every value was measured: `full` was measured at all four lengths, `copy` at 98,304 and 32,768, and `vram` and the package's decode at 131,072. The others assume that the memory grows evenly with the context.
`ram12`, another number of layers in RAM or another KV format than the one of the configuration were not measured. For them the context is not shortened, and only the check after loading is made.

A reserve is added, because Windows starts to move memory out before the last few hundred MiB are used, and does not always bring it back:

| | Reserve (MiB) |
|---|---:|
| Nothing else uses the card (50 MiB or less in use) | 100 |
| Other programs use it, `full` | 250 |
| Other programs use it, configurations with INT8 weights | 450 |

This gives the free memory that `full` needs:

| Context | 131,072 | 98,304 | 65,536 | 32,768 |
|---|---:|---:|---:|---:|
| Other programs use the card | 6,802 | 6,587 | 6,372 | 6,157 |
| Nothing else uses it | 6,652 | 6,437 | 6,222 | 6,007 |

What was measured on the RTX 5060 Ti while another program used VRAM:

| Memory left by calculation | Result |
|---|---|
| `full`, 238-258 MiB | No overflow. As fast as on an empty card with the same block (128,278 tokens at 5,651 tokens/s, block 1,024) |
| `full`, 91-108 MiB | 98-119 MiB overflow. Prefill 6,010 -> 2,404 tokens/s, decode 142 -> 83 tokens/s |
| INT8 weights, 438-458 MiB | No overflow. As fast as on an empty card |
| INT8 weights, 258 MiB | 55-119 MiB overflow. `copy`: prefill 2,786 -> 1,833 tokens/s |

The reserves were not checked on any other card. With more free memory, `fastpf` makes its blocks longer by itself.

The package's own prefill, used on a GPU without kernels here, needs 0.6-1 GB more for long texts. `full` with 131,072 tokens does not fit on an empty 8 GB card then. The context becomes 98,304, and 95,955 tokens were read in 40.8 s.

## Behavior on failure

- `fastdec` cannot be prepared: the package's decode with INT8 weights is used. Prefill then has less VRAM and shorter blocks (1,914 ms at 12,569 tokens).
- `fastdec` fails after loading: the start is stopped with a message. `N2_FASTDEC=0` avoids it.
- A prefill level fails during a request: the next lower level is used and the request is read again from the beginning. The lower level stays until the next start.
- One decode step fails: only this request ends with an error, and the KV cache is emptied.
- The CUDA context is lost: the process ends with exit code 70. This path was not tested.

## Switches

The switches for normal use are in the README. These are for tests and analysis:

| Variable | Effect |
|---|---|
| `N2_FASTPF_SM`, `N2_FASTDEC_SM` | Pretend another number of SMs |
| `N2_FASTPF_A3=0`, `N2_FASTPF_MG=0`, `N2_FASTPF_PJ=0` | Older kernels for attention, for mixing and gate, for projections |
| `N2_FASTPF_HOST=0` | Without `host.py` |
| `N2_FASTPF_NEED` | Refuse to start below this level (`full` and `vram`: see `n2serve.py`) |
| `N2_FASTPF_KERNELS` | Load `fastpf` kernels (cubin or PTX) from another folder |
| `N2_FASTPF_DEBUG=1`, `N2_FASTDEC_DEBUG=1` | More messages |
| `N2_ATTN_BUF_MIB` | Buffer for unpacked KV tiles (64) |
| `N2_FASTDEC_ARCH` | Architecture of the decode kernels |
| `N2RW_LOG=1`, `N2RW_POINTS`, `N2RW_ASYNC=0`, `N2RW_FKV5=full` | Snapshots: messages, points per conversation, transfer without background thread, whole copies |
| `N2_FRONT_TOK=0`, `N2_FRONT_GO=0`, `N2_FRONT_RAM=0`, `N2_FRONT_SPARE` | Parts of `n2front.py` |
| `N2_INT8_CHECK` | Check of the INT8 copies: 0 none, 1 some (default), 2 all |
| other `N2P_*` | Memory plan, see the head of `n2plan.py` |

## Building the kernels

`tools/build_kernels.py` compiles the `.cu` files. It needs no GPU.

- Everything except `fastpf/moe/moe.cu` is compiled with NVRTC 12.9.86 from the pip package `nvidia-cuda-nvrtc-cu12`. The attention kernels for `sm_120` use the target `sm_120a`.
- `fastpf/moe/moe.cu` is compiled with nvcc 13.0.88: `nvcc -O3 -std=c++17 -ftz=true -cubin -arch=<arch> -Xptxas -v`.
- With these versions all 380 included files come out identical byte for byte.
- `fastpf/bin/<arch>/` has 96 files per architecture. The name is made of folder, source and definitions. If a source is changed, the kernel has to be built again by hand.
- `fastdec/build/` has 92 files: 30 for `sm_120`, 32 for `sm_89` and 30 for `sm_86`. The name contains a hash of options and source text, comments included. A kernel that is missing is compiled with NVRTC when it is needed.

A note for changes: ptxas 13.0 can fold the address of `cp.async` into a form that is an illegal instruction (error 715). An XOR with a zero that the compiler cannot see avoids it.

## Names used in the sources

Comments in the `.cu` files of `fastdec` cannot be changed without renaming the compiled files, so they still use older names:

| In the comments | Meaning |
|---|---|
| `FORMAT.md` | [Weight formats](#weight-formats) in this document |
| `prefill/ENGINE.md`, section 7 | [Experts](#experts) in this document |
| `prefill/trunk/...` | `fastpf/...` |
| `prefill/attn/fkdec.cu` | `fastpf/attn/fkdec.cu` |
| `fk_ref.py` | a reference in numpy for the `fkv5` format, not included |

"Trunk" (Japanese: 幹) means everything in prefill except attention and experts.
