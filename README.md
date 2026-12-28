# Neutrino-2 on one GeForce RTX card (Windows)

An add-on that runs **Neutrino-2** (Fermion Research, a 26.4B mixture-of-experts model) entirely in the VRAM of
one 8 GB GeForce RTX card on Windows, with a context of up to 131,072 tokens. It wraps the pip package
`fermion-research` 0.3.43 from outside and does not change any of its files.

Powered by Neutrino, Fermion Research.

This is unofficial work. It is not affiliated with or endorsed by Fermion Research. The model weights are not
part of this repository; you get them from the official source under their own license (see [License](#license)).

[日本語](README.ja.md) | [Technical description](docs/ENGINE.md)

## What it does

- **Prefill** (`fastpf/`): own CUDA kernels for the experts, attention, projections, residual mixing and gates, with
  blocks of 8,192 tokens. The projections are used directly in their 4/5-bit form.
- **Decode** (`fastdec/`): one step of the model as a CUDA graph on the 4/5-bit weights. No INT8 or BF16 copy of the
  projections is kept, which frees about 1.6 GB. All expert layers stay in VRAM.
- **Copy drafting** (`n2copy.py`): when the newest tokens repeat an earlier part of the prompt or the answer, the tokens
  that followed are proposed and verified together. This helps most when a file is edited or quoted.
- **Conversation rewind** (`n2rewind.py`): snapshots of earlier turns are kept in RAM, so the history is not read again
  on every turn, also when the reasoning of the previous turn is removed from it.
- **Shorter way to the first token** (`n2front.py`): parallel tokenization with reuse, and earlier transfer of snapshots.
- **GPU selection** (`n2gpu.py`): picks a suitable card if the PC has more than one.
- **Context by free VRAM** (`n2mem.py`): chooses the longest context that fits before the model is loaded.
- **Fallback**: on a GPU without kernels here (when it is named with `CUDA_VISIBLE_DEVICES`), the package's own path is
  started instead. It is slower.

The server, its web page and its OpenAI-compatible API are those of the `fermion-research` package. Console messages
of this add-on and the comments in the source are in Japanese.

## Speed

Measured on a GeForce RTX 5060 Ti 8 GB, default configuration, through the HTTP server, 1.5 s between requests.
Time from sending the request to the first token:

| Prompt | Time to first token | Prompt tokens per second |
|---:|---:|---:|
| 1,865 tokens | 217 ms | about 8,600 |
| 8,152 tokens | 803 ms | about 10,100 |
| 32,209 tokens | 3,428 ms | about 9,400 |
| 128,215 tokens | 17.6-18.3 s | 7,000-7,300 |
| follow-up question in a 128K conversation | 0.15 s | |

Generation:

| Text | Tokens per second |
|---|---:|
| Japanese prose, temperature 0 | 148 |
| Japanese prose, temperature 0.7 | 140-142 |
| Explanations and code, default settings | 147-150 |
| Editing a whole code file (copy drafting) | 424 |
| Any text, with a context of 128K | 101-118 |

Peak VRAM use is 6,950 MiB.

For comparison, the prefill kernels shipped with the same package version, on the same card:

| Prompt | Shipped prefill kernels, INT8 projections | This add-on, default |
|---:|---:|---:|
| 8,152 tokens | 2,373 ms (about 3,400 tokens/s) | 803 ms |
| 32,209 tokens | 10,564 ms (about 3,050 tokens/s) | 3,428 ms |

The middle column is not the package as you get it from its vendor. It is the package's prefill inside a configuration
made here: the projections are held only as INT8 (`n2int8.py`), so that all expert layers fit into 8 GB. It is also not
claimed to be the vendor's best configuration, and the vendor's defaults were not part of this comparison.

## Requirements

- Windows (64-bit). Tested on Windows 11 only. The code loads Windows DLLs, so it does not run on Linux.
- A GeForce RTX 50, 40 or 30 series card with 24 SMs or more, and about 6.8 GB (6,802 MiB) of **free** VRAM for the full
  context of 131,072 tokens. With less, the context is shortened; the least is 6,157 MiB for 32,768 tokens
  (see [Free VRAM and context length](#free-vram-and-context-length)).

  | Series | State |
  |---|---|
  | RTX 50 | developed and measured on one card, the RTX 5060 Ti 8 GB. Other cards of the series were never tried |
  | RTX 40 | kernels are included, but **they were never run on hardware** |
  | RTX 30 | kernels are included. Single kernels were run on an RTX 3050; **the whole model was never run** |

  The speed on any card other than the RTX 5060 Ti is unknown.
- An NVIDIA driver. Only version 621.47 was tested. One kernel was built with the CUDA 13.0 toolkit, so a driver from
  before CUDA 13.0 may refuse it (not tried).
- Python 3.12 (64-bit) and `fermion-research==0.3.43`. Other versions of the package will not work reliably: the add-on
  replaces functions inside it and looks for data structures of this version.
- Disk: about 5 GB for the weights and 1.3 GB for the Python environment.
- RAM: snapshots of conversations use up to 10 GB (`N2RW_RAM_GB`). The smallest amount of system RAM that works was not
  determined.

## Installation

Everything stays inside the folder of this repository: `venv`, `models`, `home`, `hf` and `cache` are created there.

1. Get this repository and open a command prompt (`cmd`) in its folder.

2. Create the Python environment. It has to be called `venv`, because `n2serve.cmd` starts `venv\Scripts\python.exe`.

   ```bat
   py -3.12 -m venv venv
   venv\Scripts\python -m pip install "fermion-research[cuda]==0.3.43"
   ```

   If `py -3.12` finds no Python, install 3.12 first, or write the full path of a `python.exe` of version 3.12 instead.

   The extra `cuda` installs cuBLAS and NVRTC. PyTorch is not needed. The measurements were made with these versions,
   which you can ask for if newer ones cause trouble:

   ```bat
   venv\Scripts\python -m pip install nvidia-cublas-cu12==12.9.2.10 nvidia-cuda-nvrtc-cu12==12.9.86 numpy==2.5.5 tokenizers==0.23.3
   ```

3. Read the license of the weights (Fermion Community License 1.1) on the model page, then download the two files into
   `models`. The server runs with `HF_HUB_OFFLINE=1` and never downloads them by itself.

   ```bat
   venv\Scripts\hf download FermionResearch/Neutrino-2 neutrino-2-server.weights --local-dir models
   venv\Scripts\hf download FermionResearch/Neutrino-2-Draft neutrino-2-draft-server.weights --local-dir models
   ```

   | File in `models` | Bytes | SHA-256 |
   |---|---:|---|
   | `neutrino-2-server.weights` | 4,795,427,584 | `6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be` |
   | `neutrino-2-draft-server.weights` | 136,455,910 | `944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718` |

   ```bat
   certutil -hashfile models\neutrino-2-server.weights SHA256
   certutil -hashfile models\neutrino-2-draft-server.weights SHA256
   ```

   The configurations `full` (default) and `copy` need the draft file to be present, although they do not load the
   draft head from it. The tokenizer comes with the pip package.

4. Start the server.

The CUDA kernels are included in compiled form, so no compiler and no CUDA toolkit is needed.

## Start

```bat
.\n2serve.cmd --port 8010
```

Arguments are passed on to `fermion serve`, for example `--effort none` to answer without reasoning. Without `--port` the
port is 8000. `--ctx 65536` sets the context length by hand; `--parallel` is refused, because there is one slot. The web page of the
package is at `http://127.0.0.1:8010/`.

At the start, one line shows what is in use, for example (translated):
`[fastpf] active (GeForce RTX 5060 Ti, 36 SMs, block 8,192 (automatic), level 3, attention fastpf, 4-bit projections, 0.6 s)`.

### Free VRAM and context length

Before the model is loaded, the free memory of the card is read and the longest context that fits is chosen from 131,072,
98,304, 65,536 and 32,768 tokens. One line is printed when it is shortened. If not even the shortest fits, the server does not
start and names the missing amount.

| Context in the configuration `full` | 131,072 | 98,304 | 65,536 | 32,768 |
|---|---:|---:|---:|---:|
| Free VRAM needed when other programs use the card (MiB) | 6,802 | 6,587 | 6,372 | 6,157 |

If nothing else uses the card, about 150 MiB less is enough. These values were measured on the RTX 5060 Ti only.

- `--ctx 65536` sets the length by hand, from 8,192 to 131,072. It is not shortened then.
- After loading, the server checks whether everything really is in VRAM. If not, it stops with a message. With `N2P_FORCE=1` it
  goes on, but much slower: about 100 MiB too little already cost more than half of the prefill speed.
- If another program takes VRAM later, one line is printed. The server cannot prevent it.

## API example

In a `cmd` window:

```bat
curl http://127.0.0.1:8010/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"neutrino-2\", \"messages\": [{\"role\": \"user\", \"content\": \"Explain mixture-of-experts in two sentences.\"}], \"max_tokens\": 300, \"stream\": false}"
```

`GET /v1/models` lists the model, `GET /health` tells whether the server is up. `"reasoning_effort"` accepts `none`, `low`, `medium`,
`high` and `xhigh`. Any client for the OpenAI API can be used with the base URL `http://127.0.0.1:8010/v1`.

## Configuration

The configuration is chosen with the environment variable `N2_PLAN` before the start, for example `set N2_PLAN=vram`
(in PowerShell: `$env:N2_PLAN = "vram"`).

| `N2_PLAN` | Longest context | What it is |
|---|---:|---|
| `full` (default) | 131,072 | All experts in VRAM, compressed KV cache (`fkv5`, 3.48 bits), own prefill and decode, copy drafting |
| `vram` | 131,072 | As `full`, without drafting, with the package's decode on INT8 weights |
| `copy` | 98,304 | 4-bit KV cache, copy drafting, the package's decode, own prefill at level 1 |
| `ram12` | 131,072 | 12 of the 24 expert layers in system RAM, 4-bit KV cache, the package's draft head, prefill and decode |

Switches and the way back to the package's own behavior:

| Variable | Default in `full` | Effect |
|---|---|---|
| `N2_FASTDEC=0` | 1 | The package's decode, with INT8 weights |
| `N2_FASTPF` = 0-3 | 3 | Prefill level: 0 = the package's kernels, 1 = projections and residual mixing, 2 = also attention and experts, 3 = also long blocks. `full` does not start below level 2; use `vram` or `copy` for that |
| `N2_FASTPF_BLOCK` | automatic | Block length at level 3, a multiple of 64 up to 32,768. Automatic: from 1,024 to 16,384, depending on the GPU and free VRAM; at most 8,192 on the 30 series |
| `N2_COPY_SAMPLE=0` | 1 | Copy drafting only at temperature 0 |
| `N2RW=0` | 1 | No conversation snapshots |
| `N2RW_RAM_GB` | 10 | Upper limit of RAM for snapshots |
| `N2RW_CONVS` | 64 | Upper limit of conversations kept |
| `N2_FRONT=0` | 1 | Tokenization and snapshot transfer as in the package |
| `N2_ONCE=0` | 1 | Do not stop the answer that is sometimes given twice when reasoning is off |
| `CUDA_VISIBLE_DEVICES` | chosen | Number of the GPU to use, in PCI bus order (as in `nvidia-smi`). Turns off the selection |
| `N2P_HOST` | 0 | Number of expert layers held in system RAM. With any other value than 0, the context is not chosen by free VRAM |
| `N2P_CTX_MIN` | not set | Lower limit for the automatic choice of the context length |
| `N2P_FORCE=1` | not set | Go on although VRAM is short. If no context fits, also give the length with `--ctx` |

Automatic selection considers only RTX 50/40/30 cards with 24 SMs or more, and prefers, in this order, enough free VRAM,
more SMs, no monitor attached, and more free VRAM.

## Limits

- One user: one request is processed at a time, and there is one slot.
- Windows only, one GPU only, this one model and this one package version only.
- Answers can differ from those of the shipped engine. The formulas are the same, but the rounding is not: the
  add-on uses other block lengths, another order of summation, and the 4/5-bit codes without a BF16 copy. Copy drafting
  computes several tokens together, which changes the rounding too, so even at temperature 0 an answer can differ from
  the one without drafts. Measured differences are in
  [docs/ENGINE.md](docs/ENGINE.md#agreement-with-the-shipped-kernels).
- With little free VRAM, prefill also uses shorter blocks and is slower: 128,278 tokens were read at 5,651 tokens/s with blocks of
  1,024, instead of about 7,000-7,300.
- Text only, like the model itself. LoRA adapters (`--adapter`) were not tested.
- If the GPU context is lost during an answer, the server ends with exit code 70 and has to be started again.

## Security

- The server binds to `127.0.0.1` unless you give `--host`, and it has **no authentication** by default: every program on
  the PC can use it. `--api-key KEY` makes it ask for a bearer token on all `/v1/` and `/api/` POST requests. The package
  refuses to start on any other address without `--api-key`.
- Every response carries `Access-Control-Allow-Origin: *`. While the server runs without a key, a web page open in a
  browser on the same PC may be able to send requests to it and read the answers. Use `--api-key` if that matters to you.
- There is no encryption. Do not make the port reachable from a network you do not trust.

## Rebuilding the kernels

```bat
venv\Scripts\python tools\build_kernels.py --check
```

This compiles all kernels except one from the `.cu` files and compares them with the included ones. It uses no GPU. With NVRTC
12.9.86 all 377 are identical byte for byte. The remaining source, `fastpf\moe\moe.cu`, needs `nvcc`; the head of the script tells how.
With nvcc 13.0.88 on Linux, its three files are identical too.

## License

- The code in this repository: Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- One data file, `fastpf/attn/bal_p.npy`, holds scales computed from activations of Neutrino-2. It is treated as a Derivative
  of the model and is under the [Fermion Community License 1.1](licenses/LICENSE-NEUTRINO-2.md), not under the Apache License.
- The runtime `fermion-research` is not included. It is published by Fermion Research under the Apache License 2.0, with
  exceptions listed in its own NOTICE file.
- The weights, the draft head and the tokenizer of Neutrino-2 are not included. They are under the **Fermion Community License 1.1**.
  Free use is limited to personal non-commercial use, research and education, and organizations below US$1M of revenue
  and US$1M of funding; commercial use has to be registered. The text on the model page is the one that applies.
- "Neutrino" and "Fermion Research" are trademarks of Fermion Research, Inc. They are used here only to name the
  model and its origin.
