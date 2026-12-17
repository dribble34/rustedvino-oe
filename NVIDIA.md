# NVIDIA GPUs

RustedVINO runs on OpenVINO, and OpenVINO's own `GPU` plugin compiles kernels for **Intel** GPUs
only. An NVIDIA card is reached through the community **NVIDIA plugin**
([`openvino_contrib/modules/nvidia_plugin`](https://github.com/openvinotoolkit/openvino_contrib/tree/releases/2026/4/modules/nvidia_plugin),
a CUDA / cuDNN / cuBLAS / cuTENSOR backend). It registers the OpenVINO devices `NVIDIA` (one
card) or `NVIDIA.0`, `NVIDIA.1`, … — and from then on a model with `"device": "NVIDIA"` loads and
serves like any other. This page covers building and registering the plugin, what the server
does differently on NVIDIA, and what does not work there. Linux and Windows are both covered
(Windows build: see also [WINDOWS.md](WINDOWS.md)).

> **Honest status.** The plugin is not part of Intel's distribution, is built from source, and
> is validated upstream on Linux only (its README lists Ubuntu 22.04). Its CMake has Windows
> branches, but a Windows build of it is community territory. The server side (routing, memory
> accounting, the single-stream engine, the startup diagnostics) is implemented and unit-tested;
> it has not been run here against a physical NVIDIA card. Expect model coverage to depend on
> which ops the plugin implements ([`docs/cuda_opset.md`](https://github.com/openvinotoolkit/openvino_contrib/blob/releases/2026/4/modules/nvidia_plugin/docs/cuda_opset.md));
> `HETERO:NVIDIA,CPU` sends the rest to the CPU.

## What works, what does not

| | Intel GPU (`GPU.*`) | NVIDIA (`NVIDIA*`) |
|---|---|---|
| Text generation | continuous batching (PagedAttention) | **single stream per model** (stateful `LLMPipeline`, `ATTENTION_BACKEND=SDPA`); requests to the same model queue |
| Several models at once | yes | yes, each with its own stream |
| Prefix caching | yes | no (needs PagedAttention) |
| Speculative decoding (`speculative`) | yes | **refused at config validation** — names the reason |
| KV cache | pre-sized pool (`kv_cache_gb`) | grows with the context; `kv_cache_gb` is booked as a **reservation** so admission still leaves it room |
| `kv_precision` | honoured | not passed (the plugin rejects unknown properties) — FP16 KV |
| Prompt limit | engine/pool | `max_prompt_len`, else the model's native context window, else 32 768 tokens; longer prompts get a `400` naming the limit |
| Vision models | `VLMPipeline` (PA) | `VLMPipeline` with SDPA |
| Embeddings, rerank, Whisper, TTS, images | per-pipeline | whatever the plugin's op coverage allows; use `HETERO:NVIDIA,CPU` for partial coverage |
| Realtime (`/v1/realtime`) | yes | yes (on the single-stream engine) |
| Memory figures (`rv status`, admission) | Level Zero / sysfs | **NVML** (`libnvidia-ml.so.1` / `nvml.dll`, loaded at run time; nothing links against it) |
| Per-process memory | yes | Linux: yes; Windows (WDDM): not reported by the driver, so shown as unknown |
| Compile cache (`ov_cache_dir`) | yes | yes (the plugin supports export/import) |
| GPU warm-up probe, headroom gate, Xe driver hang guard | yes | no — those are Intel-driver specific |

The device tier is `Heavy`, the memory domain is the card's own (discrete GPU).

## 1. Prerequisites

* An NVIDIA driver that supports your CUDA version.
* The **CUDA toolkit**, **cuDNN** and **cuTENSOR**. The plugin README still names CUDA 11.8 /
  cuDNN 8.6 / cuTENSOR 1.6.1; the `releases/2026/4` CMake also accepts CUDA 12 toolkits — use
  versions that its CMake finds (`CUDNN_PATH` and `CUTENSOR_PATH` environment variables point
  it at non-default installs).
* A C++17 compiler (GCC/Clang on Linux; Visual Studio 2022 on Windows) and CMake ≥ 3.18.

## 2. Build the plugin against OpenVINO 2026.4.1

The plugin must be built against the **same OpenVINO release RustedVINO links: 2026.4.1**. A
plugin from another release fails to load (`Cannot load library`), and the server says so at
startup.

```bash
git clone --branch 2026.4.1 --recurse-submodules https://github.com/openvinotoolkit/openvino.git
git clone --branch releases/2026/4 --recurse-submodules https://github.com/openvinotoolkit/openvino_contrib.git

cmake -S openvino -B ov-build -DCMAKE_BUILD_TYPE=Release \
      -DOPENVINO_EXTRA_MODULES=$PWD/openvino_contrib/modules/nvidia_plugin \
      -DENABLE_PYTHON=OFF -DENABLE_TESTS=OFF -DENABLE_INTEL_NPU=OFF
cmake --build ov-build --target openvino_nvidia_gpu_plugin --config Release -j
```

On Windows run the same from a *x64 Native Tools* prompt (`-j` → `--parallel`). The result is
`libopenvino_nvidia_gpu_plugin.so` (Linux, under `ov-build/bin/intel64/Release/`) or
`openvino_nvidia_gpu_plugin.dll` (Windows, under `ov-build\bin\intel64\Release\`).

Linux: the pip wheels use the C++11 ABI (`_GLIBCXX_USE_CXX11_ABI=1`), the default of any
current GCC — do not override it.

## 3. Register it

OpenVINO finds extra plugins through a `plugins.xml` next to its own runtime library, and every
`ov::Core` in the process reads it — including the one OpenVINO GenAI keeps internally, which is
why registration is a file and not an API call. The script adds the `NVIDIA` entry to the
`plugins.xml` of the `openvino` wheel RustedVINO is built with (other entries are kept):

```bash
# Linux
python3 scripts/register-nvidia-plugin.py --plugin ov-build/bin/intel64/Release/libopenvino_nvidia_gpu_plugin.so
# Windows (--copy puts the DLL next to openvino.dll, so the Windows bundle can ship it)
py -3 scripts\register-nvidia-plugin.py --copy --plugin ov-build\bin\intel64\Release\openvino_nvidia_gpu_plugin.dll
# undo
python3 scripts/register-nvidia-plugin.py --remove
```

`--ov-libs DIR` targets another OpenVINO runtime directory (a release bundle's, for example).
Check it: `python3 -c "import openvino as ov; print(ov.Core().available_devices)"` lists
`NVIDIA`.

The CUDA, cuDNN, cuBLAS and cuTENSOR libraries the plugin loads must be findable at run time:
Linux — `ldconfig` or `LD_LIBRARY_PATH`; Windows — their `bin` directories on `PATH` (the CUDA
installer adds its own; cuDNN and cuTENSOR usually need adding), or copy the DLLs next to
`rustedvino.exe`.

On Windows, rebuild RustedVINO after registering: the build stages `plugins.xml` (and, with
`--copy`, the plugin DLL) next to the DLLs it copies, and notices the change by itself. On
Linux nothing needs rebuilding: the server loads the wheel's runtime directly.

## 4. Check

```bash
rustedvino --list-devices     # NVIDIA among the devices
rustedvino --device-info      # kind DiscreteGpu, tier Heavy, memory from NVML
```

If the machine has an NVIDIA card (NVML sees it) but OpenVINO has no `NVIDIA` device, the
server logs one warning at startup with the reason, e.g.
`no OpenVINO plugin is registered for device NVIDIA (no plugins.xml entry next to the OpenVINO
runtime library)` or the plugin's own load error (`Cannot load library …` — usually a missing
CUDA/cuDNN library or a plugin built for another OpenVINO release).

## 5. Configure

```json
{
  "device": "NVIDIA",
  "models": {
    "qwen3-8b-int4": {
      "vram_gb": 6.0,
      "kv_cache_gb": 4.0,
      "max_prompt_len": 16384
    },
    "big-vlm": { "device": "HETERO:NVIDIA,CPU", "vram_gb": 12.0 }
  }
}
```

* `device` — `NVIDIA`, `NVIDIA.1`, or a `HETERO:` / `AUTO:` list that names one.
* `vram_gb` — the weights' footprint, as for any GPU model.
* `kv_cache_gb` — on NVIDIA a **reservation**: the cache itself grows with the context, and
  admission keeps this much free for it. Unset, the model books all remaining memory, as an Intel
  continuous-batching model does — set it when several models share the card.
* `max_prompt_len` — the longest prompt the model accepts (see the table). `min_response_len`
  and `kv_precision` do not apply.
* `speculative` — refused for NVIDIA targets and drafts, with the reason.

## GGUF models through llama.cpp (optional)

An alternative for text models on NVIDIA cards, and much faster than the plugin in the one
comparison made. A model folder that holds a `.gguf` file and no OpenVINO IR runs in a
`llama-server` child process. RustedVINO loads, unloads and budgets it, and passes
`/v1/chat/completions` and `/v1/completions` through to it.

1. Get a CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases).
2. Put `llama.json` next to `rustedvino` (not in a model folder):

```json
{
  "server": "C:/llm/llama.cpp/llama-server.exe",
  "args": { "my-model": ["-c", "65536"] }
}
```

   Without `server`, `llama.cpp/llama-server` next to the binary is used.
3. Add the model. `--vram-gb` must cover **everything** llama.cpp puts on the card (weights,
   context and buffers); the size on disk is usually wrong:

```powershell
rv add my-model --device NVIDIA --vram-gb 8.5 --kind text_gen
```

Limits of this path:

* llama.cpp's chat template and reasoning split apply; `reasoning_parser` and `chat_template` do not.
* Sampling: the request's values, then the model's `sampling` config, are sent to llama.cpp; what
  neither states comes from `llama.json` or llama.cpp's defaults (the 1.1 repetition-penalty net is
  not added, and the profile `rv add` prints as "greedy" is not what runs when nothing is set).
* Thinking: `enable_thinking`, `reasoning_effort`, `thinking_budget_tokens` and the model's default
  budget work. An effort level the template lacks moves to the next one up. A spent budget ends the
  thinking and the model then answers (on `OpenVINO` the reply ends with no answer).
* Token and latency metrics are not counted for these requests.
* Images work in `/v1/chat/completions` when the model's options name its vision file, e.g.
  `"--mmproj", "C:/llm/models/mmproj-F16.gguf", "--no-mmproj-offload"` (the last keeps it off a full GPU).
* `/tokenize`, `/detokenize`, realtime voice and embeddings are not served.
* An `on_demand` model answers the request that triggered the load with 503; send it again.
* If `llama-server` exits, requests get 502 until the model is unloaded and loaded again.

## Troubleshooting

| Symptom | Cause |
|---|---|
| startup warning `NVIDIA GPU(s) found, but OpenVINO has no NVIDIA device` | not registered, or the plugin failed to load — the warning carries the reason |
| `Cannot load library … openvino_nvidia_gpu_plugin` | CUDA/cuDNN/cuTENSOR not on the library path, or a plugin built against another OpenVINO release |
| a load fails with `Cannot create … layer` / unsupported operation | the plugin lacks an op the model uses: try `HETERO:NVIDIA,CPU` |
| `continuous batching needs PagedAttention, which the OpenVINO NVIDIA plugin does not implement` | a code path asked for continuous batching on NVIDIA; please report it |
| memory shows as unknown on Windows | WDDM does not report per-process GPU memory; totals and free memory (NVML) still work |
