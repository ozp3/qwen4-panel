# qwen4-panel

A small load-settings panel for running a **Qwen4 GGUF with llama.cpp on Windows (Vulkan)**.
It shows the llama.cpp chat UI with one model, starts with nothing loaded, and lets you set the load
options by hand and load or unload the model, without editing command lines.

It also plans where the layers go from the GPU memory that is **really** free and checks after loading that
the model's GPU buffers actually stayed in VRAM.

## Why

- In router mode (`--models-preset`), llama.cpp's `POST /models/load` takes only a model name, so load-time
  settings must come from the preset file. The panel rewrites the preset and reloads the model for you.
- On Windows, the free-VRAM figure the Vulkan driver reports can be far from the real free space, and it moves.
  `--fit` trusts it. With a small margin, the model's buffers over-commit VRAM and Windows silently moves
  whole buffers into "shared GPU memory" in system RAM, which the GPU reads over PCIe. Decoding then gets slow.
- With ReBAR on, ggml-vulkan allocates device buffers as host-visible VRAM. Windows can place part of those in
  system memory even while VRAM is free ([llama.cpp #33498](https://github.com/ggml-org/llama.cpp/issues/33498)).
  The panel starts the server with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, which keeps them in VRAM.

## Features

- **Context length**: a log-scale slider with snap points from 8K to 1M, plus exact input.
- **KV cache type**: f16 down to q4_0, with the f16 size shown for comparison.
- **VRAM margin**: free space to keep on top of the real free VRAM.
- **Experts in RAM**: all routed experts stay in system RAM (computed by the CPU). The GPU keeps the shared
  part of the model and the context, for long contexts. MTP is switched off in this mode, because verifying
  two tokens makes the CPU read about twice the experts.
- **Isolation guard**: in experts-in-RAM mode, a setting whose context would not fit in VRAM is refused
  before anything is unloaded.
- **Other settings**: n-gram table (engram) choice and whether it is read into RAM; mmap; MTP and its
  draft length; parallel slots (default 1).
- **Placement estimate**: weights, KV, offloaded experts and reserves, computed with `llama-fit-params`
  and the GGUF tensor sizes. Reserves cover two things the dry run cannot see:
  - the MTP draft context, which llama.cpp creates with the full context length;
  - the f16 scratch Vulkan uses to expand quantized KV during long prompts.
- **Memory**: VRAM used by the model and by other programs, and the CPU-side weights (pinned memory, which
  Windows also counts as "shared GPU memory"). It also shows what was pushed out of VRAM and warns about it.
- **Last request**: prompt tokens processed vs. taken from the prompt cache, prompt and answer speed, and MTP
  acceptance, read from the server's own timing lines.
- **Chat**: the chat UI is reloaded after each load, so it shows the new context size. Copy buttons work
  inside the panel.

## Requirements

- Windows 10/11 with a Vulkan GPU. The memory figures come from Windows performance counters.
- A llama.cpp build with Qwen4 support (`--ple` / `--shard` for the n-gram table, `--lazy-mode`, MTP).
  Written against **b12992** (Vulkan build), with `llama-server.exe` and `llama-fit-params.exe` in one folder.
- Python 3.13 (standard library only), started through the `py` launcher.
- A Qwen4 backbone GGUF and its n-gram table, laid out like this:

```
<model-dir>\<tag>-<level>.gguf                          e.g. Qwen4-29B-A3B-Pruned-IQ1_M.gguf
<model-dir>\engram\<engram-prefix><type>.gguf_file      e.g. Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
```

## Quick start

Double-click `Qwen4-Panel.cmd`, or run:

```powershell
.\Start-Qwen4Panel.ps1 -ModelDir "D:\models\Qwen4-29B-A3B-Pruned-GGUF" -Tag "Qwen4-29B-A3B-Pruned" -Level IQ1_M -LlamaDir "C:\llama.cpp"
```

The panel opens at http://localhost:8079; the chat UI alone is at http://localhost:8080.
Set the options, then press **Load**. After a change, the button reads **Apply and reload**.
Ctrl-C in the console window (or closing it) unloads the model and stops the server.

Parameters: `-ModelDir`, `-Tag`, `-Level`, `-Engram` (type to start with), `-LlamaDir`, `-RouterPort`,
`-PanelPort`, `-NoBrowser`. `qwen4_panel.py --help` also lists `--engram-prefix`.

## How the placement works

1. With the model unloaded, the panel measures what other programs hold in VRAM (Windows counters) and reads
   the driver's free figure (`llama-server --list-devices`).
2. It runs `llama-fit-params` with a `--fit-target` chosen so that the plan fits the **real** free VRAM, minus
   your margin and the reserves.
3. It writes the resulting `-ngl` / `-ot` into the preset with `fit = off`, so the server does not redo the fit
   from the driver's figure at load time.

In experts-in-RAM mode there is no search: every routed expert goes to the CPU
(`-ot "ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"`). The rest must fit in VRAM, or the load is refused.

## Files it writes

The panel keeps its state next to the model, in `<model-dir>`:

- `qwen4-panel-preset.ini`: the router preset, rewritten on every apply;
- `qwen4-panel-settings.json`: the settings;
- `qwen4-panel-applied.json`: the placement of the loaded instance;
- `qwen4-panel-router.json`: the router's pid and environment;
- `qwen4-panel-router.log`: the router and model log, truncated at every router start.

## Limitations

- **Windows and Vulkan only.** It was built and tried on one machine, an RDNA2 card with 10 GB.
- **The placement is an estimate.** At very long contexts with MTP on, more memory was allocated than the
  plan and reserves account for. The Memory section shows the real outcome after loading.
- **The router does not forward every log line**, so the per-buffer check is not always available.
- **This is a convenience tool, not a benchmark.** The speeds it shows are the server's own timings for
  single requests.

## License

MIT, see [LICENSE](LICENSE).
