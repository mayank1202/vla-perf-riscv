# Docs

Notes and results for **npusim**, the NPU latency model in `vla-perf/npusim/`, added on top of
NVIDIA's [VLA-Perf](https://github.com/NVlabs/vla-perf).

| File | What it is |
|---|---|
| `npusim_README.md` | The npusim manual: how to run it (command line and browser GUI), the hardware, cost, workload and KPI files, the mapper, attention mechanisms, assumptions, and the optimization notes. Same text as `vla-perf/npusim/README.md`. |
| `openvla_npu_explainer.html` | Interactive, step-by-step explainer of one OpenVLA inference on the quad-core NPU: timeline, data flows, tensor shapes and core splits, with animations. Open it in a browser. |
| `regular_vs_flash_attention.xlsx` | Regular vs flash attention on the quad NPU for every attention operator of all eight workloads: time, limiting unit and per-core cycles for both mechanisms; end-to-end latency and attention's share of it; how regular attention uses each core's L2 (query block, score rows, output accumulator, K/V tiles) and the shared L3 (which tensors it holds, what goes to DDR); and the longest sequence regular attention fits in L2. |

The explainer is a snapshot taken during the code freeze, before the later optimizations
(narrow active blocks, first token from prefill, GELU by table lookup, cross-operator
prefetch). Its numbers are older than the current model's: OpenVLA is 1,249.8 ms now, not
1,436 ms, and its "about 436 ms" card for one-pass decoding is superseded by the
`openvla_oft` workload (about 268 ms).

## Quick start

npusim uses GenZ (in `genz/`) for model shapes, so GenZ has to be installed in the Python
environment that runs it. Without it you get `ModuleNotFoundError: No module named 'GenZ'`.

### 1. Get the code

```
git clone https://github.com/mayank1202/vla-perf-riscv.git
cd vla-perf-riscv
```

### 2. Create a virtual environment (Python 3.10, 3.11 or 3.12)

Python 3.13 and later don't work yet: the matplotlib 3.8 that VLA-Perf's plot scripts need
has no prebuilt wheels for them.

Linux or macOS:

```
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow it for this window first:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 3. Install GenZ and its dependencies

From the repository root, with the venv active:

```
python -m pip install --upgrade pip
python -m pip install -e ./genz "matplotlib>=3.8,<3.9"
python -c "import GenZ; print('GenZ OK')"
```

### 4. Run npusim

npusim runs as a module from the inner `vla-perf` folder (the one that contains `npusim/`):

```
cd vla-perf
python -m npusim --list
python -m npusim --hw quad_riscv_npu --workload openvla
python -m npusim --workload openvla_oft --set workload.wrist_camera=true
python -m npusim.gui            # browser GUI on http://127.0.0.1:8765
```

Next time, only activate the venv (step 2's second line) and `cd vla-perf`.

### If you get `No module named 'GenZ'`

- The venv isn't active, or another Python is running the command. Check with
  `python -c "import sys; print(sys.executable)"`: it should point inside `.venv`. Activate
  the venv, or call it directly: `.venv/bin/python` (Linux, macOS) or
  `.venv\Scripts\python.exe` (Windows).
- In VS Code, choose the interpreter in `.venv` (Python: Select Interpreter) and open a new
  terminal.
- Step 3 failed or was skipped: run it again and check that `import GenZ` prints `GenZ OK`.

If you get `No module named 'npusim'`, the command was run from the wrong folder: `cd` into
the inner `vla-perf` folder first.

## Licensing

The repository keeps VLA-Perf's own licenses unchanged: the root `LICENSE` (Apache 2.0,
NVIDIA, with GenZ under MIT as a third-party component) and `vla-perf/LICENSE` (MIT). The
additions in this repository, `vla-perf/npusim/` and `docs/`, are under the MIT license in
`vla-perf/npusim/LICENSE` and `docs/LICENSE` (Copyright (c) 2026 mayank1202).
