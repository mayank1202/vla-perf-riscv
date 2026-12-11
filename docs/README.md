# Docs

Notes and results for **npusim**, the NPU latency model in `vla-perf/npusim/`, added on top of
NVIDIA's [VLA-Perf](https://github.com/NVlabs/vla-perf).

| File | What it is |
|---|---|
| `npusim_README.md` | The npusim manual: how to run it (command line and browser GUI), the hardware, cost, workload and KPI files, the mapper, attention mechanisms, assumptions, and the optimization notes. Same text as `vla-perf/npusim/README.md`. |
| `openvla_npu_explainer.html` | Interactive, step-by-step explainer of one OpenVLA inference on the quad-core NPU: timeline, data flows, tensor shapes and core splits, with animations. Open it in a browser. |
| `regular_vs_flash_attention.xlsx` | Regular vs flash attention on the quad NPU: per-operator cycles, end-to-end latency, and the longest sequence regular attention fits in L2. |

The explainer is a snapshot taken during the code freeze, before the later optimizations
(narrow active blocks, first token from prefill, GELU by table lookup, cross-operator
prefetch). Its numbers are older than the current model's: OpenVLA is 1,249.8 ms now, not
1,436 ms, and its "about 436 ms" card for one-pass decoding is superseded by the
`openvla_oft` workload (about 268 ms).

## Quick start

From the repository root, in a Python venv with GenZ installed (`pip install -e ./genz "matplotlib>=3.8,<3.9"`):

```
cd vla-perf
python -m npusim --list
python -m npusim --hw quad_riscv_npu --workload openvla
python -m npusim --workload openvla_oft --set workload.wrist_camera=true
python -m npusim.gui            # browser GUI on http://127.0.0.1:8765
```

## Licensing

The repository keeps VLA-Perf's own licenses unchanged: the root `LICENSE` (Apache 2.0,
NVIDIA, with GenZ under MIT as a third-party component) and `vla-perf/LICENSE` (MIT). The
additions in this repository, `vla-perf/npusim/` and `docs/`, are under the MIT license in
`vla-perf/npusim/LICENSE` and `docs/LICENSE` (Copyright (c) 2026 mayank1202).
