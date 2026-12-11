# npusim

Tiling-aware latency model for CPU-style NPUs (cores with matrix and vector units, private L2,
shared L3, DDR). Model shapes come from GenZ; timing and mapping are done here.

Four independent parts:

| Part | File | Knows about |
|---|---|---|
| Hardware | `hardware/*.json` | physical facts of the chip: sizes, bandwidths, clock |
| Costs | `costs.py` | every timing assumption: vector kernels, array passes, sync, overlap |
| Workload | `workloads/*.json` | models, phases and token counts only |
| Mapper | `mapper.py` | search, tiling and data movement; takes all costs from `costs.py` |
| KPIs | `kpi.py` | turns stage times into latency, rates and real-time checks |
| API | `api.py` | one `run()` call returning plain data; used by the command line and the GUI |

## Run

From the folder that contains `npusim/` (the inner `vla-perf` folder), with the venv active
(setup, including installing GenZ: `docs/README.md`, Quick start):

```
python -m npusim --list
python -m npusim --workload pi0
python -m npusim --hw quad_riscv_npu --workload alpamayo2_edge --samples 2000
python -m npusim --workload pi0 --set cores=8 ddr.gb_per_s=80
python -m npusim --workload pi0 --sweep cores=1,2,4,8 --sweep ddr.gb_per_s=40,80,160
python -m npusim --workload qwen_moe_chat --csv plan.csv
python -m npusim --workload pi0 --batch 4          # 4 observations at once (default 1)
python -m npusim --fit                             # where regular attention fits L2
python -m npusim --workload smolvla --attention flash   # force a mechanism
```

`--batch` is the number of observations processed together. It defaults to 1, which is
the usual case for one robot running closed-loop control: batching raises throughput but
every robot waits for the whole batch. It multiplies each stage's own `batch` (for example
Pi0's 3 cameras per observation).

`--hw` and `--workload` take a bundled name or a path to your own file.

## Browser GUI

```
python -m npusim.gui
```

Starts a local server (Python standard library only, so it works the same on Windows, macOS
and Linux) and opens `http://127.0.0.1:8765` in your default browser; if that port is busy,
another free port is used and printed. It listens on your machine only. Stop it with Ctrl+C.

In the page you can pick a workload and hardware file, edit any hardware field or cost
assumption (changed fields are marked), edit the workload JSON, set precision, batch, Monte
Carlo samples and a what-if sweep, then run. Results: KPIs, time per stage and policy, top
operators, the per-operator plan with L2/L3 use, the regular-attention fit table, the Monte
Carlo distribution and sensitivity, the sweep chart, and a table comparing your runs (kept in
the browser). Edits in the page are not written back to the JSON files.

Code: `gui/__main__.py` (server), `gui/index.html` (page), both built on `api.py`, which
the command line uses too.



Copy `hardware/quad_riscv_npu.json` and edit it. Fields:

- `cores`, `freq_ghz`
- `array`: `rows`, `cols`, `per_core` (false = one array shared by all cores),
  `macs_per_pe_per_cycle` per precision (only listed precisions can be used),
  `dataflow`: `weight_stationary` (a weight tile sits in the array, input rows stream
  through; int32 partial sums go to L2 when K is split) or `outer_product` (each step
  multiplies a column of A by a row of B into the accumulator; an output block stays there
  for its whole K and drains once),
  `accumulator_blocks` (outer product: how many rows x cols int32 blocks the accumulator
  holds; with more than one, each loaded column or row feeds several blocks),
  `min_rows_per_pass` (weight-stationary only: a pass of fewer rows still costs this many
  cycles; at or above it, tile loads are hidden and the array is fully used),
  `writes_int8` (the output path requantizes and writes INT8, so the vector unit does not)
- `vector`: `bits`, `overlaps_matrix` (vector and matrix units run at the same time)
- `attention`: `mechanism` (`auto`, `regular` or `flash`)
- `l2`, `l3`: `kb` and `bytes_per_cycle` (per core)
- `ddr`: `gb_per_s` x `efficiency` = achievable bandwidth (use efficiency 1.0 if the figure
  is already achievable), `latency_ns`, `capacity_gb`, `broadcast_via_l3`
  (true = data needed by several cores is fetched from DDR once and shared through L3)
- `prefetch_overlap`: fraction of DDR time hidden behind compute (0 to 1)
- `uncertain`: `{"dotted.field": [low, high]}`, sampled by the Monte Carlo

## Cost assumptions (`costs.py`)

Everything that turns the hardware facts into time lives in `costs.py`; edit it there.

- `VECTOR_KERNELS` (in `_kernels`): the instruction sequence of every vector job (matmul
  requantization, activation, norm, softmax, flash rescaling, attention output, key-split
  merge) as (step, instructions per register, element bits), loads and stores included.
- `SOFTMAX`: which softmax implementation the attention kernels use. Default `auto`:
  `int8_exp2` when the array writes INT8 (one Q.K^T pass; the programmable drain scale is set
  per head from offline calibration; 2^x by shift and 16-entry table), else `int_exp2`.
  Also `int8_exp2_tilemax` (scores relative to each tile's row max; needs a row max in the
  output path; best accuracy at about the same cost). `int_exp2`:
  Softermax-style integer 2^x (log2(e)/sqrt(d) and a power-of-two fixed-point scale folded
  into the Q requantization scale; integer part by a shift, fraction by a quadratic), from the
  array's int32 scores. Others: `fp16_exp` (FP16 with software e^x), `fp16_exp2`, and
  `int16_exp2` (needs the array to write int16 scores; halves the scores' L2 footprint).
- `ASSUMPTIONS`: uncertain numbers with (nominal, low, high), sampled by the Monte Carlo:
  software `exp` instruction count, table-lookup instruction count, vector issue efficiency,
  core sync cost.
- `act` and `act_lut` kernels: a gated MLP (SiLU(gate) x up) uses `act`; a non-gated one
  (GELU, as in the vision encoders) uses `act_lut` when the array writes INT8: one 256-entry
  table lookup per element (`lut_instructions`).
- `array_cycles`: weight-stationary time, rows streamed through stationary tiles; passes
  shorter than `min_rows_per_pass` still cost that many cycles.
  `outer_product_cycles`, `outer_product_operand_bytes`, `accumulator_region`:
  outer-product time and L2-to-array traffic. Each step of an accumulator region (at most
  128 x 128; edge regions set a smaller active block) takes the longer of its compute (one
  cycle per active 64 x 64 block of MAC units: a 64-wide block runs 2 quadrants, not 4) and
  its loads (the A column and B row at L2 width). A 128 x 64 block is load-limited at 3
  cycles per step. The finished block is then read out of the
  accumulator at the vector load/store width while the array waits. Traffic:
  (A once per accumulator region of columns, B once per region of rows). When K is split
  into L2 chunks wider than the accumulator, each chunk's int32 partial sums are read out
  and added into C by the vector unit (`partial_sum_add`). `CR_BACKGROUND_STORE`: set True
  to model VME's optional background accumulator store (read-out hidden). `array_fill_cycles`: rows + cols, once
  per operator.
- `combine`: how DDR time overlaps on-chip time, plus sync and DDR latency.
- `ACC_BYTES`, `SCORE_BYTES`: int32 accumulators and scores held in L2.
- `l3_residency`, `L3_RESERVED_BYTES`: which tensors stay in the shared L3 (inputs, then
  outputs, then weights or K/V, within L3 minus a 1 MB reserve for data streaming through);
  the rest goes to DDR.
- L3 blocking (`mapper.l3_blocking`, BLIS-style): when an operand does not fit in L3 whole,
  L3 keeps a panel of one operand with the full K (activation rows or weight columns) and
  streams the other through it in double-buffered chunks; the panel size and the choice of
  operand minimise DDR traffic. The output may stream to DDR instead of staying in L3 if
  that frees room for a better panel.
- Cross-operator prefetch (`mapper.overlapped_loop`, used by `simulate`): within each
  layer, an operator's DDR transfer may start during the operator before it (the first one
  of a layer during the last one of the previous layer), limited by the DDR idle time of
  that operator (scaled by `prefetch_overlap`) and by the L3 room it leaves free. The plan
  table still shows each operator's time on its own; stage totals include the overlap.

The plan table reports, for each operator, the peak L2 in use on one core and the bytes of
tensors held in L3, and a summary of the peaks.

`python -m npusim --fit` prints the resulting instructions per 32 elements for each kernel.

Any field can be overridden with `--set dotted.field=value`.

## Describe a new workload

A workload is a list of stages; their times add up.

```json
{
  "name": "My VLA",
  "models": {"custom/my-vlm": {"hidden_size": 2048, "num_decoder_layers": 24, "...": "..."}},
  "stages": [
    {"name": "vision", "model": "pi0-vision", "phase": "prefill", "batch": 2, "tokens": 256},
    {"name": "vlm", "model": "custom/my-vlm", "phase": "prefill", "tokens": 600},
    {"name": "action", "model": "pi0-action-expert", "phase": "parallel_decode",
     "context": 600, "tokens": 50, "self_attention": true, "repeat": 10}
  ]
}
```

- `model`: any name GenZ knows (LLMs, MoE, vision encoders, VLA parts), or one defined in
  `models` with `ModelConfig` arguments (see `genz/GenZ/Models/default_models.py`).
- `phase`: `prefill` (`tokens`; add `context` to reuse that many cached prefix tokens),
  `decode` (one new token at `context`), or `parallel_decode` (`tokens` decoded together
  against `context`, as in diffusion heads).
- `tokens` may be a list: one run per entry, added together (e.g. images of different sizes).
  Add `"packed": true` to run them as one packed call (weights read once, attention per input).
- `repeat`: denoising steps, or generated tokens for decode. It may be fractional: the
  expected number of executions per step (e.g. cache misses).
- `all_logits`: prefill computes the output layer for the last token only unless true.
  That last-token output is the first generated token, so a decode stage's `repeat` counts
  the tokens after it (7 action tokens: `repeat` 6).
- `options`: switches the user can turn on, used in `tokens`, `repeat`, `context` or `batch`
  as arithmetic with true = 1 and false = 0. The GUI shows them as checkboxes; on the command
  line use `--set workload.NAME=true`. Example (from `openvla_oft.json`):

```json
"options": {"wrist_camera": {"value": false, "label": "Wrist camera"},
            "proprio": {"value": false, "label": "Proprioceptive state token"}},
"stages": [
  {"name": "vision", "model": "dinov2-large-patch14-vision", "tokens": 256,
   "repeat": "1 + wrist_camera"},
  {"name": "llm", "model": "openvla-7b-llm", "tokens": "256 + 256*wrist_camera + 24 + proprio + 56"}
]
```

MoE layers are re-modeled from the config: experts become grouped matrix multiplies, with the
expected number of distinct active experts for the token count (uniform routing), plus any
shared experts.

## KPIs

Every run ends with a KPI summary for the best plan at nominal values, plus the Monte Carlo
latency range. The workload file's optional `kpi` block says how to read its stages:

```json
"kpi": {"type": "vla", "actions_per_inference": 50, "control_hz": 50}
```

- `type`: `vla` or `llm` (default: `vla` if a stage is `parallel_decode`, `llm` if one is
  `decode`)
- `actions_per_inference`: default is the `tokens` of the `parallel_decode` stage
- `control_hz`: the robot's control rate (optional), for the real-time checks
- `action_name`: word used in the report (e.g. `waypoints`)

VLA: observation-to-action latency (split into perception and action generation), inference
rate, actions per inference and per second, time to first action token and action tokens per
second (autoregressive heads), chunk duration at the control rate, real-time margin, control
periods elapsed during one inference. LLM: TTFT, TPOT, tokens per second, end-to-end time.
The first token comes from the prefill, so TTFT and the time to the first action token are
the prefill time.
Both: DDR traffic and average bandwidth, matrix utilization. Formulas are in `kpi.py`.

## Attention

Each layer's attention (scores, softmax, weighted sum of V) is one fused operator, costed by
one of two mechanisms:

- **regular**: a block of query rows computes its whole score row over all keys, does an exact
  row-wise softmax, then multiplies by V. Possible when the score row fits L2:

  `n x rows x (d + N x score_bytes + 4d + 8) + 4 x 128 x d <= L2`

  (n = 2 with ping-pong buffers, else 1; Q and K/V in int8, int32 scores and output
  accumulator, P written over S). `--fit` prints the longest N per head dimension.
- **flash**: loops over key blocks with a running max and sum, rescaling the output per
  block. Fits any length, adds the rescaling work, and is the only mechanism that can split
  keys across cores (useful for decode).

With `auto`, the mapper evaluates both for every attention operator, with blocks of 32 to 512
rows (fewer than `min_rows_per_pass` under-uses the array) and ping-pong on or off, and keeps
the fastest. Query heads that share a KV head are stacked as rows. Causal prefill skips key
blocks above the diagonal.

## What the mapper searches

Every matrix multiply is split over cores as heads (or experts) x tokens x output channels,
with all factorizations of the core count, tiled for L2 (rows x columns x reduction), and
given a loop order (stream both operands, keep an input block resident, or keep a weight
block resident).
The search is exhaustive per operator. Policies compared:

- `tokens`: rows only
- `heads`: heads or experts where the operator has them, otherwise output channels
- `best`: any combination per operator

The Monte Carlo samples the `uncertain` fields and runs the plans fixed at nominal values,
then re-plans a subset to show how much a fixed plan loses.

## Assumptions and limits

- Attention scores never leave L2. Masking cost on diagonal blocks is not counted.
- Weights and KV caches from earlier stages come from DDR; activations stay in L3 between
  operators when they fit (see `l3_residency`).
- Vector work covered: requantization, softmax and exp, flash rescaling, activations, two norms
  per layer. With `overlaps_matrix`, matmul and attention vector work overlaps the array
  (double-buffered output tiles); norms run between operators.
- Operators are costed one at a time (apart from cross-operator weight prefetch): an output larger than half of L3 goes to DDR and comes
  back, even where fusing operators would keep it on chip.
- Not modeled: cache conflicts, DDR bank effects, imbalance between experts, overlap of
  matrix and vector units, multi-chip setups.
- Not calibrated against hardware or a cycle simulator. Use it to compare options.

## Optimizations added after the review

1. **Narrow active blocks** (hardware: a 64-wide active block takes 2 cycles per step).
   `outer_product_cycles` takes the longer of compute and loads per step for each
   accumulator region, so a 128 x 64 block runs at 3 cycles per step (load-limited) and
   decode (one row) at 3 cycles per 128 columns.
2. **First token from prefill.** TTFT and the time to the first action token are the
   prefill time; OpenVLA decodes 6 tokens after the prefill, the chat workloads 127.
3. **GELU by table lookup** (`act_lut`, `lut_instructions` in `ASSUMPTIONS`).
4. **Cross-operator prefetch** (`overlapped_loop`).

Measured on `quad_riscv_npu` (before these four, after): Alpamayo 672.6 -> 578.2 ms,
SmolVLA 105.6 -> 83.8 ms, Pi0 351.8 -> 333.4 ms, OpenVLA 1436.0 -> 1249.8 ms.

New workload: `openvla_oft` (parallel decoding of an 8-step action chunk in one pass), with
the wrist camera and proprioceptive token as options, off by default.

## Future optimizations

- L3 residency is decided per operator: freeing room for a panel in one operator can cost a
  later operator its L3-resident input. A joint decision over a layer would avoid that.
- Accumulator reload: partial sums over K chunks are added by the vector unit; hardware that
  can reload an accumulator tile would make that cheaper.
