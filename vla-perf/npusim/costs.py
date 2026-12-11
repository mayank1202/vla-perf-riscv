"""Every timing assumption of the model, in one place. Edit this file to match your hardware.

The hardware JSON holds physical facts (sizes, bandwidths, clock). This module turns them
into costs. The mapper (search, tiling, data movement) never hard-codes a cost.

Contents
  ASSUMPTIONS        uncertain numbers: (nominal, low, high); the Monte Carlo samples them
  data sizes         SCORE_BYTES, ACC_BYTES
  VECTOR_KERNELS     instruction sequences for every vector-unit job
  vector_cycles_per_element(hw)   kernel -> cycles per element
  array_cycles(...)  matrix-array time, weight-stationary dataflow
  accumulator_region, outer_product_cycles, outer_product_operand_bytes,
  accumulator_transfer_cycles, CR_BACKGROUND_STORE   outer-product dataflow
  array_fill_cycles, sync_cycles, combine   other costs
"""
from math import ceil

# ---- Uncertain assumptions --------------------------------------------------------------
# Override one for a run with --set costs.<name>=<value>.
ASSUMPTIONS = {
    # Software exp on FP16: multiply-add (scale, subtract max, x log2 e), round to integer,
    # fraction, degree-3 polynomial (3 multiply-adds), add integer to exponent bits.
    # 1 to 2 with a hardware exp or lookup-table instruction.
    "exp_instructions": (8, 6, 12),
    # Vector instructions per register for a 256-entry table lookup (vrgather on a table
    # held in 4 registers); implementations differ widely
    "lut_instructions": (4, 2, 8),
    # Fraction of cycles in which the vector unit issues an instruction (loop overhead,
    # dependency stalls, scalar bookkeeping). 1.0 = one vector instruction every cycle.
    "vector_issue_efficiency": (0.85, 0.6, 1.0),
    # Barrier between cores at the end of a parallel operator (through the shared L3).
    "sync_cycles": (1000, 200, 5000),
}

# ---- Softmax implementation --------------------------------------------------------------
# Pick one; kernels are in _softmax_kernels() below.
#   "fp16_exp"    FP16 math with a software e^x (polynomial)
#   "fp16_exp2"   FP16 math with 2^x: log2(e)/sqrt(d) folded into the weights, integer part
#                 into the exponent field, fraction by a quadratic
#   "int_exp2"    Softermax-style integer 2^x from the array's int32 scores: x = max - s in
#                 fixed point, 2^-int(x) by a shift, 2^-frac(x) by a quadratic. The scale
#                 log2(e)/sqrt(d) and a power-of-two fixed-point scale are folded into the
#                 Q requantization scale, so they cost nothing. Software only.
#   "int16_exp2"  same, but the array output path writes int16 scores (needs that hardware)
#   "int8_exp2"   one pass. The array drains int8 scores in base-2 units; the programmable
#                 drain scale is set per head from offline calibration. Peaked or outlier heads
#                 lose resolution: 0-7 points more output error than the FP path in the
#                 synthetic test (median ~1). No recompute, no extra L2 traffic.
#   "int8_exp2_tilemax"  the output path writes each score as uint8 relative to its 128-key
#                 tile's row max, plus that max (needs writes_int8 and a row max in the output
#                 path). Accuracy matches the FP path; no row-max pass in software.
#   "auto"        int8_exp2 if the array writes int8, else int_exp2
SOFTMAX = "auto"


def softmax_kind(hw):
    if SOFTMAX != "auto":
        return SOFTMAX
    return "int8_exp2" if hw.array_writes_int8 else "int_exp2"


def score_bytes(hw):
    """Bytes per attention score held in L2 (P overwrites S)."""
    return {"int16_exp2": 2, "int8_exp2": 1, "int8_exp2_tilemax": 1}.get(softmax_kind(hw), 4)


def attention_products(hw):
    """Matrix products per attention block (Q.K^T and P.V). Raise it here if a softmax
    scheme ever needs another pass over the array."""
    return 2

# ---- Data sizes held in L2 ----------------------------------------------------------------
ACC_BYTES = 4        # int32 accumulators from the INT8 array (matmul output tiles, O in flash)

# ---- Shared L3 ---------------------------------------------------------------------------------
# Part of L3 kept free for data streaming through it (tiles shared by several cores, other
# traffic). The rest holds whole tensors between and during operators.
L3_RESERVED_BYTES = 1 * 1024 * 1024

# Outer product: reading a finished accumulator block out (row by row into the vector
# registers) runs at the vector load/store width and the MAC array waits meanwhile. VME
# proposes an optional background accumulator load/store; set True to model it.
CR_BACKGROUND_STORE = False


def l3_residency(hw, tensors):
    """Decide which tensors stay in L3. `tensors` is a list of (name, bytes) in priority
    order; each is kept if it fits in what is left. Returns (set of names kept, bytes)."""
    room = hw.l3_bytes - L3_RESERVED_BYTES
    kept, used = set(), 0.0
    for name, size in tensors:
        if size <= room - used:
            kept.add(name)
            used += size
    return kept, used


# ---- Vector kernels ------------------------------------------------------------------------
# Each kernel is a list of (step, instructions per register, element bits). One instruction
# processes one full register: vector_bits / element_bits elements. Loads and stores are
# vector instructions too. `a` is the dict of ASSUMPTIONS values.
def _kernels(a, hw):
    exp = a["exp_instructions"]
    if hw.array_writes_int8:
        # The array's output path requantizes and writes int8: no vector work for it
        requant = []
        act = [                          # per stored element, from int8 gate and up
            ("load int8 gate and up", 2, 8),
            ("widen and dequantize to fp16", 4, 16),
            ("exp for sigmoid", exp, 16),
            ("1 + e, reciprocal estimate + Newton step", 4, 16),
            ("gate x sigmoid x up", 2, 16),
            ("quantize to int8", 2, 16),
            ("store", 1, 8),
        ]
        # Non-gated activation (GELU, ReLU) on int8 values: one table lookup per element,
        # the table holding act(x) requantized to int8 for all 256 inputs
        act_lut = [
            ("load int8", 1, 8),
            ("table lookup", a["lut_instructions"], 8),
            ("store", 1, 8),
        ]
    else:
        requant = [                      # int32 accumulators -> int8, per stored element
            ("move accumulator tile to vector registers", 1, 32),
            ("multiply by requantization scale", 1, 32),
            ("round, add zero point", 1, 32),
            ("narrow to int8", 1, 32),
            ("store", 1, 8),
        ]
        act = [                          # per stored element, from int32; requant follows
            ("dequantize gate and up to fp16", 4, 32),
            ("exp for sigmoid", exp, 16),
            ("1 + e, reciprocal estimate + Newton step", 4, 16),
            ("gate x sigmoid x up", 2, 16),
        ]
        act_lut = act                    # int32 inputs: no table; same kernel as gated
    return {
        # Matmul output post-processing (per stored output element)
        "requant": requant,
        # MLP activation: gated (SiLU(gate) x up), and non-gated by table lookup
        "act": act,
        "act_lut": act_lut,
        # RMSNorm/LayerNorm with the residual add, per element (two passes over the data)
        "norm": [
            ("load int8, widen to fp16", 2, 16),
            ("residual add", 1, 16),
            ("sum of squares in fp32", 2, 32),
            ("reload for the second pass", 2, 16),
            ("normalize, multiply by gamma", 2, 16),
            ("quantize to int8", 2, 16),
            ("store", 1, 8),
        ],
        # Attention softmax per score, and the flash correction per row per key block
        **_softmax_kernels(softmax_kind(hw), exp),
        # Flash: O = O x alpha + block result, per output element per key block (fp32 O)
        "flash_rescale": [
            ("load O", 1, 32),
            ("convert block result to fp32", 1, 32),
            ("O x alpha + block", 1, 32),
            ("store O", 1, 32),
        ],
        # End of attention: O / row sum, quantize, per output element
        "attn_output": [
            ("load O", 1, 32),
            ("multiply by 1 / row sum", 1, 32),
            ("round, narrow to int8", 2, 32),
            ("store", 1, 8),
        ],
        # Outer product with K split into chunks: add the accumulator's int32 partial sums
        # into C in L2, per output element per extra chunk (VME note, "Integer Accumulation")
        "partial_sum_add": [
            ("load int32 partial sums", 1, 32),
            ("add accumulator row", 1, 32),
            ("store int32 partial sums", 1, 32),
        ],
        # Merging key splits across cores (flash decoding), per element per extra split
        "split_merge": [
            ("load partial O and stats", 1, 32),
            ("rescale and add", 2, 32),
        ],
    }


def _softmax_kernels(kind, exp):
    """Per-score softmax steps (pass 1 finds the row max, pass 2 exponentiates) and the
    per-row flash correction, for each SOFTMAX choice."""
    if kind == "fp16_exp":
        return {"softmax": [
            ("load int32 scores", 1, 32), ("convert to fp16", 1, 32),
            ("running row max", 1, 16), ("store fp16 scores", 1, 16),
            ("load fp16 scores", 1, 16),
            ("exp((s - max) x scale), scale and subtract folded in", exp, 16),
            ("row sum in fp32", 1, 32), ("quantize P to int8", 2, 16), ("store P", 1, 8)],
            "exp_row": [("exp", exp, 16)]}
    if kind == "fp16_exp2":
        return {"softmax": [
            ("load int32 scores", 1, 32), ("convert to fp16", 1, 32),
            ("running row max", 1, 16), ("store fp16 scores", 1, 16),
            ("load fp16 scores", 1, 16), ("subtract max", 1, 16),
            ("split integer and fraction", 2, 16), ("2^frac, quadratic", 2, 16),
            ("integer into exponent field (shift, add)", 2, 16),
            ("row sum in fp32", 1, 32), ("quantize P to int8", 2, 16), ("store P", 1, 8)],
            "exp_row": [("2^(m_old - m_new)", 5, 16)]}
    if kind in ("int_exp2", "int16_exp2"):
        if kind == "int_exp2":                     # int32 scores from the array
            head = [("load int32 scores", 1, 32), ("running row max", 1, 32),
                    ("load int32 scores", 1, 32),
                    ("max - s, saturating narrow to int16", 2, 32)]
        else:                                      # int16 scores from the array
            head = [("load int16 scores", 1, 16), ("running row max", 1, 16),
                    ("load int16 scores", 1, 16), ("max - s", 1, 16)]
        return {"softmax": head + [
            ("split integer and fraction (shift, and)", 2, 16),
            ("2^-frac, quadratic in fixed point", 2, 16),
            ("shift right by the integer part", 1, 16),
            ("narrow to uint8 P", 1, 16),
            ("row sum, 16-bit", 1, 16), ("store P", 1, 8)],
            # integer row max: the flash correction is a shift by the max difference
            "exp_row": [("max difference", 1, 16)]}
    if kind == "int8_exp2":                        # int8 base-2 scores, calibrated per-head drain scale
        return {"softmax": [
            ("load int8 scores", 1, 8), ("running row max", 1, 8),
            ("load int8 scores", 1, 8), ("max - s", 1, 8),
            ("split integer and fraction (shift, and)", 2, 8),
            ("2^-frac from a 16-entry table (one register)", 1, 8),
            ("shift right by the integer part", 1, 8),
            ("zero when the shift is 8 or more", 1, 8),
            ("row sum, 16-bit", 1, 16), ("store P", 1, 8)],
            "exp_row": [("max difference", 1, 16)]}
    if kind == "int8_exp2_tilemax":                # uint8 relative to each tile's row max
        return {"softmax": [
            ("load uint8 scores", 1, 8),
            ("split integer and fraction (shift, and)", 2, 8),
            ("2^-frac from a 16-entry table (one register)", 1, 8),
            ("add the tile's offset from the row max", 1, 8),
            ("shift right by the integer part", 1, 8),
            ("zero when the shift is 8 or more", 1, 8),
            ("row sum, 16-bit", 1, 16), ("store P", 1, 8)],
            "exp_row": [("max difference", 1, 16)]}
    raise ValueError(f"unknown SOFTMAX {kind!r}")


def vector_cycles_per_element(hw):
    """kernel -> vector-unit cycles per element, on one core."""
    a = hw.costs
    out = {}
    for name, steps in _kernels(a, hw).items():
        per_elem = sum(n / (hw.vector_bits / bits) for _, n, bits in steps)
        out[name] = per_elem / a["vector_issue_efficiency"]
    return out


# ---- Matrix array ----------------------------------------------------------------------------
# Two dataflows (hardware "array.dataflow"):
#   "weight_stationary"  a rows x cols weight tile sits in the array and input rows stream
#       through it. When K is split into L2 chunks, int32 partial sums go out to L2 and back.
#   "outer_product"  each step multiplies one column of A (rows values) by one row of B (cols
#       values) and adds the rows x cols result into the accumulator. An output block stays in
#       the accumulator for its whole K, then drains once to the vector registers. A block's
#       operands are read once; with "accumulator_blocks" > 1, one loaded column or row feeds
#       several blocks.
def array_cycles(hw, prec, rows, tile):
    """Weight-stationary: cycles to stream `rows` through one stationary rows x cols weight
    tile, `tile` rows per pass. A pass of at least min_rows_per_pass rows hides the next tile
    load (full utilization); a shorter pass still takes min_rows_per_pass cycles."""
    full, rem = divmod(rows, tile)
    cycles = full * max(tile, hw.min_rows) + (max(rem, hw.min_rows) if rem else 0)
    return cycles / hw.macs_pe[prec]


def accumulator_region(hw):
    """Outer product: (rows, cols) of output the accumulators hold at once, with the blocks
    arranged to need the fewest operand bytes per step."""
    best = None
    for a in range(1, hw.acc_blocks + 1):
        if hw.acc_blocks % a == 0:
            c = hw.acc_blocks // a
            per_step = (a * hw.rows + c * hw.cols) / (a * c)
            if best is None or per_step < best[0]:
                best = (per_step, a * hw.rows, c * hw.cols)
    return best[1], best[2]


def accumulator_transfer_cycles(hw, elems, elem_bytes):
    """Outer product: cycles the MAC array waits while `elems` accumulator values of
    `elem_bytes` each are read out (vector load/store width per cycle)."""
    return 0.0 if CR_BACKGROUND_STORE else elems * elem_bytes / (hw.vector_bits / 8)


def _regions(x, size):
    """Split a dimension into (length, count) pieces of at most `size`."""
    full = int(x // size)
    rest = x - full * size
    return [(size, full)] * (full > 0) + [(rest, 1)] * (rest > 1e-9)


def outer_product_cycles(hw, prec, m, n, k, b, out_bytes, chunks=1):
    """Outer product, m x n x k with b-byte operands. The output is covered by accumulator
    regions (accumulator_region); a smaller edge region sets a smaller active block. One
    step of a region multiplies its A column (r values) by its B row (c values):
      compute: one cycle per active rows x cols block of MAC units (64-wide active width
               runs only the left quadrants: 2 cycles, not 4)
      loads:   the A column and the B row from L2, at L2 width (whole registers)
    and takes the longer of the two. Each output is then read out once at `out_bytes`;
    with K split into `chunks`, every extra chunk also reads the int32 partial sums out."""
    ar, ac = accumulator_region(hw)
    w = hw.l2_bw
    steps = 0.0
    for r, nr in _regions(m, ar):
        for c, nc in _regions(n, ac):
            compute = ceil(r / hw.rows) * ceil(c / hw.cols) / hw.macs_pe[prec]
            loads = ceil(r * b / w) + ceil(c * b / w)
            steps += nr * nc * k * max(compute, loads)
    readout = accumulator_transfer_cycles(hw, m * n, out_bytes)
    partial = (chunks - 1) * accumulator_transfer_cycles(hw, m * n, ACC_BYTES)
    return steps + readout + partial


def outer_product_operand_bytes(hw, m, n, k, b):
    """Outer product: L2-to-array bytes for an m x n x k product. A is read once per
    accumulator-region of columns, B once per accumulator-region of rows."""
    ar, ac = accumulator_region(hw)
    return m * k * b * ceil(n / ac) + k * n * b * ceil(m / ar)


def array_fill_cycles(hw):
    """Pipeline fill and drain of a systolic array, once per operator."""
    return hw.rows + hw.cols


# ---- Other costs ------------------------------------------------------------------------------
def sync_cycles(hw):
    return hw.costs["sync_cycles"]


def combine(hw, onchip_s, ddr_s, ddr_bytes, active_cores):
    """Operator time: DDR prefetch overlaps on-chip work by `prefetch_overlap`, plus a
    barrier when several cores take part and one DDR latency before the first tile."""
    t = max(onchip_s, ddr_s) + (1 - hw.overlap) * min(onchip_s, ddr_s)
    if active_cores > 1:
        t += sync_cycles(hw) / hw.freq
    return t + (hw.ddr_lat if ddr_bytes else 0)


def explain(hw):
    """Human-readable table of the vector kernels (used by --fit)."""
    lines = []
    per = vector_cycles_per_element(hw)
    lines.append(f"  softmax implementation: {softmax_kind(hw)}"
                 + ("; array writes int8" if hw.array_writes_int8 else ""))
    for name, steps in _kernels(hw.costs, hw).items():
        instr = sum(n * 32 / (hw.vector_bits / bits) for _, n, bits in steps)
        lines.append(f"  {name:<14}{instr:6.1f} instructions per 32 elements"
                     f"  -> {per[name] * 32:6.1f} cycles per 32 elements")
    return "\n".join(lines)
