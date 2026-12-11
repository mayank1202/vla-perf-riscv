"""Map hardware-neutral operators onto a Hardware: core split + tiling, then time them.

MatMul mapping (pg, pm, pn, Tm, Tn, Tk, order):
  pg x pm x pn = cores, splitting groups (experts), rows (tokens) and columns (channels);
  Tm, Tn, Tk are L2 tile sizes; order is the L2 loop order:
    "stream": both operands streamed (inputs re-read per column tile, weights per row tile)
    "a_res":  a Tm x K block of inputs stays in L2 (inputs read once)
    "b_res":  a K x Tn block of weights stays in L2 (weights read once)
  Above that, BLIS-style L3 blocking (l3_blocking): when an operand does not fit in L3
  whole, L3 keeps a panel of one operand (full K) and streams the other through it in
  double-buffered K-deep chunks; the panel size is chosen to minimise DDR traffic.

The array's dataflow (weight-stationary or outer product) and its costs are in costs.py.

Attention mapping (pg, pm, ps, mechanism, Br, Bc, pingpong):
  pg x pm x ps = cores, splitting KV heads, query rows and keys (keys: flash only);
  Br query rows per block; Bc keys per block (flash); pingpong = double buffers so the
  matrix array and vector unit overlap. Mechanisms:
    "regular": a block of Br rows computes its whole score row, exact row-wise softmax,
               then P @ V. Needs the score row in L2.
    "flash":   loops over key blocks of Bc with an online softmax (running max and sum,
               output rescaled per block). Fits any length.
"""
from functools import lru_cache
from math import ceil
from typing import NamedTuple

from . import costs
from .costs import (ACC_BYTES, L3_RESERVED_BYTES, accumulator_region, array_cycles, array_fill_cycles,
                    attention_products, combine, l3_residency, outer_product_cycles,
                    outer_product_operand_bytes, score_bytes)
from .workload import Attention, Gather, Generic, MatMul, Vector

class OpCost(NamedTuple):
    """Result of costing one operator."""
    time: float              # seconds
    ddr: float               # DDR bytes
    bound: str               # limiting resource
    l2: float = 0.0          # peak L2 bytes in use on one core
    l3: float = 0.0          # peak shared-L3 bytes held by this operator's tensors
    onchip: float = 0.0      # seconds of on-chip work (compute, vector, L2, L3)
    ddr_s: float = 0.0       # seconds of DDR transfer at achievable bandwidth
    ovl: float = 1.0         # fraction of DDR time that overlaps on-chip work


POLICIES = {                      # which core splits (g0, g1, g2) a policy may use
    "tokens": lambda op, g: g[0] == g[2] == 1,                       # rows only
    # heads (or experts) where the operator has them, else channels
    "heads": lambda op, g: (g[1] == g[2] == 1) if _groups(op) > 1 else (g[0] == g[1] == 1),
    "best": lambda op, g: True,                                      # any combination
}
TILE_M = (32, 64, 128, 256, 384, 512, 1024)
TILE_MULT = (1, 2, 4, 8, 16, 32)
ORDERS = ("stream", "a_res", "b_res")
ATTN_BR = (32, 64, 128, 256, 512)
ATTN_BC = (128, 256, 512)


def _groups(op):
    return op.groups // op.share if isinstance(op, Attention) else op.groups


def _grids(cores):
    for pg in range(1, cores + 1):
        if cores % pg:
            continue
        for pm in range(1, cores // pg + 1):
            if (cores // pg) % pm == 0:
                yield pg, pm, cores // pg // pm


# ---- matrix multiplies --------------------------------------------------------------
L3_PANEL_STEPS = (128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192)


@lru_cache(maxsize=None)
def l3_blocking(room, M, N, K, b, a_kept, b_kept, cols):
    """BLIS-style L3 blocking of one M x N x K product per weight group, in `room` bytes
    of L3 left after the tensors kept whole.

    "a_panel": an M3 x K panel of A stays in L3; B streams through in double-buffered
               K x N3 chunks, once per A panel (B read ceil(M / M3) times).
    "b_panel": a K x N3 panel of B stays; A streams in M3 x K chunks, once per B panel.
    An operand already kept whole in L3 is a panel of its full size at no extra cost.
    Returns (A reads, B reads, L3 bytes) of the cheapest layout, or None if none fits."""
    best = None
    ms = sorted({t for t in L3_PANEL_STEPS if t < M} | {M})
    ns = sorted({t for t in L3_PANEL_STEPS if t < N and t % cols == 0} | {N})
    for M3 in ms:
        for N3 in ns:
            a_size, b_size = M3 * K * b, K * N3 * b
            for panel in ("a_panel", "b_panel"):
                if panel == "a_panel":
                    if a_kept and M3 < M:
                        continue
                    need = (0 if a_kept else a_size) + (0 if b_kept else 2 * b_size)
                    ra, rb = 1, ceil(M / M3)
                else:
                    if b_kept and N3 < N:
                        continue
                    need = (0 if b_kept else b_size) + (0 if a_kept else 2 * a_size)
                    ra, rb = ceil(N / N3), 1
                if need > room:
                    continue
                traffic = (0 if a_kept else M * K * ra) + (0 if b_kept else K * N * rb)
                if best is None or traffic < best[0]:
                    best = (traffic, ra, rb, need)
    return None if best is None else best[1:]


def _matmul_ddr(op, hw, b, A, B, Cb, a_rr, b_rr, a_mult, b_mult):
    """DDR bytes and L3 bytes used. L3 keeps whole tensors in priority order (inputs, then
    output, then weights; costs.l3_residency); an operand that does not fit is blocked
    with L3 panels (l3_blocking). The output may instead stream to DDR to make room for
    panels: the cheaper of the two is used."""
    kept0, _ = l3_residency(hw, [("A", A), ("C", Cb), ("B", B)])
    options = [kept0] + ([kept0 - {"C"}] if "C" in kept0 else [])
    best = None
    for kept in options:
        sizes = {"A": A, "B": B, "C": Cb}
        l3_used = sum(sizes[t] for t in kept)
        a_kept, b_kept = "A" in kept, "B" in kept
        # Without L3 blocking, L2 tiles of an operand not kept in L3 come from DDR each time
        a_reads = 0 if a_kept else a_rr
        b_reads = (1 if op.b_kind != "act" else 0) if b_kept else b_rr
        if not (a_kept and b_kept):
            # per weight group (experts, KV heads); groups run one after another
            blk = l3_blocking(hw.l3_bytes - L3_RESERVED_BYTES - l3_used,
                              op.m * min(op.groups, op.share), op.n, op.k, b, a_kept, b_kept,
                              hw.cols)
            if blk is not None:
                ra, rb, panel = blk
                ra = 0 if a_kept else ra
                rb = (1 if op.b_kind != "act" else 0) if b_kept else rb
                if A * ra * a_mult + B * rb * b_mult < A * a_reads * a_mult + B * b_reads * b_mult:
                    a_reads, b_reads = ra, rb
                    l3_used += panel
        ddr = A * a_reads * a_mult + B * b_reads * b_mult + (0 if "C" in kept else Cb)
        if best is None or ddr < best[0]:
            best = (ddr, l3_used)
    return best


def matmul_cost(op, mp, hw, prec):
    """Seconds, DDR bytes and the limiting resource; None if the tiles do not fit L2."""
    pg, pm, pn, Tm, Tn, Tk, order = mp
    b = hw.bytes(prec)
    C, R = hw.cols, hw.rows
    cg = ceil(op.groups / pg)
    cm = ceil(op.m / pm)
    cn = min(op.n, ceil(ceil(op.n / C) / pn) * C)        # column slices in array widths
    active = min(pg, op.groups) * min(pm, op.m) * ceil(op.n / cn)
    gb = max(1, ceil(cg / op.share))
    mb = cm * min(cg, op.share)
    Tm, Tn, Tk = min(Tm, mb), min(Tn, cn), min(Tk, op.k)
    kt, nt, mt = ceil(op.k / R), ceil(cn / C), ceil(mb / Tm)
    col_tiles = ceil(cn / Tn)
    if order == "stream":
        need, a_rr, b_rr = 2 * (Tm * Tk + Tk * Tn) * b, col_tiles, mt
    elif order == "a_res":
        need, a_rr, b_rr = Tm * op.k * b + 2 * Tk * Tn * b, 1, mt
    else:
        need, a_rr, b_rr = op.k * Tn * b + 2 * Tm * Tk * b, col_tiles, 1
    outer = hw.dataflow == "outer_product"
    if outer:
        # An output block stays in the accumulator for its whole K, unless K is split into
        # L2 chunks wider than the accumulators hold: then each chunk's int32 partial sums
        # are added into C in L2 by the vector unit.
        ar, ac = accumulator_region(hw)
        chunks = ceil(op.k / Tk) if Tk < op.k and (Tm > ar or Tn > ac) else 1
        out_tile = Tm * Tn * (ACC_BYTES if chunks > 1 else b)
    else:
        out_tile = Tm * Tn * ACC_BYTES                 # int32 partial sums live in L2
    # doubled when the vector unit post-processes one tile while the array fills the next
    l2_used = need + out_tile * (2 if hw.vector_overlap else 1)
    if l2_used > hw.l2_bytes:
        return None
    stored = op.n_stored / op.n

    if outer:
        out_b = b if hw.array_writes_int8 else ACC_BYTES
        array = gb * outer_product_cycles(hw, prec, mb, cn, op.k, b, out_b, chunks) \
            + array_fill_cycles(hw)
    else:
        array = gb * nt * kt * array_cycles(hw, prec, mb, Tm) + array_fill_cycles(hw)
    if not hw.array_per_core:
        array *= active
    out_elems = gb * mb * cn
    vec = out_elems * stored * hw.vec["requant"]
    if op.act:                         # gated MLPs store half their columns
        kernel = "act" if op.n_stored < op.n else "act_lut"
        vec += out_elems * stored * hw.vec[kernel]
    if outer and chunks > 1:
        vec += out_elems * (chunks - 1) * hw.vec["partial_sum_add"]
    cycles = max(array, vec) if hw.vector_overlap else array + vec

    a_fill = gb * mb * op.k * b * a_rr
    b_fill = gb * op.k * cn * b * b_rr
    c_fill = out_elems * stored * b
    if outer:                                          # operands once per block, output once
        l2_to_array = (gb * outer_product_operand_bytes(hw, mb, cn, op.k, b) + c_fill
                       + out_elems * ACC_BYTES * 2 * (chunks - 1))
    else:                                              # inputs per column tile, partial sums
        l2_to_array = (gb * mb * op.k * b * nt + b_fill
                       + out_elems * ACC_BYTES * (2 * ceil(op.k / Tk) - 1))

    # L3 holds input activations first, then outputs, then weights / K-V (costs.py)
    A = op.groups * op.m * op.k * b
    B = ceil(op.groups / op.share) * op.k * op.n * b
    Cb = op.groups * op.m * op.n_stored * b
    a_mult = 1 if hw.ddr_broadcast else pn             # cores re-reading the same data
    b_mult = 1 if hw.ddr_broadcast else min(pm, op.m)
    ddr, l3_used = _matmul_ddr(op, hw, b, A, B, Cb, a_rr, b_rr, a_mult, b_mult)
    l3 = max(0.0, a_fill + b_fill + c_fill - ddr / active)

    times = {"compute": array, "vector": vec, "L2": l2_to_array / hw.l2_bw,
             "L3": l3 / hw.l3_bw}
    onchip = max(cycles, times["L2"], times["L3"]) / hw.freq
    ddr_t = ddr / hw.ddr_bw
    bound = "DDR" if ddr_t > onchip else max(times, key=times.get)
    return OpCost(combine(hw, onchip, ddr_t, ddr, active), ddr, bound, l2_used, l3_used,
                  onchip, ddr_t, hw.overlap)


def _matmul_candidates(op, hw, policy):
    for g in _grids(hw.cores):
        if not POLICIES[policy](op, g):
            continue
        pg, pm, pn = g
        mb = ceil(op.m / pm) * min(ceil(op.groups / pg), op.share)
        cn = min(op.n, ceil(ceil(op.n / hw.cols) / pn) * hw.cols)
        for Tm in sorted({t for t in TILE_M if t < mb} | {mb}):
            for Tn in sorted({hw.cols * x for x in TILE_MULT if hw.cols * x < cn} | {cn}):
                for Tk in sorted({hw.rows * x for x in TILE_MULT if hw.rows * x < op.k}
                                 | {op.k}):
                    for order in ORDERS:
                        yield g + (Tm, Tn, Tk, order)


# ---- attention ------------------------------------------------------------------------
def attn_footprint(hw, prec, mech, rows, keys, d, Bc, pingpong):
    """L2 bytes for one block of `rows` query rows. P overwrites S in place.
    Per buffer set: Q (rows x d), scores (rows x keys or Bc), output accumulator
    (rows x d, int32) and row max/sum; plus double-buffered K and V tiles."""
    b, n = hw.bytes(prec), (2 if pingpong else 1)
    cols = keys if mech == "regular" else Bc
    kv_tiles = 4 * (Bc if mech == "flash" else hw.cols) * d * b
    return n * rows * (d * b + cols * score_bytes(hw) + d * ACC_BYTES + 8) + kv_tiles


def regular_max_keys(hw, prec, d, rows=None, pingpong=True):
    """Longest key sequence for which regular attention fits L2 (block of `rows`)."""
    rows = rows or max(hw.min_rows, 1)
    fixed = attn_footprint(hw, prec, "regular", rows, 0, d, None, pingpong)
    return max(0, int((hw.l2_bytes - fixed) // ((2 if pingpong else 1) * rows * score_bytes(hw))))


def attention_cost(op, mp, hw, prec):
    pg, pm, ps, mech, Br, Bc, pp = mp
    b, C, v = hw.bytes(prec), hw.cols, hw.vec
    gkv = op.groups // op.share
    rows_all = op.mq * op.share                 # query heads sharing a KV head are stacked
    gk, cm, cs = ceil(gkv / pg), ceil(rows_all / pm), ceil(op.nk / ps)
    active = min(pg, gkv) * min(pm, rows_all) * min(ps, op.nk)
    rb = min(Br, cm)
    foot = attn_footprint(hw, prec, mech, rb, cs, op.d, Bc, pp)
    if foot > hw.l2_bytes:
        return None
    nrb = ceil(cm / Br)

    # Causal prefill: a row block needs keys only up to its last query (rows token-major,
    # row blocks dealt to cores round-robin so the load is balanced)
    frac = 1.0
    if op.causal and op.mq == op.nk:
        tokens = max(1, Br // op.share)
        blocks = ceil(rows_all / Br)
        frac = sum(min(op.nk, (i + 1) * tokens) for i in range(blocks)) / (blocks * op.nk)
    keys = cs * frac                            # average keys per row block on a core
    key_tiles = ceil(cs / C) * frac
    d_tiles = ceil(op.d / C)

    qk = attention_products(hw) - 1                 # Q.K^T passes
    outer = hw.dataflow == "outer_product"
    # Matrix array: Q @ K^T (K = d) and P @ V (K = keys)
    if outer:
        # Scores read out at the score width; O read out as int32 for the final division,
        # and once per key block under flash (it is rescaled outside the array)
        o_blocks = max(1.0, ceil(cs / Bc) * frac) if mech == "flash" else 1
        per_block = (qk * outer_product_cycles(hw, prec, rb, keys, op.d, b, score_bytes(hw))
                     + outer_product_cycles(hw, prec, rb, op.d, keys, b, ACC_BYTES,
                                            o_blocks))
        array = gk * nrb * per_block + array_fill_cycles(hw)
    else:                                           # d_tiles x key_tiles stationary tiles
        array = gk * (qk + 1) * d_tiles * key_tiles * array_cycles(hw, prec, cm, Br) \
            + array_fill_cycles(hw)
    if not hw.array_per_core:
        array *= active
    # Vector unit (kernels and their instruction counts are in costs.py)
    vec = gk * cm * keys * v["softmax"]                              # every score
    if mech == "flash":                                              # per key block
        pairs = gk * nrb * ceil(cs / Bc) * frac
        vec += pairs * rb * (op.d * v["flash_rescale"] + v["exp_row"])
    vec += gk * cm * op.d * v["attn_output"]                         # O / sum, int8
    if ps > 1:
        vec += gk * cm * op.d * (ps - 1) * v["split_merge"]          # merge key splits

    # Traffic into L2, and from L2 into the array
    q_fill = gk * cm * op.d * b
    kv_core = gk * cs * 2 * op.d * b
    kv_in_l2 = kv_core <= hw.l2_bytes - foot              # whole K/V slice stays in L2
    kv_passes = 1.0 if kv_in_l2 else max(1.0, nrb * frac)
    l2_used = foot + (kv_core if kv_in_l2 else 0)
    kv_fill = kv_core * kv_passes
    o_fill = gk * cm * op.d * b + (gk * cm * op.d * ACC_BYTES * ps if ps > 1 else 0)
    if outer:
        # O stays in the accumulator over all keys, except flash, which rescales it per block
        o_trips = ceil(cs / Bc) * frac if mech == "flash" else 0
        l2_to_array = gk * nrb * (qk * outer_product_operand_bytes(hw, rb, keys, op.d, b)
                                  + outer_product_operand_bytes(hw, rb, op.d, keys, b)
                                  + rb * op.d * 2 * ACC_BYTES * o_trips)
    else:
        l2_to_array = gk * nrb * (qk * (rb * op.d * b * key_tiles + keys * op.d * b)  # Q, K
                                  + rb * keys * b * d_tiles + keys * op.d * b         # P, V
                                  + rb * op.d * 2 * ACC_BYTES * key_tiles)            # O partials

    Q = op.groups * op.mq * op.d * b
    KV = gkv * op.nk * 2 * op.d * b
    kept, l3_used = l3_residency(hw, [("Q", Q), ("O", Q), ("KV", KV)])
    ddr = 0.0
    ddr += 0 if "Q" in kept else Q
    ddr += 0 if "O" in kept else Q
    if op.kv_kind == "cache" or "KV" not in kept:
        reread = 1.0 if ("KV" in kept or kv_in_l2) else kv_passes
        ddr += KV * reread * (1 if hw.ddr_broadcast else min(pm, rows_all))
    l3 = max(0.0, q_fill + kv_fill + o_fill - ddr / active)

    l2c, l3c = l2_to_array / hw.l2_bw, l3 / hw.l3_bw
    if pp and hw.vector_overlap:
        onchip_c = max(array, vec, l2c, l3c)
    else:
        onchip_c = max(array + vec, l2c, l3c)
    onchip = onchip_c / hw.freq
    ddr_t = ddr / hw.ddr_bw
    times = {"compute": array, "vector": vec, "L2": l2c, "L3": l3c}
    bound = "DDR" if ddr_t > onchip else max(times, key=times.get)
    return OpCost(combine(hw, onchip, ddr_t, ddr, active), ddr, bound, l2_used, l3_used,
                  onchip, ddr_t, hw.overlap)


def _attention_candidates(op, hw, policy, mechanism):
    rows_all = op.mq * op.share
    for g in _grids(hw.cores):
        if not POLICIES[policy](op, g):
            continue
        cm = ceil(rows_all / g[1])
        for mech in (("regular", "flash") if g[2] == 1 else ("flash",)):
            if mechanism != "auto" and mech != mechanism:
                continue
            for Br in sorted({t for t in ATTN_BR if t < cm} | {min(cm, ATTN_BR[-1])}):
                for Bc in ((None,) if mech == "regular" else ATTN_BC):
                    for pp in ((True, False) if hw.vector_overlap else (False,)):
                        yield g + (mech, Br, Bc, pp)


# ---- search and simulation --------------------------------------------------------------
def best_mapping(op, hw, prec, policy="best", mechanism=None):
    """Exhaustive search. Falls back to 'best', then to any attention mechanism."""
    mechanism = mechanism or hw.attention_mechanism
    if isinstance(op, Attention):
        cands, cost = _attention_candidates(op, hw, policy, mechanism), attention_cost
    else:
        cands, cost = _matmul_candidates(op, hw, policy), matmul_cost
    best = None
    for mp in cands:
        r = cost(op, mp, hw, prec)
        if r and (best is None or r[0] < best[1][0]):
            best = (mp, r)
    if best is None and policy != "best":
        return best_mapping(op, hw, prec, "best", mechanism)
    if best is None and mechanism != "auto":
        return best_mapping(op, hw, prec, policy, "auto")
    return best


def op_cost(op, hw, prec, mapping=None):
    """(seconds, DDR bytes, bound) for any operator."""
    if isinstance(op, MatMul):
        return matmul_cost(op, mapping, hw, prec)
    if isinstance(op, Attention):
        return attention_cost(op, mapping, hw, prec)
    b = hw.bytes(prec)
    if isinstance(op, Vector):
        t = op.elements * hw.vec[op.kind] / hw.cores / hw.freq
        return OpCost(t, 0.0, "vector", onchip=t)
    if isinstance(op, Gather):
        ddr = op.elements * b
        return OpCost(ddr / hw.ddr_bw + hw.ddr_lat, ddr, "DDR", ddr_s=ddr / hw.ddr_bw)
    if isinstance(op, Generic):
        units = hw.cores if hw.array_per_core else 1
        comp = op.macs / (hw.rows * hw.cols * hw.macs_pe[prec] * units * hw.freq)
        ddr = op.elements * b
        return OpCost(max(comp, ddr / hw.ddr_bw), ddr,
                      "compute" if comp > ddr / hw.ddr_bw else "DDR",
                      onchip=comp, ddr_s=ddr / hw.ddr_bw)
    raise TypeError(op)


def plan(stages, hw, prec, policy="best"):
    """Choose a mapping for every distinct MatMul and Attention (fixed in advance)."""
    mappings = {}
    for st in stages:
        for op, _ in st.ops:
            if isinstance(op, (MatMul, Attention)) and op not in mappings:
                found = best_mapping(op, hw, prec, policy)
                if found is None:
                    raise ValueError(f"No mapping of {op.name} fits L2")
                mappings[op] = found[0]
    return mappings


def _with_prefetch(r, early):
    """Operator time when `early` seconds of its DDR transfer happened before it started."""
    def core(c, d):
        return max(c, d) + (1 - r.ovl) * min(c, d)
    return r.time - core(r.onchip, r.ddr_s) + core(r.onchip, r.ddr_s - early)


def overlapped_loop(costs, hw, rounds=6):
    """Seconds for one turn of a repeating operator sequence (one layer) when each
    operator's DDR transfer may start during the operator before it (cyclically: the
    first operator of a layer prefetches during the last one of the previous layer).
    How much moves early is limited by DDR idle time during that previous operator
    (scaled by prefetch_overlap) and by the L3 room it leaves free."""
    n = len(costs)
    early = [0.0] * n
    times = [r.time for r in costs]
    room_l3 = hw.l3_bytes - L3_RESERVED_BYTES
    for _ in range(rounds):
        for i, r in enumerate(costs):
            prev = costs[i - 1]
            idle = max(0.0, times[i - 1] - (prev.ddr_s - early[i - 1])) * hw.overlap
            room = max(0.0, room_l3 - prev.l3) / hw.ddr_bw
            early[i] = min(r.ddr_s, idle, room) if n > 1 else 0.0
        times = [_with_prefetch(r, e) for r, e in zip(costs, early)]
    return sum(times)


def simulate(stages, hw, prec, mappings):
    """Total time per stage. The operators that repeat once per layer (the most frequent
    count in a stage) run as a loop with cross-operator prefetch (overlapped_loop); the
    others (embeddings, classifier) are costed on their own."""
    ms, ddr, per_stage = {}, 0.0, []
    for st in stages:
        costed = []
        for op, count in st.ops:
            r = op_cost(op, hw, prec, mappings.get(op))
            if r is None:          # mapping no longer fits (hardware changed): re-plan
                r = best_mapping(op, hw, prec)[1]
            costed.append((r, count))
            ddr += r.ddr * count * st.repeat
        layers = max(c for _, c in costed)
        loop = [r for r, c in costed if c == layers]
        t = layers * overlapped_loop(loop, hw) + sum(r.time * c for r, c in costed
                                                     if c != layers)
        t *= st.repeat
        ms[st.name] = ms.get(st.name, 0.0) + t * 1e3
        per_stage.append(t * 1e3)
    ms["total"] = sum(ms.values())
    ms["ddr_gb"] = ddr / 1e9
    ms["per_stage"] = per_stage                   # ms of each stage, in workload order
    return ms
