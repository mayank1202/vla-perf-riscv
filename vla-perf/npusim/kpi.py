"""Headline KPIs for VLA and LLM workloads, from simulated stage times.

The workload file's optional "kpi" block says how to read the stages:
  "type": "vla" or "llm" (default: vla if a stage is parallel_decode, llm if one is decode)
  "actions_per_inference": actions produced per inference (default: tokens of the
                           parallel_decode stage, else 1)
  "control_hz": robot control rate the actions are executed at (optional)
  "action_name": word used in the report (default "actions")

Stage roles come from their phase: prefill = perception / prompt processing,
parallel_decode = action head (diffusion / flow matching), decode = autoregressive tokens.
The prefill's last-token classifier emits the first token, so the time to the first token
is the prefill time, and a decode stage with repeat R produces R more tokens.
"""
from math import ceil

from .workload import Attention, MatMul


def _macs(stages):
    return sum(o.macs * c * st.repeat for st in stages for o, c in st.ops
               if isinstance(o, (MatMul, Attention)))


def compute(stages, result, meta, hw, prec, batch, spread=None):
    """Return [(label, value)] rows. result = simulate() output; spread = (p10, p50, p90)
    of total ms from the Monte Carlo, if run."""
    per = result["per_stage"]
    total = result["total"]
    phases = {}
    for st, ms in zip(stages, per):
        phases.setdefault(st.phase, []).append((st, ms))
    kind = meta.get("type") or ("vla" if "parallel_decode" in phases
                                else "llm" if "decode" in phases else "vla")
    prefill_ms = sum(ms for _, ms in phases.get("prefill", []))
    decode = phases.get("decode", [])
    decode_ms = sum(ms for _, ms in decode)
    decode_tokens = sum(st.repeat for st, _ in decode)
    step_ms = decode_ms / decode_tokens if decode_tokens else 0.0
    peak_macs = hw.cores * hw.rows * hw.cols * hw.macs_pe[prec] * hw.freq
    rows = []

    if kind == "llm":
        rows += [
            ("Time to first token (TTFT)", f"{prefill_ms:.1f} ms"),
            ("Time per output token (TPOT)", f"{step_ms:.1f} ms"),
            ("Tokens per second (TPS)", f"{batch * 1000 / step_ms:.2f}" if step_ms else "-"),
            (f"End-to-end, {decode_tokens + 1:.0f} tokens", f"{total / 1000:.2f} s"),
        ]
    else:
        name = meta.get("action_name", "actions")
        head = phases.get("parallel_decode", [])
        actions = meta.get("actions_per_inference") or max(
            (st.tokens for st, _ in head if isinstance(st.tokens, int)), default=1)
        hz = 1000 / total
        rows += [
            ("Observation-to-action latency", f"{total:.1f} ms"),
            ("  perception (vision + VLM prefill)", f"{prefill_ms:.1f} ms"),
            ("  action generation", f"{total - prefill_ms:.1f} ms"),
            ("Inference rate", f"{hz:.2f} Hz"),
            (f"{name.capitalize()} per inference", f"{actions}"),
            (f"{name.capitalize()} per second", f"{actions * hz * batch:.1f}"),
        ]
        if decode_tokens:
            rows += [("Time to first action token", f"{prefill_ms:.1f} ms"),
                     ("Action tokens per second", f"{batch * 1000 / step_ms:.1f}")]
        f = meta.get("control_hz")
        if f:
            horizon_ms = actions / f * 1000
            during = ceil(total / 1000 * f)
            rows += [
                (f"Chunk duration at {f:g} Hz control", f"{horizon_ms:.0f} ms"),
                ("Real-time margin (chunk / latency)",
                 f"{horizon_ms / total:.2f}x "
                 + ("keeps up" if horizon_ms >= total else "too slow: robot waits")),
                ("Control periods elapsed during one inference", f"{during}"),
            ]
    ddr_gb = result["ddr_gb"]
    rows += [
        ("DDR traffic per run", f"{ddr_gb:.2f} GB"),
        ("Average DDR bandwidth used",
         f"{ddr_gb / (total / 1000):.1f} GB/s ({100 * ddr_gb * 1e9 / (total / 1000) / hw.ddr_bw:.0f}%)"),
        ("Matrix utilization (MACs / peak)",
         f"{100 * _macs(stages) / (total / 1000 * peak_macs):.1f}%"),
    ]
    if batch > 1:
        rows.append(("Batch", f"{batch} (rates above include the batch)"))
    if spread:
        p10, p50, p90 = spread
        rows.append(("Latency range, Monte Carlo P10 / P50 / P90",
                     f"{p10:.1f} / {p50:.1f} / {p90:.1f} ms"))
    return kind, rows
