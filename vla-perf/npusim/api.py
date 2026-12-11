"""Programmatic interface: run a simulation and get plain, JSON-ready data back.

Used by the command line (__main__.py) and the browser GUI (gui/). Example:

    from npusim import api
    hw = api.Hardware.load("quad_riscv_npu")
    name, stages, meta = api.load_workload("pi0")
    result = api.run(hw, name, stages, meta, samples=500)
    print(result["kpi"]["rows"])
"""
import json
import os
import random
import time

from . import kpi
from .hardware import HERE, Hardware
from .mapper import POLICIES, op_cost, plan, regular_max_keys, simulate
from .workload import Attention, MatMul, load_workload, read_spec, workload_from_spec

__all__ = ["Hardware", "load_workload", "read_spec", "workload_from_spec", "bundled",
           "flat_fields", "fit_table", "run"]


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def bundled():
    """Bundled hardware and workload files: {"hardware": {name: spec}, "workloads": {...}}.
    Hardware specs come back normalized (defaults and cost assumptions filled in)."""
    out = {}
    for folder in ("hardware", "workloads"):
        out[folder] = {}
        for f in sorted(os.listdir(os.path.join(HERE, folder))):
            if f.endswith(".json"):
                with open(os.path.join(HERE, folder, f), encoding="utf-8") as fh:
                    spec = json.load(fh)
                out[folder][f[:-5]] = Hardware(spec).spec if folder == "hardware" else spec
    return out


def flat_fields(spec, prefix=""):
    """Dotted names of the numeric and boolean fields of a hardware spec (sweepable)."""
    fields = []
    for key, value in spec.items():
        if key in ("uncertain", "notes", "name"):
            continue
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            fields += flat_fields(value, name + ".")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            fields.append(name)
    return fields


def fit_table(hw, prec, dims=(64, 72, 80, 96, 128, 160, 192, 256)):
    """Longest key sequence for regular attention, per head dimension."""
    rows = max(hw.min_rows, 1)
    return {"rows": rows, "l2_kb": hw.l2_bytes / 1024,
            "table": [{"d": d, "pingpong": regular_max_keys(hw, prec, d, rows, True),
                       "single": regular_max_keys(hw, prec, d, rows, False)} for d in dims]}


def _stage_summary(stages, hw, prec):
    per_model, out = {}, []
    for st in stages:
        macs = sum(o.macs * c for o, c in st.ops if isinstance(o, (MatMul, Attention)))
        unique = {(o.name, o.k, o.n, o.groups): o.k * o.n * o.groups * c
                  for o, c in st.ops if isinstance(o, MatMul) and o.b_kind == "weight"}
        per_model[st.model] = max(per_model.get(st.model, 0.0),
                                  sum(unique.values()) * hw.bytes(prec))
        note = list(st.notes)
        if not st.notes and st.genz_macs and abs(macs / st.genz_macs - 1) > 0.01:
            note.append(f"GenZ counts {st.genz_macs / 1e9:.1f} GMAC (embeddings excluded here)")
        out.append({"name": st.name, "model": st.model, "phase": st.phase,
                    "repeat": st.repeat, "gmac": macs * st.repeat / 1e9, "notes": note})
    return out, sum(per_model.values())


def _plan_rows(stages, hw, prec, mappings):
    rows, index = [], {}
    for st in stages:
        for op, count in st.ops:
            if not isinstance(op, (MatMul, Attention)):
                continue
            mp = mappings[op]
            r = op_cost(op, hw, prec, mp)
            key = (st.name, op.name)
            if key in index:                       # same operator again (e.g. image list)
                rows[index[key]]["ms_total"] += r.time * count * st.repeat * 1e3
                continue
            if isinstance(op, Attention):
                kind, split = "attention", f"{mp[0]}x{mp[1]}x{mp[2]}"
                tile = f"{mp[4]}x{mp[5] or op.nk} {mp[3]}{' pp' if mp[6] else ''}"
            else:
                kind, split = "matmul", f"{mp[0]}x{mp[1]}x{mp[2]}"
                tile = f"{mp[3]}x{mp[4]}x{mp[5]} {mp[6]}"
            index[key] = len(rows)
            rows.append({"stage": st.name, "op": op.name, "kind": kind, "split": split,
                         "tile": tile, "bound": r.bound, "ms_per_op": r.time * 1e3,
                         "ms_total": r.time * count * st.repeat * 1e3,
                         "l2_kb": r.l2 / 1024, "l3_kb": r.l3 / 1024,
                         "l3_over": r.l3 > hw.l3_bytes})
    return rows


def run(hw, name, stages, meta, prec="int8", batch=1, samples=0, reopt=0, seed=0,
        sweep=None):
    """Plan, simulate and report. sweep = [(dotted_key, [values]), ...] (up to two keys).
    Returns a dict of plain data (see the keys below)."""
    t0 = time.time()
    hw.bytes(prec)                                 # fails early on unsupported precision
    stage_info, weights = _stage_summary(stages, hw, prec)
    names = list(dict.fromkeys(st.name for st in stages))

    plans = {p: plan(stages, hw, prec, p) for p in POLICIES}
    policies = {}
    for p, mp in plans.items():
        r = simulate(stages, hw, prec, mp)
        policies[p] = {"stages": {n: r[n] for n in names}, "total": r["total"]}
    best = simulate(stages, hw, prec, plans["best"])
    no_prefetch = simulate(stages, hw.replace(prefetch_overlap=0), prec, plans["best"])

    rows = _plan_rows(stages, hw, prec, plans["best"])
    peaks = {"l2_cap_kb": hw.l2_bytes / 1024, "l3_cap_kb": hw.l3_bytes / 1024}
    if rows:
        top2 = max(rows, key=lambda r: r["l2_kb"])
        top3 = max(rows, key=lambda r: r["l3_kb"])
        peaks.update(l2_kb=top2["l2_kb"], l2_op=f"{top2['stage']} {top2['op']}",
                     l3_kb=top3["l3_kb"], l3_op=f"{top3['stage']} {top3['op']}",
                     l3_over=sum(r["l3_over"] for r in rows))

    result = {
        "hardware": {"name": hw.name, "cores": hw.cores, "freq_ghz": hw.freq / 1e9,
                     "array": f"{hw.rows}x{hw.cols}", "array_per_core": hw.array_per_core,
                     "ddr_gb_per_s": hw.get("ddr.gb_per_s"),
                     "ddr_capacity_gb": hw.ddr_capacity / 1e9},
        "workload": {"name": name, "kpi": meta, "stages": stage_info, "weights_gb": weights / 1e9,
                     "weights_over_capacity": weights > hw.ddr_capacity},
        "precision": prec, "batch": batch, "stage_names": names,
        "policies": policies, "plan": rows, "peaks": peaks,
        "ddr_gb": best["ddr_gb"], "ddr_floor_ms": best["ddr_gb"] * 1e9 / hw.ddr_bw * 1e3,
        "no_prefetch_ms": no_prefetch["total"],
        "fit": fit_table(hw, prec),
    }

    # Monte Carlo over the uncertain hardware fields and cost assumptions
    spread = None
    if samples and hw.uncertain:
        rng = random.Random(seed)
        draws = [hw.sample(rng) for _ in range(samples)]
        totals = {p: [simulate(stages, h, prec, plans[p])["total"] for h, _ in draws]
                  for p in plans}
        mc = {"samples": samples, "fields": sorted(hw.uncertain),
              "policies": {p: {"p10": pct(t, .1), "p50": pct(t, .5), "p90": pct(t, .9)}
                           for p, t in totals.items()}}
        b = totals["best"]
        lo, hi = min(b), max(b)
        bins = 24
        width = (hi - lo) / bins or 1.0
        counts = [0] * bins
        for x in b:
            counts[min(bins - 1, int((x - lo) / width))] += 1
        mc["hist"] = {"lo": lo, "width": width, "counts": counts}
        n = min(reopt, samples)
        if n:
            gaps = [simulate(stages, h, prec, plans["best"])["total"]
                    / simulate(stages, h, prec, plan(stages, h, prec))["total"] - 1
                    for h, _ in draws[:n]]
            mc["reopt"] = {"samples": n, "median_pct": 100 * pct(gaps, .5),
                           "max_pct": 100 * max(gaps)}
        effects = []
        for key in hw.uncertain:
            order = sorted(range(len(draws)), key=lambda i: draws[i][1][key])
            third = max(1, len(order) // 3)
            lo_t = pct([b[i] for i in order[:third]], .5)
            hi_t = pct([b[i] for i in order[-third:]], .5)
            effects.append({"field": key, "low": lo_t, "high": hi_t})
        mc["sensitivity"] = sorted(effects, key=lambda e: -abs(e["high"] - e["low"]))
        result["montecarlo"] = mc
        spread = (mc["policies"]["best"]["p10"], mc["policies"]["best"]["p50"],
                  mc["policies"]["best"]["p90"])

    # What-if sweep, re-planned at every point
    if sweep:
        keys = [k for k, _ in sweep][:2]
        values = [list(v) for _, v in sweep][:2]
        if len(keys) == 1:
            values.append([None])
        grid = []
        for v0 in values[0]:
            row = []
            for v1 in values[1]:
                changes = {keys[0]: v0, **({keys[1]: v1} if v1 is not None else {})}
                h = hw.replace(**changes)
                row.append(simulate(stages, h, prec, plan(stages, h, prec))["total"])
            grid.append(row)
        result["sweep"] = {"keys": keys, "values": values if len(keys) > 1 else values[:1],
                           "grid": grid}

    kind, kpi_rows = kpi.compute(stages, best, meta, hw, prec, batch, spread)
    result["kpi"] = {"kind": kind, "rows": kpi_rows}
    result["elapsed_s"] = time.time() - t0
    return result
