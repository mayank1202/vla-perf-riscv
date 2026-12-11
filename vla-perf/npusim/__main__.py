"""Command line: python -m npusim --hw <hardware> --workload <workload> [options]

Examples (run from the folder that contains npusim/):
  python -m npusim --workload pi0
  python -m npusim --workload alpamayo2_edge --samples 500
  python -m npusim --workload qwen_moe_chat --set ddr.gb_per_s=80
  python -m npusim --workload pi0 --sweep cores=1,2,4,8 --sweep ddr.gb_per_s=40,80,160
Browser GUI: python -m npusim.gui
"""
import argparse
import csv
import json
import os

from . import api, costs
from .hardware import HERE, Hardware


def kv(items):
    return dict(item.split("=", 1) for item in items)


def _json_or_text(v):
    """true/false/numbers as JSON (any case), anything else as text."""
    try:
        return json.loads(v.lower() if v.lower() in ("true", "false") else v)
    except ValueError:
        return v


def print_fit(hw, prec):
    fit = api.fit_table(hw, prec)
    print(f"\nVector kernels on {hw.name} (costs.py), {hw.vector_bits}-bit vector:")
    print(costs.explain(hw))
    print(f"\nRegular attention on {hw.name}: longest key sequence N whose score row fits "
          f"L2 ({fit['l2_kb']:.0f} KB), block of {fit['rows']} query rows, "
          f"{costs.score_bytes(hw)}-byte scores, {prec}")
    print(f"  {'head dim d':<12}{'ping-pong':>12}{'single':>12}   (whole 128-key tiles)")
    for r in fit["table"]:
        a, b = r["pingpong"], r["single"]
        print(f"  {r['d']:<12}{a:>12}{b:>12}   {a // hw.cols * hw.cols:>6} / "
              f"{b // hw.cols * hw.cols}")
    print("  Longer sequences use flash attention (any length).")


def print_result(res):
    hw, wl = res["hardware"], res["workload"]
    print(f"\nHardware: {hw['name']}: {hw['cores']} cores at {hw['freq_ghz']:g} GHz, "
          f"{hw['array']} array{' per core' if hw['array_per_core'] else ' (shared)'}, "
          f"DDR {hw['ddr_gb_per_s']} GB/s")
    print(f"Workload: {wl['name']}, {res['precision']}, batch {res['batch']}")
    opts = wl["kpi"].get("options")
    if opts:
        print("  options: " + ", ".join(f"{k}={'on' if v is True else 'off' if v is False else v}"
                                        for k, v in opts.items())
              + "  (change with --set workload.NAME=true)")
    for st in wl["stages"]:
        print(f"  {st['name']:<12}{st['model']:<34}{st['phase']:<16}x{st['repeat']:<5.3g}"
              f"{st['gmac']:9.1f} GMAC")
        for note in st["notes"]:
            print(f"      note: {note}")
    print(f"  weights {wl['weights_gb']:.2f} GB (largest stage of each model; MoE prefill "
          f"may load every expert)")
    if wl["weights_over_capacity"]:
        print(f"  WARNING: weights exceed DDR capacity ({hw['ddr_capacity_gb']:.0f} GB)")

    names = res["stage_names"]
    print("\nNominal hardware values, total ms")
    print("  " + f"{'policy':<10}" + "".join(f"{n:>11}" for n in names) + f"{'total':>11}")
    for p, r in res["policies"].items():
        print("  " + f"{p:<10}" + "".join(f"{r['stages'][n]:11.1f}" for n in names)
              + f"{r['total']:11.1f}")
    print(f"  DDR traffic {res['ddr_gb']:.2f} GB: at least {res['ddr_floor_ms']:.0f} ms "
          f"at achievable bandwidth")
    print(f"  best plan without prefetch overlap: {res['no_prefetch_ms']:.1f} ms")

    pk = res["peaks"]
    print("\nPlan. Matmul: cores heads x tokens x channels, L2 tile m x n x k, loop order."
          "\n      Attention: cores KV-heads x rows x keys, rows x keys per block, mechanism"
          " (pp = ping-pong)"
          f"\n      L2 = peak per core (of {pk['l2_cap_kb']:.0f} KB); "
          f"L3 = tensors held in shared L3 (of {pk['l3_cap_kb']:.0f} KB)")
    for r in res["plan"]:
        flag = "  L3 OVER" if r["l3_over"] else ""
        print(f"  {r['stage']:<10}{r['op']:<17}{r['split']:<9}{r['tile']:<23}"
              f"{r['bound']:<8}{r['ms_per_op']:8.3f} ms/op  L2 {r['l2_kb']:5.0f} KB  "
              f"L3 {r['l3_kb']:6.0f} KB{flag}")
    if res["plan"]:
        print(f"  Peak L2 per core: {pk['l2_kb']:.0f} of {pk['l2_cap_kb']:.0f} KB "
              f"({pk['l2_op']}); peak L3: {pk['l3_kb']:.0f} of {pk['l3_cap_kb']:.0f} KB "
              f"({pk['l3_op']})"
              + (f"; {pk['l3_over']} operator(s) exceed L3" if pk["l3_over"] else ""))

    if "sweep" in res:
        sw = res["sweep"]
        keys, values = sw["keys"], sw["values"]
        print("\nWhat-if (re-planned for each point), total ms")
        print(f"  {keys[0]} \\ {keys[1] if len(keys) > 1 else ''}"
              + "".join(f"{v:>10}" for v in (values[1] if len(keys) > 1 else [])))
        for v0, row in zip(values[0], sw["grid"]):
            print(f"  {v0:<12}" + "".join(f"{t:10.1f}" for t in row))

    if "montecarlo" in res:
        mc = res["montecarlo"]
        print(f"\nMonte Carlo over {len(mc['fields'])} uncertain fields, {mc['samples']} "
              f"samples, plans fixed at nominal: total ms")
        print(f"  {'policy':<10}{'P10':>9}{'P50':>9}{'P90':>9}")
        for p, q in mc["policies"].items():
            print(f"  {p:<10}{q['p10']:9.1f}{q['p50']:9.1f}{q['p90']:9.1f}")
        if "reopt" in mc:
            ro = mc["reopt"]
            print(f"  re-planning each of {ro['samples']} samples gains "
                  f"{ro['median_pct']:.1f}% median, {ro['max_pct']:.1f}% max")
        print("\nSensitivity (median total, lowest vs highest third of each field)")
        for e in mc["sensitivity"][:6]:
            print(f"  {e['field']:<34}{e['low']:9.1f} -> {e['high']:.1f} ms")

    print(f"\nKPIs ({res['kpi']['kind'].upper()}, best plan, nominal values)")
    for label, value in res["kpi"]["rows"]:
        print(f"  {label:<47}{value}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hw", default="quad_riscv_npu", help="name in hardware/ or a path")
    ap.add_argument("--workload", help="name in workloads/ or a path")
    ap.add_argument("--precision", default="int8")
    ap.add_argument("--batch", type=int, default=1,
                    help="observations processed together (1 = one robot, lowest latency)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override hardware fields, e.g. cores=8 ddr.gb_per_s=80, or workload "
                         "options, e.g. workload.wrist_camera=true")
    ap.add_argument("--sweep", action="append", default=[], metavar="KEY=V1,V2",
                    help="nominal what-if grid (up to two keys)")
    ap.add_argument("--samples", type=int, default=1000, help="Monte Carlo samples (0: skip)")
    ap.add_argument("--reopt", type=int, default=50,
                    help="samples re-planned from scratch, to check a fixed plan is enough")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", help="write the per-operator plan to this file")
    ap.add_argument("--attention", choices=["auto", "regular", "flash"],
                    help="force an attention mechanism (default: hardware file, auto)")
    ap.add_argument("--fit", action="store_true",
                    help="print vector kernel costs and where regular attention fits L2")
    ap.add_argument("--list", action="store_true", help="list bundled files")
    args = ap.parse_args()

    if args.list:
        for folder in ("hardware", "workloads"):
            names = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, folder))
                           if f.endswith(".json"))
            print(f"{folder}: {', '.join(names)}")
        return

    sets = kv(args.set)
    wl_opts = {k.split(".", 1)[1]: _json_or_text(v)
               for k, v in sets.items() if k.startswith("workload.")}
    hw = Hardware.load(args.hw).replace(**{k: v for k, v in sets.items()
                                           if not k.startswith("workload.")})
    if args.attention:
        hw = hw.replace(**{"attention.mechanism": args.attention})
    if args.fit:
        print_fit(hw, args.precision)
        if not args.workload:
            return
    if not args.workload:
        ap.error("--workload is required")

    name, stages, meta = api.load_workload(args.workload, args.batch, wl_opts)
    sweep = [(s.split("=")[0], s.split("=")[1].split(",")) for s in args.sweep]
    res = api.run(hw, name, stages, meta, args.precision, args.batch, args.samples,
                  args.reopt, args.seed, sweep)
    print_result(res)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stage", "op", "cores_h_t_c", "tile_and_mechanism", "bound",
                        "ms_per_op", "ms_total", "l2_kb_per_core", "l3_kb"])
            for r in res["plan"]:
                w.writerow([r["stage"], r["op"], r["split"], r["tile"], r["bound"],
                            round(r["ms_per_op"], 4), round(r["ms_total"], 3),
                            round(r["l2_kb"], 1), round(r["l3_kb"], 1)])


if __name__ == "__main__":
    main()
