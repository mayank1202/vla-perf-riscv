"""Hardware description, loaded from a JSON file. Knows nothing about models."""
import copy
import json
import math
import os

from . import costs

HERE = os.path.dirname(os.path.abspath(__file__))
PRECISION_BYTES = {"int4": 0.5, "int8": 1, "fp8": 1, "fp16": 2, "bf16": 2, "fp32": 4}


def _parse(value):
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


class Hardware:
    """Wraps the JSON spec; derived fields are cached for the cost model."""

    def __init__(self, spec):
        self.spec = copy.deepcopy(spec)
        s = self.spec
        # Defaults, written into the spec so --set and the Monte Carlo can address them
        s["array"].setdefault("min_rows_per_pass", 0)
        s["array"].setdefault("writes_int8", False)
        s["array"].setdefault("dataflow", "weight_stationary")
        s["array"].setdefault("accumulator_blocks", 1)
        s["vector"].setdefault("overlaps_matrix", False)
        s.setdefault("attention", {}).setdefault("mechanism", "auto")
        c = s.setdefault("costs", {})                     # assumptions from costs.py
        for key, (nominal, _, _) in costs.ASSUMPTIONS.items():
            c.setdefault(key, nominal)
        att = s["attention"]
        self.name = s.get("name", "unnamed")
        self.freq = s["freq_ghz"] * 1e9
        self.cores = int(s["cores"])
        a = s["array"]
        self.rows, self.cols = int(a["rows"]), int(a["cols"])
        self.array_per_core = bool(a.get("per_core", True))
        self.macs_pe = a["macs_per_pe_per_cycle"]           # precision -> MACs/PE/cycle
        self.min_rows = a["min_rows_per_pass"]              # rows needed to hide tile loads
        self.array_writes_int8 = bool(a["writes_int8"])      # output path requantizes
        self.dataflow = a["dataflow"]
        if self.dataflow not in ("weight_stationary", "outer_product"):
            raise ValueError("array.dataflow must be weight_stationary or outer_product")
        self.acc_blocks = max(1, int(a["accumulator_blocks"]))  # rows x cols int32 blocks held
        v = s["vector"]
        self.vector_bits = v["bits"]
        self.vector_overlap = bool(v["overlaps_matrix"])
        self.attention_mechanism = att["mechanism"]
        if self.attention_mechanism not in ("auto", "regular", "flash"):
            raise ValueError("attention.mechanism must be auto, regular or flash")
        self.l2_bytes = s["l2"]["kb"] * 1024
        self.l2_bw = s["l2"]["bytes_per_cycle"]
        self.l3_bytes = s["l3"]["kb"] * 1024
        self.l3_bw = s["l3"]["bytes_per_cycle"]
        d = s["ddr"]
        self.ddr_bw = d["gb_per_s"] * 1e9 * d["efficiency"]  # achievable bytes/s
        self.ddr_lat = d["latency_ns"] * 1e-9
        self.ddr_capacity = d.get("capacity_gb", math.inf) * 1e9
        self.ddr_broadcast = bool(d.get("broadcast_via_l3", True))
        self.overlap = s["prefetch_overlap"]
        self.costs = s["costs"]
        self.vec = costs.vector_cycles_per_element(self)    # kernel -> cycles per element
        self.uncertain = dict(s.get("uncertain", {}))
        for key, (_, lo, hi) in costs.ASSUMPTIONS.items():
            self.uncertain.setdefault(f"costs.{key}", [lo, hi])

    @classmethod
    def load(cls, name_or_path):
        path = name_or_path
        if not os.path.exists(path):
            path = os.path.join(HERE, "hardware", name_or_path.removesuffix(".json") + ".json")
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def get(self, key):
        node = self.spec
        for part in key.split("."):
            node = node[part]
        return node

    def replace(self, **changes):
        """Return a copy with dotted keys changed, e.g. replace(**{"ddr.gb_per_s": 80})."""
        spec = copy.deepcopy(self.spec)
        for key, value in changes.items():
            node, parts = spec, key.split(".")
            for part in parts[:-1]:
                node = node[part]
            if parts[-1] not in node:
                raise KeyError(f"Unknown hardware field {key!r}")
            node[parts[-1]] = _parse(value)
        return Hardware(spec)

    def sample(self, rng):
        """Draw every 'uncertain' field: log-uniform for wide positive ranges."""
        draws = {}
        for key, (lo, hi) in self.uncertain.items():
            if lo > 0 and hi / lo >= 4:
                draws[key] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                draws[key] = rng.uniform(lo, hi)
        return self.replace(**draws), draws

    def bytes(self, precision):
        if precision not in self.macs_pe:
            raise ValueError(f"{self.name} has no {precision} matrix support; "
                             f"available: {list(self.macs_pe)}")
        return PRECISION_BYTES[precision]
