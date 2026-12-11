"""Workloads: any GenZ model (LLM, VLM, VLA, MoE) turned into hardware-neutral operators.

A workload JSON file lists stages; each stage runs one model in one phase. Extra model
definitions can be given in the same file. Nothing here depends on the hardware.
"""
import ast
import json
import math
import os
from dataclasses import dataclass, field

from GenZ.LLM_inference import decode_moddeling, parallel_decode_modeling, prefill_moddeling
from GenZ.Models.default_models import MODEL_DICT, ModelConfig

HERE = os.path.dirname(os.path.abspath(__file__))
_GENZ_SYSTEM = dict(system_name="B100", bits="bf16")   # used only to obtain shapes


@dataclass(frozen=True)
class MatMul:
    """groups independent (m x k) @ (k x n) products; `share` groups use the same B."""
    name: str
    groups: int
    m: int
    k: int
    n: int
    b_kind: str              # "weight" | "act" (produced on chip) | "cache" (KV from DDR)
    n_stored: int            # output columns written (gated MLPs store half)
    share: int = 1           # matrices that share one B (always 1 for weights)
    act: bool = False        # activation function applied to the stored output

    @property
    def macs(self):
        return self.groups * self.m * self.k * self.n


@dataclass(frozen=True)
class Attention:
    """Fused attention: scores, softmax and the weighted sum of V in one operator."""
    name: str
    groups: int              # batch x query heads
    share: int               # query heads per KV head (GQA/MQA)
    mq: int                  # query tokens
    nk: int                  # key tokens
    d: int                   # head dimension
    kv_kind: str             # "act" (computed in this stage) | "cache" (from DDR)
    causal: bool

    @property
    def macs(self):          # both products, full square (causal saving is in the mapper)
        return 2 * self.groups * self.mq * self.nk * self.d


@dataclass(frozen=True)
class Vector:
    name: str
    elements: int
    kind: str                # vector kernel name in costs.py


@dataclass(frozen=True)
class Gather:
    name: str
    elements: int            # e.g. token embedding lookup


@dataclass(frozen=True)
class Generic:
    """Operator types the mapper does not model in detail (roofline fallback)."""
    name: str
    macs: float
    elements: float


@dataclass
class Stage:
    name: str
    model: str
    phase: str
    repeat: float
    tokens: object = None                          # int or list, as in the workload file
    batch: int = 1
    ops: list = field(default_factory=list)       # [(op, count)]
    notes: list = field(default_factory=list)
    genz_macs: float = 0.0


def _moe_ops(cfg, tokens):
    """Experts as grouped matmuls, with the expected number of distinct active experts."""
    E, k = cfg.num_experts, cfg.expert_top_k
    D, fi = cfg.hidden_size, cfg.num_ffi
    Df = cfg.moe_intermediate_size or cfg.intermediate_size
    active = E * (1 - (1 - k / E) ** tokens)              # uniform routing
    groups = min(E, max(1, math.ceil(active - 1e-6)))
    m = math.ceil(tokens * k / groups)
    ops = [MatMul("experts up+gate", groups, m, D, Df * fi, "weight", Df, act=True),
           MatMul("experts down", groups, m, Df, D, "weight", D)]
    if getattr(cfg, "n_shared_experts", 0):
        # n_shared_experts shared experts, each shared_expert_intermediate_size wide
        Ds = cfg.shared_expert_intermediate_size * cfg.n_shared_experts
        ops += [MatMul("shared up+gate", 1, tokens, D, Ds * fi, "weight", Ds, act=True),
                MatMul("shared down", 1, tokens, Ds, D, "weight", D)]
    return ops, groups


def _parse(df, cfg, stage, causal):
    """GenZ operator table -> [(op, count)], handling any number of Repeat blocks."""
    out, mult, block, pending = [], 1, [], {}
    moe = cfg.num_experts > 1 and cfg.ffn_implementation == "default"

    def flush():
        nonlocal block
        down_k = {o.name: o.k for o in block if isinstance(o, MatMul)}.get("down")
        qkv = next((o for o in block if isinstance(o, MatMul) and o.name == "QKV"), None)
        for o in block:
            if o.name == "up+gate" and down_k:
                o = MatMul(o.name, o.groups, o.m, o.k, o.n, o.b_kind, down_k, act=True)
            out.append((o, mult))
        if qkv is not None:                       # two norms + residuals per layer
            out.append((Vector("norms", 2 * qkv.m * qkv.k, "norm"), mult))
        block = []

    for _, row in df.iterrows():
        name, typ, dim = row["Layer Name"], row["Op Type"], row["Dimension"]
        if typ == "Repeat":
            flush()
            mult = int(dim)
            continue
        if typ == "EndRepeat":
            flush()
            mult = 1
            continue
        if typ == "GEMM":
            (b, k, m), (n, _), _ = dim[0]
            rows = b * m
            if rows == 0 or n == 0:
                continue                          # unused experts, empty classifier
            if name == "embeddings":
                if k:
                    block.append(Gather("embeddings", rows * n))
                continue
            if moe and name in ("up+gate", "down"):
                if name == "up+gate":
                    gate = next(o for o in block if o.name == "Gate")
                    ops, groups = _moe_ops(cfg, gate.m)
                    block += ops
                    note = f"MoE re-modeled: {groups} of {cfg.num_experts} experts active"
                    if note not in stage.notes:
                        stage.notes.append(note)
                continue
            block.append(MatMul(name, 1, rows, k, n, "weight", n))
        elif typ in ("Logit", "Attend"):
            # GenZ lists scores (Logit) and output (Attend); fuse each pair into one operator
            suffix = name.split(" ", 1)[1] if " " in name else ""
            if typ == "Logit":
                (b, h, mq, d), (_, hkv, nk, _), _ = dim
                pending[suffix] = (b, h, hkv, mq, nk, d)
            else:
                b, h, hkv, mq, nk, d = pending.pop(suffix)
                block.append(Attention(("attention " + suffix).strip(), b * h, h // hkv,
                                       mq, nk, d, "cache" if suffix == "Pre" else "act",
                                       causal and suffix == ""))
        elif typ == "Sync":
            continue                              # single chip: no collectives
        else:
            block.append(Generic(name, row["Num ops (MFLOP)"] * 1e6 / 2,
                                 row["Total Data (MB)"] * 2 ** 20 / 2))
            note = f"{typ} operators use a roofline fallback"
            if note not in stage.notes:
                stage.notes.append(note)
    flush()
    return out


def _pack(ops):
    """Merge runs of one model over several inputs, as varlen (packed) kernels do:
    weight matmuls and vector work concatenate their rows; attention stays per input."""
    merged, order = {}, []
    for op, count in ops:
        if isinstance(op, MatMul) and op.b_kind == "weight":
            key = ("w", op.name, op.groups, op.k, op.n, op.n_stored, op.act, count)
        elif isinstance(op, Vector):
            key = ("v", op.name, op.kind, count)
        else:
            order.append((op, count))
            continue
        if key in merged:
            prev = merged[key]
            if isinstance(op, MatMul):
                merged[key] = MatMul(op.name, op.groups, prev.m + op.m, op.k, op.n,
                                     op.b_kind, op.n_stored, act=op.act)
            else:
                merged[key] = Vector(op.name, prev.elements + op.elements, op.kind)
        else:
            merged[key] = op
            order.append(key)
    return [(merged[x], x[-1]) if isinstance(x, tuple) and x[0] in ("w", "v") else x
            for x in order]


def _genz(s):
    model, batch = s["model"], s.get("batch", 1)
    phase = s.get("phase", "prefill")
    if phase == "prefill" and s.get("context"):
        # Prefill with a cached prefix: one QKV, attention over cached + new tokens
        return parallel_decode_modeling(
            model=model, batch_size=batch, input_tokens=s["context"] + s["tokens"],
            output_tokens_parallel=s["tokens"], self_attention=False,
            tensor_parallel=1, pipeline_parallel=1, **_GENZ_SYSTEM)
    if phase == "prefill":
        return prefill_moddeling(model=model, batch_size=batch, input_tokens=s["tokens"],
                                 **_GENZ_SYSTEM)
    if phase == "decode":
        return decode_moddeling(model=model, batch_size=batch, input_tokens=s["context"],
                                output_tokens=1, Bb=s.get("beam", 1), **_GENZ_SYSTEM)
    if phase == "parallel_decode":
        return parallel_decode_modeling(
            model=model, batch_size=batch, input_tokens=s["context"],
            output_tokens_parallel=s["tokens"], self_attention=s.get("self_attention", True),
            tensor_parallel=1, pipeline_parallel=1, **_GENZ_SYSTEM)
    raise ValueError(f"Unknown phase {phase!r}: use prefill, decode or parallel_decode")


def build_stage(s, batch=1):
    """`batch` multiplies the stage's own batch (e.g. cameras per observation)."""
    s = {**s, "batch": s.get("batch", 1) * batch}
    cfg = MODEL_DICT.get_model(s["model"])
    if cfg is None:
        raise ValueError(f"Unknown model {s['model']!r}")
    # repeat may be fractional: expected executions per step (e.g. cache misses)
    stage = Stage(s["name"], s["model"], s.get("phase", "prefill"), s.get("repeat", 1),
                  s.get("tokens"), s["batch"])
    if stage.phase == "prefill" and s.get("context"):
        stage.notes.append(f"{s['context']} cached prefix tokens reused")
    # Decoder prefill is causal; encoders (vision) and cached-context attention are not
    causal = s.get("causal", stage.phase == "prefill" and not s.get("context")
                   and cfg.num_encoder_layers == 0)
    # A list of token counts means several runs of the same model (e.g. image sizes)
    token_list = s["tokens"] if isinstance(s.get("tokens"), list) else [s.get("tokens")]
    for tokens in token_list:
        result = _genz({**s, "tokens": tokens})
        stage.ops += _parse(result["model_df"], cfg, stage, causal)
        stage.genz_macs += result["summary_table"]["MACs (MFLOP)"].iloc[0] / 2 * 1e6
    if s.get("packed") and len(token_list) > 1:
        stage.ops = _pack(stage.ops)
        stage.notes.append(f"{len(token_list)} inputs packed into one run "
                           "(weights read once, attention per input)")
    if stage.phase == "prefill" and not s.get("all_logits", False):
        batch = s.get("batch", 1)
        fixed = [(MatMul(o.name, o.groups, batch, o.k, o.n, o.b_kind, o.n_stored), c)
                 if isinstance(o, MatMul) and o.name == "classifier" else (o, c)
                 for o, c in stage.ops]
        if fixed != stage.ops:
            stage.ops = fixed
            stage.notes.append("classifier for the last token only (set all_logits to change)")
    return stage


def read_spec(name_or_path):
    """Workload JSON as a dict: a bundled name or a path. Returns (spec, path)."""
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(HERE, "workloads", name_or_path.removesuffix(".json") + ".json")
    with open(path, encoding="utf-8") as f:
        return json.load(f), path


# ---- workload options ----------------------------------------------------------------
# A workload may declare switches, e.g.
#   "options": {"wrist_camera": {"value": false, "label": "Wrist camera (second image)"}}
# and use them in stage fields as arithmetic, with true = 1 and false = 0:
#   "tokens": "256 + 256*wrist_camera + 24",  "repeat": "1 + wrist_camera"
# Override from the command line with --set workload.wrist_camera=true.
EXPR_KEYS = ("tokens", "repeat", "context", "batch")
_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b}


def _eval(text, names):
    """Arithmetic on numbers and option names only (+ - * / //, parentheses)."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(f"Not allowed in a workload expression: {text!r}")
    v = ev(ast.parse(text, mode="eval"))
    return int(v) if float(v).is_integer() else v


def option_values(spec, overrides=None):
    """{name: value} of a workload's options, defaults from the file, then overrides."""
    vals = {k: o.get("value", False) for k, o in spec.get("options", {}).items()}
    for k, v in (overrides or {}).items():
        if k not in vals:
            raise ValueError(f"Workload has no option {k!r}; it has: {', '.join(vals) or 'none'}")
        vals[k] = v
    return vals


def resolve_options(spec, overrides=None):
    """Copy of spec with option expressions in stage fields evaluated."""
    vals = option_values(spec, overrides)
    names = {k: int(v) if isinstance(v, bool) else v for k, v in vals.items()}
    def fix(v):
        if isinstance(v, str):
            return _eval(v, names)
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v
    out = dict(spec)
    out["stages"] = [{k: fix(v) if k in EXPR_KEYS else v for k, v in st.items()}
                     for st in spec["stages"]]
    if "options" in spec:
        out["options"] = {k: {**o, "value": vals[k]} for k, o in spec["options"].items()}
    return out


def workload_from_spec(spec, batch=1, default_name="workload", options=None):
    """Build stages from a workload dict. batch = observations processed together;
    options = overrides of the workload's declared options."""
    spec = resolve_options(spec, options)
    for model_name, kwargs in spec.get("models", {}).items():
        MODEL_DICT.add_model(ModelConfig(model=model_name, **kwargs))
    stages = [build_stage(s, batch) for s in spec["stages"]]
    meta = dict(spec.get("kpi", {}))
    if spec.get("options"):
        meta["options"] = {k: o["value"] for k, o in spec["options"].items()}
    return spec.get("name", default_name), stages, meta


def load_workload(name_or_path, batch=1, options=None):
    """batch = observations processed together (1 for a single robot); options =
    overrides of the workload's declared options."""
    spec, path = read_spec(name_or_path)
    return workload_from_spec(spec, batch, os.path.basename(path), options)
