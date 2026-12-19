"""Shared code for Family C students (tiny trained capacity on Qwen3-0.6B).

Used by local_runs/train_lora.py (training) and by the Kaggle eval notebook (merging + vLLM eval).
No peft dependency: a minimal LoRA wrapper that supports several experts selected by a per-token role mask.

Architectures
  lora  : LoRA on q,k,v,o,gate,up,down of every layer (C0, C1, randwin control, C5/C6 SFT)
  loop  : layers LOOP_LO..LOOP_HI run twice; pass 2 uses new layer objects that SHARE base weights with pass 1
          but have their own LoRA (Relaxed-Recursive-Transformer construction; C2). rank 0 = weight-tied loop.
  roles : two LoRA experts on every projection; a per-token role mask picks the expert (C3).
"""
import copy
import math

import torch
import torch.nn as nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Route:
    """Global per-token expert index for 'roles' models: LongTensor [B, T] or None (expert 0)."""
    mask = None


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, n_experts: int = 1):
        super().__init__()
        self.base = base
        self.r, self.n = r, n_experts
        self.scale = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(n_experts, r, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(n_experts, base.out_features, r, device=dev))
        for e in range(n_experts):
            nn.init.kaiming_uniform_(self.A.data[e], a=math.sqrt(5))

    def delta(self, x, e):
        A = self.A[e].to(x.dtype)
        B = self.B[e].to(x.dtype)
        return (x @ A.t()) @ B.t() * self.scale

    def forward(self, x):
        y = self.base(x)
        if self.n == 1:
            return y + self.delta(x, 0)
        m = Route.mask
        if m is None:
            return y + self.delta(x, 0)
        out = y
        for e in range(self.n):
            w = (m == e).to(x.dtype).unsqueeze(-1)
            if w.shape[1] != x.shape[1]:  # generation step: route mask holds the last position only
                w = w[:, -x.shape[1]:]
            out = out + w * self.delta(x, e)
        return out

    @torch.no_grad()
    def merged_weight(self, e=0):
        return self.base.weight.data.float() + (self.B[e].float() @ self.A[e].float()) * self.scale


def _wrap_layer(layer, r, alpha, n_experts):
    mods = []
    for parent in (layer.self_attn, layer.mlp):
        for name in TARGETS:
            if hasattr(parent, name):
                lin = getattr(parent, name)
                w = LoRALinear(lin, r, alpha, n_experts)
                setattr(parent, name, w)
                mods.append(w)
    return mods


def _tie_copy(layer, new_idx):
    """New decoder layer object sharing every base parameter with `layer`, with its own layer_idx (own KV slot)."""
    new = copy.deepcopy(layer)
    src = dict(layer.named_parameters())
    for name, _ in list(new.named_parameters()):
        *path, leaf = name.split(".")
        mod = new
        for p in path:
            mod = getattr(mod, p)
        mod._parameters[leaf] = src[name]
    new.self_attn.layer_idx = new_idx
    return new


def build(model, arch="lora", rank=8, alpha=16, loop_lo=10, loop_hi=17, n_experts=2):
    """Freeze the base model and attach the student modules in place. Returns list of LoRALinear modules."""
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    layers = model.model.layers
    if arch == "loop":
        n0 = len(layers)
        copies = [_tie_copy(layers[i], n0 + j) for j, i in enumerate(range(loop_lo, loop_hi + 1))]
        order = list(layers[: loop_hi + 1]) + copies + list(layers[loop_hi + 1:])
        # attention modules index the KV cache by layer_idx: give every position in the new order its own slot
        for k, lay in enumerate(order):
            lay.self_attn.layer_idx = k
        model.model.layers = nn.ModuleList(order)
        lt = list(cfg.layer_types)
        cfg.layer_types = lt[: loop_hi + 1] + lt[loop_lo: loop_hi + 1] + lt[loop_hi + 1:]
        cfg.num_hidden_layers = len(order)
        cfg.loop_spec = [loop_lo, loop_hi]
    mods = []
    if rank > 0:
        ne = n_experts if arch == "roles" else 1
        for lay in model.model.layers:
            mods += _wrap_layer(lay, rank, alpha, ne)
    return mods


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if k.endswith(".A") or k.endswith(".B")}


def n_trainable(model):
    return sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)


@torch.no_grad()
def merge_to_plain(model, expert=0):
    """Return a plain HF model (state dict + config) with LoRA merged, loop layers materialised as real layers.
    Only for arch lora/loop (roles needs per-token routing and is evaluated with HF)."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith(".A") or k.endswith(".B"):
            continue
        sd[k.replace(".base.weight", ".weight").replace(".base.bias", ".bias")] = v
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            sd[name + ".weight"] = m.merged_weight(expert).to(m.base.weight.dtype)
    return sd


def line_roles(tok, ids, prompt_len):
    """Rule labels for C3: token -> 1 if the line it belongs to (in the generated part) contains '=', else 0.
    The role of a line is the role used for every token of that line (teacher forcing)."""
    roles = [0] * len(ids)
    text_pieces = [tok.decode([t]) for t in ids[prompt_len:]]
    start = 0
    cur = []
    for j, piece in enumerate(text_pieces):
        cur.append(j)
        if "\n" in piece or j == len(text_pieces) - 1:
            line = "".join(text_pieces[k] for k in cur)
            r = 1 if "=" in line else 0
            for k in cur:
                roles[prompt_len + k] = r
            cur = []
    return roles
