"""Chunked Muon for Poziomka, with AdamW for untagged parameters."""
from collections import defaultdict
import re

import torch
from torch.optim._functional import adamw


def tag_cmuon_parameter(name, param, head_dim):
    """Mark the matrix height to orthogonalize on Megatron's FP32 master weight."""
    module, _, weight = name.rpartition(".")
    projection = module.rsplit(".", 1)[-1]
    expert = module.endswith((".experts.linear_fc1", ".experts.linear_fc2"))
    if weight != "weight" and not (expert and re.fullmatch(r"weight[0-9]+", weight)):
        return
    if projection not in {"linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"}:
        return
    if param.ndim != 2:
        raise ValueError(f"{name}: expected a matrix, got {param.shape}")
    rows = param.shape[0]
    chunk_rows = rows
    if projection == "linear_qkv":
        chunk_rows = head_dim
    elif projection == "linear_fc1":
        if rows % 2:
            raise ValueError(f"{name}: SwiGLU needs two equal halves")
        chunk_rows = rows // 2
    if chunk_rows <= 0 or rows % chunk_rows:
        raise ValueError(f"{name}: cannot split {rows} rows into blocks of {chunk_rows}")
    param.cmuon_rows = chunk_rows


def newton_schulz(matrices):
    """Five quintic iterations on a batch of independent matrices."""
    x = matrices.float()
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.mT
    norms = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
    x = x / norms.masked_fill(norms == 0, 1)
    for _ in range(5):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return x.mT if transpose else x


class CMuonAdamW(torch.optim.Optimizer):
    def __init__(self, params, *, lr, weight_decay, betas, eps):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))

    def _step_adamw(self, params, group):
        moments, variances, steps = [], [], []
        for param in params:
            state = self.state[param]
            if not state:
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] = torch.tensor(0.0, device="cpu")
            moments.append(state["exp_avg"])
            variances.append(state["exp_avg_sq"])
            steps.append(state["step"])
        beta1, beta2 = group["betas"]
        adamw(params, [p.grad for p in params], moments, variances, [], steps,
              beta1=beta1, beta2=beta2, lr=group["lr"], weight_decay=group["weight_decay"],
              eps=group["eps"], amsgrad=False, maximize=False)

    def _step_muon(self, entries, rows):
        # Pack gradients once. Form Nesterov directions in the stack without
        # modifying gradients or allocating an extra stack of momentum tensors.
        directions = torch.stack([p.grad for p, _ in entries])
        for direction, (param, _) in zip(directions.unbind(), entries):
            state = self.state[param]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(param)
            momentum = state["momentum_buffer"]
            momentum.mul_(0.95).add_(param.grad)
            direction.add_(momentum, alpha=0.95)
        cols = directions.shape[-1]
        updates = newton_schulz(directions.view(-1, rows, cols)).reshape_as(directions)
        scale = 0.2 * max(rows, cols) ** 0.5
        for update, (param, group) in zip(updates.unbind(), entries):
            lr = group["lr"]
            param.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr * scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        buckets = defaultdict(list)
        for group in self.param_groups:
            adam_params = []
            for param in group["params"]:
                if param.grad is None:
                    continue
                rows = getattr(param, "cmuon_rows", None)
                if rows is None:
                    adam_params.append(param)
                else:
                    buckets[param.device, param.shape, rows].append((param, group))
            if adam_params:
                self._step_adamw(adam_params, group)
        for (_, _, rows), entries in buckets.items():
            self._step_muon(entries, rows)
        return loss
