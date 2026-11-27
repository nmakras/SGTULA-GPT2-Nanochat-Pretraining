"""
A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
Two versions are provided (MuonAdamW, DistMuonAdamW), for single GPU and distributed.

Addapted from: https://github.com/KellerJordan/modded-nanogpt
Further contributions from @karpathy and @chrisjmccormick.

Edit: Extended with plain Muon (muon_adamw_plain), AdamWOnly (adamw_only),
and stacked compiled Theopoula / TULA optimizers (tula_fused, tula_adamw_fused).
"""

import math

import torch
import torch._dynamo
import torch.distributed as dist
from torch import Tensor
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.optim.optimizer import Optimizer

from nanochat.common import COMPUTE_DTYPE

# Raise Dynamo cache cap so per-bucket (K, *shape) specializations in stacked kernels never hit the default cap of 8.
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)

# -----------------------------------------------------------------------------
"""
Good old AdamW optimizer, fused kernel.
https://arxiv.org/abs/1711.05101
"""

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(
    p: Tensor,              # (32768, 768) - parameter tensor
    grad: Tensor,           # (32768, 768) - gradient, same shape as p
    exp_avg: Tensor,        # (32768, 768) - first moment, same shape as p
    exp_avg_sq: Tensor,     # (32768, 768) - second moment, same shape as p
    step_t: Tensor,         # () - 0-D CPU tensor, step count
    lr_t: Tensor,           # () - 0-D CPU tensor, learning rate
    beta1_t: Tensor,        # () - 0-D CPU tensor, beta1
    beta2_t: Tensor,        # () - 0-D CPU tensor, beta2
    eps_t: Tensor,          # () - 0-D CPU tensor, epsilon
    wd_t: Tensor,           # () - 0-D CPU tensor, weight decay
) -> None:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update
    All in one compiled graph to eliminate Python overhead between ops.
    The 0-D CPU tensors avoid recompilation when hyperparameter values change.
    """
    # Weight decay (decoupled, applied before the update)
    p.mul_(1 - lr_t * wd_t)
    # Update running averages (lerp_ is cleaner and fuses well)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    # Bias corrections
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # Compute update and apply
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)

# -----------------------------------------------------------------------------
"""
Muon optimizer adapted and simplified from modded-nanogpt.
https://github.com/KellerJordan/modded-nanogpt

Background:
Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
zero even beyond the point where the iteration no longer converges all the way to one everywhere
on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
performance at all relative to UV^T, where USV^T = G is the SVD.

Here, an alternative to Newton-Schulz iteration with potentially better convergence properties:
Polar Express Sign Method for orthogonalization.
https://arxiv.org/pdf/2505.16932
by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.

NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Uses a single fused kernel for the momentum -> polar_express -> variance_reduction -> update step
- Makes no assumptions about model architecture (e.g. that attention weights are fused into QKVO format)
"""

# Coefficients for Polar Express (computed for num_iters=5, safety_factor=2e-2, cushion=2)
# From https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    momentum_t: Tensor,             # () - 0-D CPU tensor, momentum coefficient
    lr_t: Tensor,                   # () - 0-D CPU tensor, learning rate
    wd_t: Tensor,                   # () - 0-D CPU tensor, weight decay
    beta2_t: Tensor,                # () - 0-D CPU tensor, beta2 for second moment
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
) -> None:
    """
    Fused Muon step: momentum -> polar_express -> variance_reduction -> cautious_update
    All in one compiled graph to eliminate Python overhead between ops.
    Some of the constants are 0-D CPU tensors to avoid recompilation when values change.
    """

    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # Polar express
    # Cast to bf16 for speed when available; skip cast otherwise (fp16 is unstable here due to limited exponent range)
    X = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1): # Tall matrix
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else: # Wide matrix (original math)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X

    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused_plain(
    stacked_grads: Tensor,
    stacked_params: Tensor,
    momentum_buffer: Tensor,
    momentum_t: Tensor,
    lr_t: Tensor,
    wd_t: Tensor,
    ns_steps: int,
) -> None:
    """
    Plain Muon step (no NorMuon variance reduction, standard decoupled weight decay).
    Selected by optimizer_type='muon_adamw_plain'.
    """
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    X = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X

    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    stacked_params.sub_(lr * g + lr * wd * stacked_params)


# -----------------------------------------------------------------------------
# Single GPU version of the MuonAdamW optimizer.
# Used mostly for reference, debugging and testing.

class MuonAdamW(torch.optim.Optimizer):
    """
    Combined optimizer: Muon for 2D matrix params, AdamW for others, single GPU version.
    """
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group: dict) -> None:
        for p in group['params']:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]

            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            exp_avg = state['exp_avg']
            exp_avg_sq = state['exp_avg_sq']
            state['step'] += 1

            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])

            adamw_step_fused(
                p, grad, exp_avg, exp_avg_sq,
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

    def _step_muon(self, group: dict) -> None:
        params: list[Tensor] = group['params']
        if not params:
            return

        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype

        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        momentum_buffer = state["momentum_buffer"]

        if group["beta2"] is not None and "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)

        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])

        # Route single-GPU plain Muon (beta2=None) to muon_step_fused_plain to match DistMuonAdamW.
        if group["beta2"] is not None:
            self._muon_beta2_t.fill_(group["beta2"])
            muon_step_fused(
                stacked_grads, stacked_params, momentum_buffer, state["second_momentum_buffer"],
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], red_dim,
            )
        else:
            muon_step_fused_plain(
                stacked_grads, stacked_params, momentum_buffer,
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                group["ns_steps"],
            )

        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")


# -----------------------------------------------------------------------------
# Distributed version of the MuonAdamW optimizer.
# Used for training on multiple GPUs.

class DistMuonAdamW(torch.optim.Optimizer):
    """
    Combined distributed optimizer: Muon for 2D matrix params, AdamW for others.
    Shards optimizer state across ranks (ZeRO-2 style) using 3-phase async communication.
    """
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        param_infos = {}
        for p in group['params']:
            grad = p.grad
            if p.numel() < 1024:
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                assert grad.shape[0] % world_size == 0, f"AdamW reduce_scatter requires shape[0] ({grad.shape[0]}) divisible by world_size ({world_size})"
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        params = group['params']
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        grad_stack = torch.stack([p.grad for p in params])
        stacked_grads = torch.empty(padded_num_params, *shape, dtype=dtype, device=device)
        stacked_grads[:len(params)].copy_(grad_stack)
        if len(params) < padded_num_params:
            stacked_grads[len(params):].zero_()

        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()

        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            pinfo['future'].wait()
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]

            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1

            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(
                p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if group["beta2"] is not None and "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)

        if num_owned > 0:
            owned_params = [params[start_idx + i] for i in range(num_owned)]
            stacked_owned = torch.stack(owned_params)

            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])

            if group["beta2"] is not None:
                self._muon_beta2_t.fill_(group["beta2"])
                muon_step_fused(
                    grad_chunk[:num_owned], stacked_owned,
                    state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                    self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                    group["ns_steps"], red_dim,
                )
            else:
                muon_step_fused_plain(
                    grad_chunk[:num_owned], stacked_owned,
                    state["momentum_buffer"][:num_owned],
                    self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                    group["ns_steps"],
                )
            updated_params[:num_owned].copy_(stacked_owned)

        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()

        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _finish_gathers(self, gather_list: list) -> None:
        for info in gather_list:
            info["future"].wait()
            if info["params"] is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))

    @torch.no_grad()
    def step(self):
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, rank)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        self._finish_gathers(gather_list)


# -----------------------------------------------------------------------------
# Shared multi-GPU gradient-sync base wrapper for non-DistMuonAdamW optimizers.

class _SyncedOptimizerWrapper:
    """
    GEMINI: Duck-typed optimizer wrapper encapsulating coalesced cross-rank gradient averaging
    so base_train.py calls optimizer.step() uniformly across all backends.
    """
    def __init__(self, grad_sync: bool = True):
        self.grad_sync = grad_sync

    def _all_params(self):
        seen = set()
        params = []
        for pg in self.param_groups:
            for p in pg['params']:
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def _sync_grads(self):
        if not self.grad_sync or not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        grads = [p.grad for p in self._all_params() if p.grad is not None]
        if not grads:
            return
        by_dtype = {}
        for g in grads:
            by_dtype.setdefault(g.dtype, []).append(g)
        for g_list in by_dtype.values():
            flat = _flatten_dense_tensors(g_list)
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            for g, synced in zip(g_list, _unflatten_dense_tensors(flat, g_list)):
                g.copy_(synced)


class AdamWOnly(_SyncedOptimizerWrapper):
    """
    Applies fused torch.optim.AdamW to all parameter groups (optimizer_type='adamw_only').
    Keeps group['kind'] ('muon'=matrix, 'adamw'=non-matrix) intact.
    """
    def __init__(self, param_groups, adamw_beta1=None, adamw_beta2=None, adamw_eps=None,
                 grad_sync: bool = True, max_grad_norm: float = 0.0):
        super().__init__(grad_sync=grad_sync)
        self.max_grad_norm = max_grad_norm
        normalized = []
        for pg in param_groups:
            npg = {k: v for k, v in pg.items() if k not in ('momentum', 'ns_steps', 'beta2')}
            if adamw_beta1 is not None or adamw_beta2 is not None:
                b1_default, b2_default = npg.get('betas', (0.8, 0.95))
                npg['betas'] = (
                    adamw_beta1 if adamw_beta1 is not None else b1_default,
                    adamw_beta2 if adamw_beta2 is not None else b2_default,
                )
            if adamw_eps is not None:
                npg['eps'] = adamw_eps
            npg.setdefault('betas', (0.8, 0.95))
            npg.setdefault('eps', 1e-10)
            normalized.append(npg)
        try:
            self._inner = torch.optim.AdamW(normalized, fused=True)
        except Exception:
            self._inner = torch.optim.AdamW(normalized)

    @property
    def param_groups(self):
        return self._inner.param_groups

    @param_groups.setter
    def param_groups(self, value):
        self._inner.param_groups = value

    @property
    def state(self):
        return self._inner.state

    def step(self, closure=None):
        self._sync_grads()
        if self.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self._all_params(), self.max_grad_norm)
        return self._inner.step(closure)

    def zero_grad(self, set_to_none=True):
        return self._inner.zero_grad(set_to_none)

    def state_dict(self):
        return self._inner.state_dict()

    def load_state_dict(self, state_dict):
        return self._inner.load_state_dict(state_dict)


# -----------------------------------------------------------------------------
# Stacked + torch.compile fused Theopoula / TULA optimizers (strong raw-grad EMA -> tame/boost order).

_TULA_NORM_CODES = {"max": 0, "mean": 1, "rms": 2, "l2": 3}


def _tula_row_magnitude(src: Tensor, norm_code: int) -> Tensor:
    """Per-row scalar magnitude over dim=-1 (keepdim=True) for stacked (K, M, N) tensors."""
    if norm_code == 0:    # max
        return src.abs().amax(dim=-1, keepdim=True)
    if norm_code == 1:    # mean
        return src.abs().mean(dim=-1, keepdim=True)
    if norm_code == 2:    # rms
        return src.pow(2).mean(dim=-1, keepdim=True).sqrt()
    return torch.linalg.vector_norm(src, ord=2, dim=-1, keepdim=True)  # 3 == l2


def _tula_tame(src: Tensor, sqrt_lr_t, tame_eps_t, rowwise: bool, norm_code: int) -> Tensor:
    """
    Theopoula preconditioning map:
        m = row_norm(src) if rowwise else |src|
        Phi(src) = (1 + sqrt(lr) / (tame_eps + m)) * src / (1 + sqrt(lr) * m)
    """
    m = _tula_row_magnitude(src, norm_code) if rowwise else src.abs()
    boost = 1.0 + sqrt_lr_t / (tame_eps_t + m)
    tame = 1.0 / (1.0 + sqrt_lr_t * m)
    return boost * src * tame


@torch.compile(dynamic=False, fullgraph=True)
def tula_step_fused(
    p: Tensor,                 # (K, *shape) stacked parameters
    grad: Tensor,              # (K, *shape) stacked gradients
    exp_avg: Tensor,           # (K, *shape) stacked first moment
    wd_factor_t: Tensor,       # () CPU: 1 - lr*wd
    sqrt_lr_t: Tensor,         # () CPU: math.sqrt(lr)
    tame_eps_t: Tensor,        # () CPU: group tame_eps
    beta1_t: Tensor,           # () CPU: beta1
    one_minus_beta1_t: Tensor, # () CPU: 1 - beta1
    neg_step_size_t: Tensor,   # () CPU: -lr/(1-beta1^t) or -lr
    has_momentum: bool,        # beta1 > 0
    rowwise: bool,             # taming_mode == 'rowwise' and original param is 2D
    norm_code: int,            # 0..3
) -> None:
    """ Compiled stacked strong-Theopoula step: decoupled WD -> raw-grad EMA -> tame/boost -> update."""
    p.mul_(wd_factor_t)
    if has_momentum:
        exp_avg.mul_(beta1_t).add_(grad * one_minus_beta1_t)
        update = _tula_tame(exp_avg, sqrt_lr_t, tame_eps_t, rowwise, norm_code)
    else:
        update = _tula_tame(grad, sqrt_lr_t, tame_eps_t, rowwise, norm_code)
    p.add_(update * neg_step_size_t)


class TULAFusedCore(Optimizer):
    """
    Muon-style shape-bucketed + torch.compile fused strong-Theopoula / TULA optimizer.
    Momentum accumulates raw gradients, taming + boost preconditioning acts post-momentum at the parameter update.
    """
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        weight_decay: float = 1e-4,
        tame_eps: float = 3e-4,
        use_bias_correction: bool = True,
        boost_schedule_enabled: bool = False,
        boost_start: float = 3e-4,
        boost_end: float = 1e-11,
        boost_hold_frac: float = 0.0,
        taming_mode: str = "elementwise",
        taming_norm: str = "l2",
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {beta1}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if tame_eps < 0.0:
            raise ValueError(f"Invalid tame_eps value: {tame_eps}")
        if boost_schedule_enabled:
            if boost_start <= 0.0 or boost_end <= 0.0:
                raise ValueError(f"boost_start and boost_end must be > 0 (got {boost_start}, {boost_end})")
            if not 0.0 <= boost_hold_frac < 1.0:
                raise ValueError(f"boost_hold_frac must be in [0, 1), got {boost_hold_frac}")
        if taming_mode not in ("elementwise", "rowwise"):
            raise ValueError(f"Invalid taming_mode: {taming_mode!r} (expected 'elementwise' or 'rowwise')")
        if taming_norm not in _TULA_NORM_CODES:
            raise ValueError(f"Invalid taming_norm: {taming_norm!r} (expected 'max'|'mean'|'rms'|'l2')")

        defaults = dict(lr=lr, beta1=beta1, weight_decay=weight_decay, tame_eps=tame_eps)
        super().__init__(params, defaults)

        self.use_bias_correction = use_bias_correction
        self.boost_schedule_enabled = boost_schedule_enabled
        self.boost_start = boost_start
        self.boost_end = boost_end
        self.boost_hold_frac = boost_hold_frac
        self.taming_mode = taming_mode
        self.taming_norm = taming_norm
        self._rowwise = (taming_mode == "rowwise")
        self._norm_code = _TULA_NORM_CODES[taming_norm]
        self._global_step = 0

        z = lambda: torch.zeros((), dtype=torch.float32, device="cpu")
        self._wd_factor_t = z()
        self._sqrt_lr_t = z()
        self._tame_eps_t = z()
        self._beta1_t = z()
        self._one_minus_beta1_t = z()
        self._neg_step_size_t = z()
        self._dummy = z()

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('tame_eps', 3e-4)
            if 'beta1' not in group and 'betas' in group:
                group['beta1'] = group['betas'][0]
        self._global_step = state.get('global_step', 0)
        if not hasattr(self, 'use_bias_correction'):
            self.use_bias_correction = True
        if not hasattr(self, 'boost_schedule_enabled'):
            self.boost_schedule_enabled = False
        if not hasattr(self, 'boost_start'):
            self.boost_start = 3e-4
        if not hasattr(self, 'boost_end'):
            self.boost_end = 1e-11
        if not hasattr(self, 'boost_hold_frac'):
            self.boost_hold_frac = 0.0
        if not hasattr(self, 'taming_mode'):
            self.taming_mode = 'elementwise'
        if not hasattr(self, 'taming_norm'):
            self.taming_norm = 'l2'
        self._rowwise = (self.taming_mode == 'rowwise')
        self._norm_code = _TULA_NORM_CODES[self.taming_norm]

    def state_dict(self):
        d = super().state_dict()
        d['global_step'] = self._global_step
        return d

    def load_state_dict(self, state_dict):
        self._global_step = state_dict.get('global_step', 0)
        super().load_state_dict(state_dict)

    def step_boost_schedule(self, progress: float):
        """
        Log-space accelerating schedule annealing tame_eps from boost_start (weak early boost)
        to boost_end (strong post-warmup boost) as progress advances over [0.0, 1.0].
        """
        if not self.boost_schedule_enabled:
            return
        if progress <= self.boost_hold_frac:
            scheduled_tame_eps = self.boost_start
        else:
            p = min((progress - self.boost_hold_frac) / (1.0 - self.boost_hold_frac), 1.0)
            k = 1.0
            f_p = (math.exp(k * p) - 1.0) / (math.exp(k) - 1.0)
            log_start = math.log10(self.boost_start)
            log_end = math.log10(self.boost_end)
            scheduled_tame_eps = 10.0 ** (log_start + (log_end - log_start) * f_p)

        for group in self.param_groups:
            group['tame_eps'] = scheduled_tame_eps

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._global_step += 1

        for group in self.param_groups:
            beta1 = group['beta1']
            lr = group['lr']
            weight_decay = group['weight_decay']
            tame_eps = group['tame_eps']
            has_momentum = beta1 > 0

            self._wd_factor_t.fill_(1.0 - lr * weight_decay)
            self._sqrt_lr_t.fill_(math.sqrt(lr))
            self._tame_eps_t.fill_(tame_eps)
            self._beta1_t.fill_(beta1)
            self._one_minus_beta1_t.fill_(1.0 - beta1)

            buckets = {}
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("TULAFused does not support sparse gradients")
                buckets.setdefault(p.shape, []).append(p)

            for shape, params in buckets.items():
                anchor = params[0]
                state = self.state[anchor]
                if 'exp_avg_stacked' not in state and 'step' not in state:
                    state['step'] = 0
                    if has_momentum:
                        state['exp_avg_stacked'] = torch.zeros(
                            (len(params), *shape), dtype=anchor.dtype, device=anchor.device
                        )
                state['step'] += 1

                if has_momentum and self.use_bias_correction:
                    step_size = lr / (1.0 - beta1 ** state['step'])
                else:
                    step_size = lr
                self._neg_step_size_t.fill_(-step_size)

                stacked_grads = torch.stack([p.grad for p in params])
                stacked_params = torch.stack(params)
                exp_avg = state['exp_avg_stacked'] if has_momentum else self._dummy
                rowwise_flag = self._rowwise and (len(shape) == 2)

                tula_step_fused(
                    stacked_params, stacked_grads, exp_avg,
                    self._wd_factor_t, self._sqrt_lr_t, self._tame_eps_t,
                    self._beta1_t, self._one_minus_beta1_t, self._neg_step_size_t,
                    has_momentum, rowwise_flag, self._norm_code,
                )

                torch._foreach_copy_(params, list(stacked_params.unbind(0)))

        return loss


def _normalize_tula_groups(param_groups, tula_tame_eps: float, tula_beta1):
    """
    Prepare param_groups for TULAFusedCore while preserving group['kind'] ('muon'=matrix, 'adamw'=non-matrix).
    tula_beta1 overrides matrix groups (kind == 'muon'); non-matrix groups inherit betas[0].
    """
    normalized = []
    for pg in param_groups:
        npg = {k: v for k, v in pg.items() if k not in ('eps', 'amsgrad', 'momentum', 'ns_steps', 'beta2')}
        group_betas = npg.pop('betas', None)
        if pg.get('kind') == 'muon':
            npg['beta1'] = tula_beta1 if tula_beta1 is not None else 0.9
        else:
            npg['beta1'] = group_betas[0] if group_betas is not None else 0.9
        npg['tame_eps'] = tula_tame_eps
        normalized.append(npg)
    return normalized


class TULAFused(_SyncedOptimizerWrapper):
    """Stacked + torch.compile fused TULA wrapper for all parameter groups (optimizer_type='tula_fused')."""
    def __init__(
        self, param_groups, tula_tame_eps=3e-4, tula_beta1=None,
        use_bias_correction=True, boost_schedule_enabled=False,
        boost_start=3e-4, boost_end=1e-11, boost_hold_frac=0.0,
        taming_mode='elementwise', taming_norm='l2', grad_sync: bool = True,
    ):
        super().__init__(grad_sync=grad_sync)
        normalized = _normalize_tula_groups(param_groups, tula_tame_eps, tula_beta1)
        self._inner = TULAFusedCore(
            normalized,
            use_bias_correction=use_bias_correction,
            boost_schedule_enabled=boost_schedule_enabled,
            boost_start=boost_start, boost_end=boost_end,
            boost_hold_frac=boost_hold_frac,
            taming_mode=taming_mode, taming_norm=taming_norm,
        )

    def step_boost_schedule(self, progress):
        return self._inner.step_boost_schedule(progress)

    @property
    def param_groups(self):
        return self._inner.param_groups

    @param_groups.setter
    def param_groups(self, value):
        self._inner.param_groups = value

    @property
    def state(self):
        return self._inner.state

    def step(self, closure=None):
        self._sync_grads()
        return self._inner.step(closure)

    def zero_grad(self, set_to_none=True):
        return self._inner.zero_grad(set_to_none)

    def state_dict(self):
        return self._inner.state_dict()

    def load_state_dict(self, state_dict):
        return self._inner.load_state_dict(state_dict)


class TULAAdamWFused(_SyncedOptimizerWrapper):
    """
    Hybrid optimizer (optimizer_type='tula_adamw_fused'): stacked fused TULA on 2D matrix
    parameters (kind == 'muon') and fused torch.optim.AdamW on non-matrix parameters (kind == 'adamw').
    """
    def __init__(
        self, param_groups, tula_tame_eps=3e-4, tula_beta1=None,
        use_bias_correction=True, boost_schedule_enabled=False,
        boost_start=3e-4, boost_end=1e-11, boost_hold_frac=0.0,
        taming_mode='elementwise', taming_norm='l2', grad_sync: bool = True,
    ):
        super().__init__(grad_sync=grad_sync)
        matrix_raw = [pg for pg in param_groups if pg.get('kind') == 'muon']
        adamw_groups = [{k: v for k, v in pg.items()} for pg in param_groups if pg.get('kind') != 'muon']
        tula_groups = _normalize_tula_groups(matrix_raw, tula_tame_eps, tula_beta1)

        self._tula = TULAFusedCore(
            tula_groups,
            use_bias_correction=use_bias_correction,
            boost_schedule_enabled=boost_schedule_enabled,
            boost_start=boost_start, boost_end=boost_end,
            boost_hold_frac=boost_hold_frac,
            taming_mode=taming_mode, taming_norm=taming_norm,
        )
        try:
            self._adamw = torch.optim.AdamW(adamw_groups, fused=True)
        except Exception:
            self._adamw = torch.optim.AdamW(adamw_groups)

    def step_boost_schedule(self, progress):
        return self._tula.step_boost_schedule(progress)

    @property
    def param_groups(self):
        return self._adamw.param_groups + self._tula.param_groups

    @param_groups.setter
    def param_groups(self, value):
        pass

    @property
    def state(self):
        merged = dict(self._adamw.state)
        merged.update(self._tula.state)
        return merged

    def step(self, closure=None):
        self._sync_grads()
        self._adamw.step()
        self._tula.step()
        return None

    def zero_grad(self, set_to_none=True):
        self._adamw.zero_grad(set_to_none=set_to_none)
        self._tula.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {'adamw': self._adamw.state_dict(), 'tula': self._tula.state_dict()}

    def load_state_dict(self, state_dict):
        self._adamw.load_state_dict(state_dict['adamw'])
        self._tula.load_state_dict(state_dict['tula'])
