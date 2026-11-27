# SG-TheoPouLA for LLM Pretraining (`nanochat`)

Official companion repository for Section 8.1 of:

> **The Tamed Subgradient Unadjusted Langevin Algorithm beyond Convexity**  
> Iosif Lytras, Nikolaos Makras, and Sotirios Sabanis (2026)  
> Paper: [arXiv:2608.06283](https://arxiv.org/abs/2608.06283)

Standard convergence analyses in stochastic optimization assume globally Lipschitz gradients and convexity assumptions not met by transformer language models, where layer composition exhibits polynomial gradient growth in the weights, activation functions may introduce gradient discontinuities, and the loss landscape is non-convex. Popular optimizers such as **AdamW** and **Muon** perform well empirically in this regime, yet neither currently admits non-asymptotic convergence guarantees when non-smoothness, superlinear drift growth, and non-convexity occur together.

This repository implements **SG-TheoPouLA**, a practically scaled, `@torch.compile`-fused variant of the **Subgradient Tamed Unadjusted Langevin Algorithm (SG-TULA)**, inside a controlled pretraining fork of Andrej Karpathy's [`nanochat`](https://github.com/karpathy/nanochat). We release the full training, evaluation, and telemetry pipeline so researchers can:
1. **Audit and replicate** our controlled pretraining experiments at the Chinchilla token-to-parameter horizon,
2. **Tune or extend SG-TheoPouLA** further (for example, studying depth/width hyperparameter transfer laws for tamed maps or testing row-wise taming norms), and
3. **Benchmark new optimizers** head-to-head against AdamW, Muon, and SG-TheoPouLA under identical data streams, initialization seeds, and non-matrix parameter groups.

---

## Pretraining Benchmark (`d12` @ Chinchilla Horizon)

All runs presented here, train an identical 12-layer GPT-2-lineage transformer (`d_model = 768`, `6` heads, context length `2048`, `65,536` BPE vocabulary; `135.3M` active scaling parameters) for **`5,000` steps** at a global batch size of **`524,288` tokens** (`2.62B` tokens total, corresponding to **`19.38` tokens per scaling parameter**—the Chinchilla compute-optimal ratio) on the **ClimbMix-400B** corpus, executed on **4× NVIDIA A100 80GB PCIe** GPUs (`bfloat16`, FlashAttention-2).

![d12 nanochat Pretraining: Optimizer Comparison](nanochat/logs/d12_comparison.png)

| Optimizer | Tuning | Backend (`optim.py`) | Matrix LR | Warmup | Warmdown / Final LR | Weight Decay | Momentum / Boost | Val bpb ↓ | CORE ↑ | Source / Log |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Muon**  | Stock (Karpathy) | `muon_adamw_plain` | `0.020` | `40` | `0.65` / `0.05×` | `0.15` | `0.90` (const.) | 0.8253 | 0.1664 | Paper (Table 2) |
| **AdamW** | Stock (Karpathy) | `adamw_only` | `3e-4` | `40` | `0.65` / `0.05×` | `0.15` | `β₁=0.80`, `β₂=0.95` | 0.8579 | 0.1143 | Paper (Table 2) |
| **Muon**  | Ours (tuned) | `muon_adamw_plain` | `0.008` | `40` | `0.65` / `0.05×` | `0.15` | `0.90` (const.) | **0.8151** | **0.1704** | [`62943994`](nanochat/logs/nanochat-train-62943994.out) |
| **AdamW** | Ours (tuned) | `adamw_only` | `0.002` | `40` | `0.65` / `0.05×` | `0.15` | `β₁=0.80`, `β₂=0.95` | 0.8253 | 0.1462 | [`62943995`](nanochat/logs/nanochat-train-62943995.out) |
| **SG-TheoPouLA** | Ours | `tula_adamw_fused` | `0.010` | `120` | `0.45` / `0.05×` | `0.15` | `β₁=0.82`, `3e-4 → 1e-11` | 0.8204 | 0.1700 | [`62984644`](nanochat/logs/nanochat-train-62984644.out) |

*Full step-by-step loss trajectories and decile summaries for the runs are recorded in [`nanochat/logs/d12_loss_table.txt`](nanochat/logs/d12_loss_table.txt) alongside per-job `nvidia-smi` telemetry CSVs in [`nanochat/logs/`](nanochat/logs/).*

**Key takeaway:** Retuning the upstream configurations substantially strengthens both baselines over their stock defaults. Against these tuned baselines—and without maintaining second-moment matrix state or running iterative matrix orthogonalization—**SG-TheoPouLA** clearly outperforms **AdamW** on both validation loss and `CORE`, while matching **Muon** on downstream `CORE` accuracy within seed variance.

---

## Algorithm: SG-TheoPouLA and the Preconditioning Map

In [arXiv:2608.06283](https://arxiv.org/abs/2608.06283), we establish non-asymptotic $\mathcal{O}(\lambda^{1/4})$ convergence in Wasserstein-2 distance and explicit excess-risk bounds for **SG-TULA** under semi-convexity, dissipativity at infinity, and polynomial subgradient growth—and prove in Appendix J that the regularized `nanochat` cross-entropy potential satisfies these assumptions explicitly with curvature growth $\nabla_\theta^2 u(\theta) \succeq -c^\star(1 + |\theta|)^{12\mathrm{L}+2}\,\mathrm{I}_{\bar{d}}$ for network depth $\mathrm{L}$.

For large-scale pretraining (**Algorithm 1** in Section 8.1 of the paper), **SG-TheoPouLA** drives all 2D transformer block matrices $\theta_n \in \mathbb{R}^{\bar{d}}$ with step-size schedule $(\lambda_n)$, boosting threshold schedule $(\varepsilon_n)$, raw-subgradient EMA parameter $\beta_1 \in [0,1)$, and decoupled weight decay $w$:

$$
\psi_n = (1 - \lambda_n w)\,\theta_n, \qquad m_{n+1} = \beta_1 m_n + (1 - \beta_1) H_{n+1}, \qquad \theta_{n+1} = \psi_n - \frac{\lambda_n}{1 - \beta_1^{n+1}}\,\mathrm{T}_{\lambda_n,\varepsilon_n}(m_{n+1}),
$$

where $H_{n+1} \in \partial u(\theta_n)$ is the mini-batch subgradient and $\mathrm{T}_{\lambda,\varepsilon}$ is the **coordinate-wise boosted tamed preconditioning map** (see Section 8.1, Eq. 13, and Appendix B.2 of the paper for full details):

$$
\bigl(\mathrm{T}_{\lambda,\varepsilon}(v)\bigr)^{(i)} = \underbrace{\left(1 + \frac{\lambda^{1/2}}{\varepsilon + |v^{(i)}|}\right)}_{\text{boosting lift}} \, \underbrace{\frac{v^{(i)}}{1 + \lambda^{1/2}|v^{(i)}|}}_{\text{coordinate-wise taming}}, \qquad i \in \{1, \dots, \bar{d}\}.
$$

Two structural properties of this map govern its behavior in deep transformers:
- **Threshold-free taming vs. vanishing-gradient lift:** Unlike hard gradient clipping, which requires a preset threshold and introduces a non-vanishing drift bias whenever active, the right factor rescales superlinear subgradients smoothly and recovers the true drift as $\lambda \to 0$. Because pure taming can overshrink small coordinates in deep networks, the left factor (following Lim & Sabanis, 2024) lifts coordinates below the threshold $\varepsilon$ by up to $1 + \lambda^{1/2}/\varepsilon$. In our implementation, during warmup, $\varepsilon_n$ is annealed on a $\log_{10}$ schedule (`3e-4 → 1e-11`) while the momentum average stabilizes.
- **Post-momentum taming & compiled kernel fusion:** Accumulating the exponential moving average $m_{n+1}$ on *raw* subgradients prior to applying $\mathrm{T}_{\lambda_n,\varepsilon_n}$ proves substantially stronger at LLM scale than taming individual mini-batch gradients before averaging. In [`nanochat/nanochat/optim.py`](nanochat/nanochat/optim.py) (`TULAAdamWFused`), equal-shaped 2D weight matrices are stacked into contiguous `(K, M, N)` buckets and updated inside a single `@torch.compile(fullgraph=True)` kernel in $\mathcal{O}(MN)$ elementwise operations.

---

## Experimental Design & Differences from Upstream `nanochat`

This codebase is forked from [`karpathy/nanochat`](https://github.com/karpathy/nanochat) at commit **`0aaca568`** *(April 14, 2026)*.Note that, upstream `nanochat` is an actively evolving research repo that has changed substantially since that snapshot. 

We made three deliberate modifications to turn `nanochat` into a pure pretraining benchmark:

1. **Pretraining-only scope:** Because our theoretical guarantees and empirical study concern minimizing the autoregressive pretraining potential $u(\theta)$ (`Val bpb` and zero/few-shot `CORE`), downstream post-training stages from upstream (`chat_sft`, `chat_rl`, synthetic chat tasks, and the web chat server) were removed to keep the codebase minimal.
2. **Controlled non-matrix parameter groups:** Muon is designed only for hidden-layer matrices and therefore requires a separate optimizer for the embeddings, the unembedding head, and the per-layer scalars. Although SG-TheoPouLA has no such restriction and applies directly to arbitrary parameter shapes, we drive all non-matrix groups with AdamW under fixed, identical hyperparameters across every run so that any performance difference is attributable solely to the matrix update rule.
3. **Isolating the plain Muon update (`muon_adamw_plain`):** Upstream `nanochat` wraps Muon in three auxiliary devices that are not intrinsic to the algorithm: per-neuron second-moment normalization (NorMuon), cautious sign-masked weight decay converging to zero, and a runtime momentum schedule. Because these are optimizer-agnostic add-ons that any base update rule could adopt, we disable all three in `muon_adamw_plain`, retaining plain Polar-Express Muon with constant momentum and decoupled weight decay, to compare the underlying matrix updates on equal terms.
4. **Hardware & FlashAttention-2 / FlashAttention-3 portability:** Upstream `0aaca568` supported only Hopper **FlashAttention-3** (`sm90`) with a slower PyTorch SDPA fallback. Because our experiments ran on **4× NVIDIA A100 80GB PCIe** GPUs (`sm80`), we extended [`nanochat/nanochat/flash_attention.py`](nanochat/nanochat/flash_attention.py) to dispatch automatically across **`FA3 (Hopper sm90, e.g. H100) → FA2 (Ampere/Ada sm80+, e.g. A100/L40S) → PyTorch SDPA`**. The same code runs natively at full hardware throughput on both Ampere/Ada clusters and Hopper nodes.

---

## Getting Started & Reproducing Results

The numbered root scripts (`000`–`004`) were built for the **University of Edinburgh's Eddie HPC cluster** (which uses Altair **Grid Engine / SGE** `qsub`), they should be portable to any multi-GPU Linux machine via standard `bash`.

### 1. Environment & Data Bootstrap (`000_setup.sh` — Run First)
HPC GPU compute nodes typically disallow outbound internet access. Run `000_setup.sh` **once on a login or staging node with internet access** before submitting training jobs:
```bash
# Default d12 Chinchilla-horizon setup (280 ClimbMix-400B shards, ~26 GB):
NUM_SHARDS=280 bash 000_setup.sh
```
`000_setup.sh` installs a self-contained `uv` binary and managed Python 3.10 environment (`nanochat/.venv`), installs PyTorch + CUDA wheels and FlashAttention-2 (or FA3 `kernels` on Hopper), downloads the DCLM `eval_bundle` and `ClimbMix-400B` parquet shards into `cache/`, and trains the `65,536`-vocab BPE tokenizer.

**Model scaling & shard requirements:** `DEPTH` is the single architectural knob—it sets width `d_model = ceil(64 × DEPTH / 128) × 128` (`128`-dim heads), so hidden-layer matrix parameters grow as `O(DEPTH³)` while `base_train.py` rescales batch size, learning rates, and weight decay automatically from the `d12` reference. Recommended single-epoch `NUM_SHARDS` :
| Depth | `d_model` (Heads) | Scaling / Total Params | `10.5` Ratio (`NUM_SHARDS`) | Chinchilla `~20` Ratio (`NUM_SHARDS`) |
| :---: | :---: | :---: | :---: | :---: |
| `d12` | `768` (`6`) | `135M` / `488M` | `1.4B` tok → **`30`** (`~2.8 GB`) | `2.6B` tok → **`55`** (`~5.1 GB`) |
| `d20` | `1280` (`10`) | `477M` / `1.40B` | `5.0B` tok → **`100`** (`~9.2 GB`) | `9.5B` tok → **`185`** (`~17 GB`) |
| `d24` | `1536` (`12`) | `780M` / `2.09B` | `8.2B` tok → **`170`** (`~16 GB`) | `15.6B` tok → **`280`** (`~26 GB`) |
| `d32` | `2048` (`16`) | `1.74B` / `4.03B` | `18.3B` tok → **`330`** (`~30 GB`) | `34.9B` tok → **`620`** (`~57 GB`) |

### 2. Pretraining + Inline `CORE` Evaluation (`001_train*.sh`)
On an SGE cluster, submit from inside `nanochat/` so SGE writes job logs directly into `nanochat/logs/`.
Set `OPTIMIZER_TYPE` (inside `001_train.sh`) to any of the supported backends: `tula_adamw_fused` (default), `muon_adamw_plain`, `adamw_only`, `tula_fused`, or `muon_adamw`:
```bash
cd nanochat

# Default: SG-TheoPouLA (tula_adamw_fused)
qsub ../001_train.sh
```

### 3. Standalone Evaluation, Plotting & Trajectory Tables (`002`–`004`)
```bash
cd nanochat

# Re-run 22-task DCLM CORE evaluation on any saved checkpoint in cache/nanochat/base_checkpoints/:
MODEL_TAG=d12_tula_adamw_fused_62984644 qsub ../002_eval_core.sh

# Generate the multi-run loss comparison figure and structured loss/bpb/CORE table:
bash ../003_plot.sh
bash ../004_loss_table.sh
```

### Trying Your Own Optimizer
Parameter grouping (`kind='muon'` for 2D transformer matrices, `kind='adamw'` for embeddings, unembedding, and scalars) is centralized in `GPT.setup_optimizer()` inside [`nanochat/nanochat/gpt.py`](nanochat/nanochat/gpt.py), and all optimizer backends live in [`nanochat/nanochat/optim.py`](nanochat/nanochat/optim.py). To test a new matrix update rule under identical conditions, add a backend class in `optim.py`, register its `--optimizer-type` branch in `gpt.py` and `scripts/base_train.py`, and launch via `OPTIMIZER_TYPE=<your_opt> bash ../001_train.sh`.

---

## Citation

If you use this codebase, `SG-TheoPouLA`, or our pretraining benchmarks in your research, please cite:

```bibtex
@article{lytras2026sgtula,
  title   = {The Tamed Subgradient Unadjusted Langevin Algorithm beyond Convexity},
  author  = {Lytras, Iosif and Makras, Nikolaos and Sabanis, Sotirios},
  journal = {arXiv preprint arXiv:2608.06283},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.06283}
}
```

## Acknowledgments

- Pretraining pipeline adapted from Andrej Karpathy's [`nanochat`](https://github.com/karpathy/nanochat) (commit `0aaca568`, MIT License; see [`nanochat/LICENSE`](nanochat/LICENSE)), which builds in part on Keller Jordan's [`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt).
- Experiments were performed on the **Eddie** compute cluster at the Edinburgh Compute and Data Facility (ECDF), University of Edinburgh.
- Supported by Innovate UK (UKRI) through the UK–South Korea Collaborative R&D (Innovate UK–KIAT) grant `10081810` and by the Centre for Investing Innovation at the University of Edinburgh.
