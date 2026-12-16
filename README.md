# DAS-TensegrityOS (`das-tensegrity-os`)

> **因果性修复** · [数学证明、回归与复验条件](research/math-fixes-2026-12/REPORT.md)。以下 PPL、跳过率、显存和速度均为旧实现记录。新版本采用逐词衰减和单序列历史路由，混合精度训练按块保存检查点。旧权重需重评。

**Cross-Disciplinary Reconstructed Low-Overhead Foundation Model & Non-Von-Neumann Direct-Coupled Tensor Dataflow Operating Microkernel**

**基于 108 条零外部导入 Lean 4 定理与跨学科结构洞见（数学 / 物理辛可逆 / 四元数 $\mathrm{SU}(2)$ / 建筑张拉整体力学 / 化学变构催化 / 生物皮层预测编码）重构的极低开销基座模型与跨平台（Windows NT `MapViewOfFile` + Linux POSIX `mmap`）非冯诺依曼纯 Rust 张量数据流微内核**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/makai891124-prog/das-tensegrity-os/blob/main/notebooks/DAS_TensegrityOS_Colab_Scale_and_Lean4.ipynb)

---

## Companion Ecosystem / 开源矩阵

- **Zero-Import Lean 4.35 Mathematical Foundations (7 Modules, 108 Audited Theorems)**: [`makai891124-prog/das-distinction-foundations`](https://github.com/makai891124-prog/das-distinction-foundations)
- **Hugging Face Trained Weights & 2-Bit Ternary Non-Von-Neumann Arena**: [`makai891124/das-tensegrity-lm`](https://huggingface.co/makai891124/das-tensegrity-lm)
- **Flagship 56.03 GiB `Qwen4-35B-A3B-FP8` Pure-Rust Heterogeneous Loader**: [`makai891124-prog/qwen4-hyperstream`](https://github.com/makai891124-prog/qwen4-hyperstream)

---

## Five Cross-Disciplinary Pillars + Cross-Platform Non-Von-Neumann OS Substrate

| Discipline | Mathematical & Structural Discovery | Lean 4.35 Formal Theorem (`Module 7`) | Concrete Code Realization | Measured Local & Cloud Gain |
|---|---|---|---|---|
| **Mathematics** | Binary precision stream (`PrecStream`) + Fast Walsh–Hadamard Butterfly ($O(d\log_2 d)$, zero mul) + 1.58-bit Ternary `{-1,0,+1}` | `tritDot_eq_vecDot`, `packed_ternary_8x_fp16_and_16x_fp32` | `BitLinearWalsh` + `fwht_inplace_i32` + `ternary_matvec_mul_free` | **`9.91x`** smaller than 12L Dense FP16 (**`19.82x`** vs FP32); **0** weight multipliers |
| **Physics I** | Symplectic Hamiltonian Leapfrog Reversible Flow ($\det J = 1$, exact backward state reconstruction) | `symplectic_chain_reversible`, `symplectic_jacobian_det_one` | `_SymplecticReversibleStackFn` custom autograd | **`42.79x`** less activation VRAM at **$L=32, T=256$** on Cloud L4 (`1150.51 MB -> 26.89 MB` flat $O(1)$) |
| **Physics II** | Schur 2-cocycle 4D Non-Abelian Quaternion $\mathrm{SU}(2)$ RoPE (`Cl_{0,2} = H`) + Chunkwise WY Gated DeltaNet ($\beta \in (0, 2)$ Householder flip) | `quat_rope_relative_inner_invariance`, `quat_rope_noncommutative_order_sensitive` | `QuatSU2RoPE` + `QuatGatedDeltaNet` (3:1 hybrid with Anchor GQA) | **`31.27x`** smaller 8k-context KV/State memory (`201.33 MB -> 6.44 MB`) |
| **Architectural Mechanics** | Fuller–Snelson **Tensegrity** separating continuous Birkhoff tension cables from sparse Top-2/8 compression struts | `tensegrity_newton_zero_net_force`, `tensegrity_elastic_energy_nonneg` | `TensegrityAllostericMoE` (`sinkhorn_birkhoff` + Top-2/8 ternary struts) | **12L Cloud L4 Test PPL `475.04` vs Dense-LLaMA-12L `605.99`** (21.6% lower test perplexity!) |
| **Chemistry & Biology** | Enzymatic **Allosteric Michaelis–Menten** rational saturation + Rao–Ballard **Cortical Predictive-Coding** metabolic surprise skip + $O(1)$ Engram CAM | `allosteric_michaelis_menten_bounded`, `predictive_coding_vector_l1_bound` | `allosteric_gate` (zero `exp()`) + 40% surprise skip + `EngramAssociativeCAM` | **`39.9%–40.0%`** tokens skip heavy FFN struts (**85%** total dense strut compute saved) |
| **OS / Computer Architecture** | **Non-Von-Neumann Tensor Dataflow Microkernel**: Windows NT `MapViewOfFile` & Linux POSIX `mmap` zero-copy arena + Direct Latent Capability Ring ABI | `non_von_neumann_bus_compression` | [`rust_os_kernel/src/main.rs`](rust_os_kernel/src/main.rs) (pure Rust `std`, 0 external crates) | **`35.46x`** less memory-bus traffic; **`3.92x`** faster 12-vCPU Linux throughput (`2,295 tok/s`); **`12,076 tok/s`** on 24T Windows |

---

## Multi-Hardware Local & Google Colab Pro+ Cloud Verification Summary

All telemetry is archived strictly separated by hardware tier (never blending timings across machines):

| Verification Tier | Hardware & OS | Workload Verified | Headline Measured Results | Telemetry Artifact |
|---|---|---|---|---|
| **Local Workstation** | `RTX 4070 Ti SUPER` (16 GiB) + 24-Thread CPU (Windows NT `MapViewOfFile`) | 8-Layer WikiText-103 BPE-8k 3-Way Ablation + $L=20$ Symplectic Audit + 24T Rust OS Microkernel | Test PPL **`429.81`** (beats 32-bit `H2Q-Legacy` `439.09`), **`27.08x`** $L=20$ VRAM reduction, **`12,076 tok/s`** (`2.93x` CPU speedup), **`631.2x`** faster Latent Ring ABI | [`results/gpu_ablation_report.json`](results/gpu_ablation_report.json), [`results/non_von_neumann_os_benchmark.json`](results/non_von_neumann_os_benchmark.json) |
| **Google Colab Cloud Tier I** | `Tesla T4` (15 GiB, CUDA 13.0) + 2-vCPU Linux | Full **108-Theorem Zero-Import Lean 4.35** `lake build` & `#print axioms` Audit + 2-vCPU Rust Microkernel | **`108 / 108` Lean 4 theorems verified (`0 sorry`, `0 Mathlib`, `0 custom axioms`)** in 51s; **`3.23x`** faster 2-vCPU Linux throughput (`495.0 vs 153.4 tok/s`) | [`results/lean_108_audit_summary.json`](results/lean_108_audit_summary.json) |
| **Google Colab Cloud Tier II** | **`NVIDIA L4` (22.56 GiB VRAM, CUDA 13.0) + 12-vCPU Linux (`Linux/POSIX Kernel mmap`)** | **32-Layer ($L \in \{4..32\}, T=256$)** Symplectic VRAM Audit + **12-Layer ($T=256$)** WikiText-103 (`4.19M` tokens) Training + **12-vCPU POSIX `mmap` Rust Microkernel** (337-tensor 12L arena) | **`42.79x`** activation VRAM reduction at $L=32$ (`26.89 MB` flat vs `1150.51 MB`); **Test PPL `475.04` vs `Dense_LLaMA_12L` `605.99`** (`9.91x` smaller vs FP16, `31.27x` smaller 8k KV/state); **`35.46x`** less bus traffic & **`3.92x`** faster 12-vCPU Linux throughput (`2,295.0 vs 585.4 tok/s`) | [`results/colab_cloud_scale_report.json`](results/colab_cloud_scale_report.json) |

---

## Local-to-Colab Hybrid CLI & Python API Toolkit (`ColabHybridClient`)

This repository ships [`python/colab_hybrid_client.py`](python/colab_hybrid_client.py), [`colab_local.bat`](colab_local.bat), and [`scripts/orchestrate_colab_experiment.py`](scripts/orchestrate_colab_experiment.py), wrapping Google's official **`google-colab-cli`** (`uv tool install google-colab-cli`) so you can invoke Colab Cloud GPUs/TPUs (`H100`, `A100`, `L4`, `G4`, `T4`, `v6e1`) directly from your local machine for future large-scale experiments.

### Prerequisites (One-Time Local Setup)
```powershell
# 1. Install Google's official Colab CLI via uv
uv tool install google-colab-cli

# 2. Authenticate once (OAuth2 browser flow or Application Default Credentials)
colab --auth=oauth2 sessions
# (Optional IDE integration: install official VS Code / Antigravity extension `Google.colab`)
```

### Mode A: Direct Local Terminal CLI & One-Shot GPU Execution
On standard developer terminals with direct `wss://` WebSocket connectivity:
```powershell
# 1. Check Colab Pro/Pro+ compute-unit balance, hourly burn rate, and active VMs
.\colab_local.bat status

# 2. Provision highest available GPU automatically (cascades A100 -> L4 -> G4 -> T4)
.\colab_local.bat provision -s exp-gpu --tiers A100,L4,G4,T4

# 3. Mirror local repository (skipping .git, target/, huge weights) to /content/das-tensegrity-os
.\colab_local.bat sync -s exp-gpu --src . --remote-dir /content/das-tensegrity-os

# 4. Stream-execute a local Python script or .ipynb notebook on the remote Colab GPU
.\colab_local.bat exec -s exp-gpu -f scripts/remote_colab_scale_payload.py

# 5. Pull remote JSON/checkpoint artifacts back locally & terminate VM (0 compute-unit leak!)
.\colab_local.bat pull -s exp-gpu --remote /content/colab_cloud_scale_report.json --local results/colab_cloud_scale_report.json
.\colab_local.bat stop -s exp-gpu

# Or run the entire end-to-end 32L/12L/POSIX-Rust orchestration in one command:
python scripts/orchestrate_colab_experiment.py -s exp-gpu --tiers A100,L4,T4
```

### Mode B: Bidirectional Session Adoption & Proxy-Safe HTTPS REST Staging
If you already opened a GPU session in the **Colab Web UI** or **VS Code `Google.colab` kernel picker** (or operate behind a strict HTTP proxy that filters WebSocket upgrades):
```powershell
# 1. Adopt the live Web/IDE Colab GPU session into local CLI control + upload local dataset slices
python scripts/orchestrate_colab_experiment.py -s l4-live --adopt --stage-only

# 2. Trigger `!python3 -u /content/run_staged_bundle.py` in the attached Colab cell, then pull & clean up:
python scripts/orchestrate_colab_experiment.py -s l4-live --pull-and-stop

# Emergency billing safety: terminate ALL active sessions (including [?] orphan web sessions)
.\colab_local.bat stop-all
```

### Mode C: Programmatic Python SDK (`ColabHybridClient`)
```python
from colab_hybrid_client import ColabHybridClient

client = ColabHybridClient()
with client.managed_session("nightly-scale", gpu_tiers=("A100", "L4", "T4")) as gpu_tier:
    print("Allocated Colab GPU:", gpu_tier)
    client.sync_directory("nightly-scale", ".", "/content/das-tensegrity-os")
    print(client.exec_code("nightly-scale", "import torch; print(torch.cuda.get_device_name(0))"))
    client.download_file("nightly-scale", "/content/out.json", "results/out.json")
# Automatically calls `colab stop -s nightly-scale` on exit!
```

---

## Reproducing Locally

### 1. Controlled GPU Training & Symplectic VRAM Audit (PyTorch CUDA)
```bash
python python/train_and_benchmark_gpu.py
```

### 2. Pure-Rust Non-Von-Neumann Tensor Dataflow Microkernel (`std` only, 0 external crates, Windows & Linux)
```bash
cd rust_os_kernel
cargo run --release -- --arena ../checkpoints/das_tensegrity_wt103.tensegrity
```

---

## Monograph & Full Audit Reports

- Final Technical Monograph (LaTeX + Compiled PDF): [`paper/das_tensegrity_os_report.pdf`](paper/das_tensegrity_os_report.pdf) ([`das_tensegrity_os_report.tex`](paper/das_tensegrity_os_report.tex))
- Reproducible Local & Cloud Hardware Telemetry:
  - [`results/colab_cloud_scale_report.json`](results/colab_cloud_scale_report.json) (Colab Pro+ **NVIDIA L4** 32-Layer VRAM + 12-Layer WikiText-103 + 12-vCPU Linux POSIX `mmap` Rust Kernel)
  - [`results/gpu_ablation_report.json`](results/gpu_ablation_report.json) (Local **RTX 4070 Ti SUPER** 3-Way Ablation)
  - [`results/non_von_neumann_os_benchmark.json`](results/non_von_neumann_os_benchmark.json) (Local 24-Thread Windows NT `MapViewOfFile` Rust Kernel)
  - [`results/lean_108_audit_summary.json`](results/lean_108_audit_summary.json) (108 Zero-Import Lean 4.35 Theorems Audit)

## License

MIT License. Copyright © 2026 Ma Kai.
