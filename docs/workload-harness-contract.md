# ComputePilot V2 — Workload Harness Contract

ComputePilot V2 supports two integration tiers defined in `python/computepilot_worker/harness.py` and `schemas/workload.schema.json`. Both tiers enforce `preserve_training_protocol` and read-only `protected_paths` (`eval/**`, `datasets/**`, `checkpoints/**`, `policies/**`, `schemas/**`).

---

## 1. Level 1: Zero-Touch CLI Wrapper (`ZeroTouchCommandHarness`)

Use **Level 1** when you want to benchmark or profile an existing training command without modifying user source code.

### Schema & Invocation

In `schemas/workload.schema.json`, a Level 1 workload supplies `command` (either a string or an `argv` array) along with `working_dir`, `batch_size`, `steps`, `warmup_steps`, and `seed`.

### Security & Execution Contract

`ZeroTouchCommandHarness` enforces the following invariants before spawning a subprocess:

1. **No Shell Execution:** Always runs with `shell=False`.
2. **Shell Injection Rejection:** Rejects commands or arguments containing shell metacharacters (`;`, `&`, `|`, `` ` ``, `$`, `>`, `<`, `\n`, `\r`).
3. **Executable Allowlist:** `argv[0]` (or its basename) must appear in `allowed_executables` (default: `python`, `python3`, `.venv/bin/python`, `.venv/bin/python3`, `sys.executable`, or policy-configured executables).
4. **Environment Allowlist:** Passes only policy-permitted environment variables (`CUDA_VISIBLE_DEVICES`, `PYTORCH_CUDA_ALLOC_CONF`, `TORCH_LOGS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `COMPUTEPILOT_SEED`, etc.).
5. **Timeout Guard:** Terminates runs exceeding `timeout_sec` (`timed_out: true`, `exit_code: -1`).
6. **Secret Redaction:** Filters `stdout` and `stderr` with `redact_text` before returning or persisting logs.

### Returned Telemetry & Limitations

Level 1 returns `{command, exit_code, ok, timed_out, wall_clock_sec, stdout, stderr}` plus external NVML hardware telemetry. Because Level 1 treats the training script as a black box, it provides **end-to-end wall-clock and resource measurements (G0)**, whereas fine-grained per-step tensor parity (**G1–G3**) and automated domain evaluation (**G4**) require either structured worker callbacks or upgrading to a **Level 2 `WorkloadHarness`**.

---

## 2. Level 2: Deterministic PyTorch `WorkloadHarness` ABC

Use **Level 2** (`computepilot_worker.harness.WorkloadHarness`) for full-rigor GPU optimization with automated **G0–G5** gates, separated `torch.compile` timing, and deterministic diffusion/medical validation.

### Required & Optional Interface (`python/computepilot_worker/harness.py`)

```python
class WorkloadHarness(ABC):
    name: str = "workload"
    kind: str = "custom"  # vanilla_ddpm | conditional_ddpm | segmentation_unet | custom
    default_batch_size: int = 4

    def seed_everything(self, seed: int) -> None: ...

    @abstractmethod
    def build_model(self, device: torch.device | str) -> nn.Module: ...

    def build_optimizer(
        self,
        model: nn.Module,
        technique_cfg: dict[str, Any] | None = None,
    ) -> Optimizer: ...

    @abstractmethod
    def get_fixed_batch(
        self,
        batch_size: int,
        seed: int,
        device: torch.device | str,
    ) -> Any: ...

    @abstractmethod
    def train_step(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        batch: Any,
        adapter_ctx: Any = None,
    ) -> dict[str, torch.Tensor]: ...

    def evaluate_scientific(
        self,
        model: nn.Module,
        device: torch.device | str,
    ) -> dict[str, Any] | None: ...
```

### Method-by-Method Contract

1. **`seed_everything(self, seed: int) -> None`**
   Deterministically seeds Python `random`, `numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed`, and `torch.cuda.manual_seed_all`. Called before building models and before baseline/candidate comparison windows.
2. **`build_model(self, device) -> nn.Module`** *(abstractmethod)*
   Instantiates the model with identical architecture and initialization weights on `device` when preceded by `seed_everything(seed)`. Must not alter layer structure or loss formulation across candidate techniques.
3. **`build_optimizer(self, model, technique_cfg=None) -> Optimizer`**
   Constructs the optimizer while preserving mathematical update semantics (`lr`, `betas`, `eps`, `weight_decay`). By default delegates to `computepilot_worker.torch_adapter.build_optimizer_with_adapter` so techniques such as fused `AdamW` can be toggled via `technique_cfg` without mutating hyperparameters.
4. **`get_fixed_batch(self, batch_size, seed, device) -> Any`** *(abstractmethod)*
   Returns a deterministic fixed input/target batch on `device` for G1–G3 parity checks and steady-state step benchmarking.
5. **`train_step(self, model, optimizer, batch, adapter_ctx=None) -> dict[str, torch.Tensor]`** *(abstractmethod)*
   Executes exactly one forward pass, loss computation, backward pass, and optimizer step using the supplied `adapter_ctx` (e.g., AMP `autocast` + `GradScaler`, TF32 context, or compiled forward). Must return `{"loss": Tensor, "output": Tensor}` for G1/G2 finite and parity checks.
6. **`evaluate_scientific(self, model, device) -> dict[str, Any] | None`** *(optional)*
   Executes domain/scientific validation on held-out or deterministic validation data (e.g., medical segmentation `dsc`, `hd95`, `assd`, `nsd`, or generative `fid`). Returning `None` means G4 cannot be verified; any candidate passing G0–G3 alone is capped at `provisional_candidate`.

---

## 3. Fixed Diffusion `(t, eps)` Seeding Requirement

For diffusion workloads (`kind` in `{"vanilla_ddpm", "conditional_ddpm"}`), naive training loops sample random timesteps `t ~ Uniform(0, T)` and Gaussian noise `eps ~ N(0, I)` inside `train_step`. If `t` and `eps` vary between Baseline A and Candidate B:
- Per-step loss values and gradient directions are incomparable.
- G1 forward parity and G2 backward gradient cosine similarity will fail due to Monte Carlo variance rather than numerical error.

**Contract Rule:** In diffusion `WorkloadHarness` implementations, `get_fixed_batch(batch_size, seed, device)` MUST deterministically generate and embed both **`t`** (timesteps) and **`eps`** (noise tensor) alongside clean samples `x0` (and conditioning inputs/masks for `conditional_ddpm`) using an isolated RNG seeded from `seed`. `train_step` MUST consume `batch["t"]` and `batch["eps"]` rather than re-sampling inside the step during validation/benchmark comparisons.

---

## 4. Harness Discovery (`load_harness`)

`computepilot_worker.harness.load_harness(module_path_or_spec)` resolves a Level 2 harness from either a `.py` file path or a Python module spec (optionally `pkg.mod:ClassName`) in priority order:
1. Explicit `:ClassName` suffix if provided.
2. Module-level `get_harness()` factory returning a `WorkloadHarness` instance.
3. Module-level `HARNESS_CLASS` attribute referencing a `WorkloadHarness` subclass.
4. First non-abstract `WorkloadHarness` subclass defined in the target module.
