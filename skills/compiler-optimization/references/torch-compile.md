# torch.compile Mode Selection Guide

| Mode | CUDA Graphs | Kernel Autotune | Best For | Risks |
| :--- | :--- | :--- | :--- | :--- |
| `default` | No | Minimal | General training/inference, dynamic shapes | Lower dispatch reduction than CUDA Graphs |
| `reduce-overhead` | Yes | Minimal | Small-batch, launch-bound static shapes | Fails or leaks memory on dynamic shapes / host syncs |
| `max-autotune` | Yes (optional no-cudagraphs) | Heavy GEMM/Triton | Long runs with large static matmuls | Long compile times (minutes) |
| `max-autotune-no-cudagraphs` | No | Heavy | Matmul-heavy models with minor shape changes | Long initial compile warmup |

## Net ROI Rule

Always compare:
`T_total_compiled = T_compile_warmup + N_steps * T_step_compiled`
against `N_steps * T_step_eager`. A 15% per-step speedup that spends 90 seconds compiling loses money on a 120-second fine-tuning run.
