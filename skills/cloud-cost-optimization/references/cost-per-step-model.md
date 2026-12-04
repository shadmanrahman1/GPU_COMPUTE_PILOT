# Throughput-per-Dollar Decision Model

A faster GPU is only cheaper if its speedup ratio exceeds its price ratio:

`Break-Even Ratio = Hourly_Rate_B / Hourly_Rate_A`

- Example: GPU B costs `3.0x` GPU A per hour (`$3.00/hr` vs `$1.00/hr`).
  - If GPU B is `3.5x` faster per step -> GPU B is **cheaper per epoch** (`0.86x` cost) AND faster.
  - If GPU B is `2.0x` faster per step -> GPU B costs **1.5x more per epoch**.
- Always check **VRAM fit** (`memory-optimization`) first: fitting a larger batch on a mid-tier SKU often beats under-utilizing a flagship SKU.
