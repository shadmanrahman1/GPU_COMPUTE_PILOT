# Volumetric 3D Medical Imaging Pitfalls

1. **HU Intensity & Dynamic Range**:
   - CT Hounsfield Units (-1024 to +3071) and MRI bias-corrected intensities lose resolution if cast early to FP16/BF16 before windowing/normalization.
   - **Rule**: Perform intensity clipping and z-score/min-max scaling in FP32 before entering AMP autocast blocks.
2. **Anisotropic Voxel Spacing**:
   - Never modify target voxel spacing `(sx, sy, sz)` or patch overlap ratio to "save FLOPs"—that changes physical receptive field and clinical protocol (Rule 3).
3. **Dice / Focal Loss Denominator Collapse**:
   - Summing squared probabilities over large 3D volumes (`128x128x128`) overflows FP16 (max 65504). Always compute Dice/Focal/CE losses in FP32.
4. **Interpolation Integrity**:
   - Images use linear/cubic; segmentation masks MUST remain nearest-neighbor / integer labels.
