# patches/

Vendored patches that live outside the ACE-Step source tree but are required
for specific deployment environments. Apply these against the matching
third-party libraries inside the target venv after the standard install.

## Patches

| File | Target | Purpose |
|---|---|---|
| `vector_quantize_pytorch-1.29.1-distributed-fallback.patch` | `vector_quantize_pytorch/lookup_free_quantization.py` (v1.29.1, inside the venv site-packages) | Guard `torch.distributed` import so ROCm builds without distributed support do not crash on module load. |

## Capture metadata

- VM125 (`m-home-6600xt`, RX 6600 XT / gfx1032, ROCm)
- venv: `/opt/ace-step/venv_rocm` (Python 3.12)
- Captured: 2026-05-28
- Upstream ACE-Step HEAD when captured: `dce6214` (`fix(build): track uv.lock ...`)
