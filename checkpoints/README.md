# Weights

The weights are too large for git and are distributed separately.

<!-- TODO: add the download link (Hugging Face Hub, or GitHub release assets; each file is under 2 GB). -->

| File | Size | Contents |
|---|---|---|
| `jasper_backbone.safetensors` | 0.44 GB | frozen JASPER backbone (shared) |
| `spark-360m-single-stage.safetensors` | 1.66 GB | single-stage model |
| `spark-360m-s1deep-stage1.safetensors` | 1.66 GB | stage 1 (ASR only), S1-deep |
| `spark-360m-s1deep-stage2.safetensors` | 1.66 GB | stage 2 from S1-deep |

The weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(attribution, non-commercial use only).

All files are float32 safetensors. Check downloads with `sha256sum -c SHA256SUMS`.

The SPARK files hold every weight except the frozen JASPER backbone, which is read
from `jasper_backbone.safetensors` (or from the path in the `SPARK_JASPER`
environment variable) when the model is built.
