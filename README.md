# MiniMax-H3-Image on Atlas 800T A3 (1 card, 2 dies) — measurement evidence

Raw artifacts for vLLM-Omni PR #12695
(`[Doc][Hardware][Ascend] Add the 2-NPU command and DiT-offload caveats to the
MiniMax-H3-Image NPU recipe`).

## Environment

- Hardware: Atlas 800T A3, one card = 2 dies x 64 GiB
- CANN 9.2.1, torch 2.10.0+cpu, torch_npu 2.10.0.post7
- vLLM 0.33.0, vLLM-Omni `0.1.dev1+geb8b991ff.npu`
- Model: MiniMax-H3-Image BF16 (127 GB)

## Exact command

```bash
export MODEL=/workspace/model_weights/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

vllm serve "${MODEL}" --omni \
  --host 0.0.0.0 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager --num-gpus 2 --usp 2 --text-encoder-tp-size 2 \
  --diffusion-offload-config '{"mode":"layer","components":["dit"],"layer_options":{"dit":{"weight_transfer":"allgather"}}}'
```

Requests: `POST /v1/images/generations`, `size=4096x4096`,
`num_inference_steps=6`, `guidance_scale=1`, `n=1`, `seed=20269031` /
`20276950`, `generator_device=cpu`, `response_format=b64_json`,
`output_format=png`.

## Files

| File | Content |
| --- | --- |
| `benchmark.output` | Per-request JSON from the two-sample run: zh4k-001 24.892 s, zh4k-002 24.667 s (mean 24.779 s), 4096x4096 PNG, 50,339,724 B each |
| `profiler_excerpt.txt` | `DiffusionPipelineProfiler` lines for a 4096² request: denoise 18.55 s (6 steps), VAE decode 6.0 s, text encode 0.17 s, forward 24.8 s |
| `image_checksums.txt` | md5 of the two PNG outputs |

## Note on the original PNGs

The two 4096² PNG files are ~50 MB each. They are release assets:
- https://github.com/WSY435/h3-image-a3-2die-evidence/releases/download/evidence-v1/zh4k-001-r0.png
- https://github.com/WSY435/h3-image-a3-2die-evidence/releases/download/evidence-v1/zh4k-002-r0.png
