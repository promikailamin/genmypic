# genmypic

Generate an AI image straight from GitHub Actions using an **INT8-quantized** SDXL model, then download the result as a workflow artifact.

## How to use

1. Open the repository's **Actions** tab.
2. Select **Generate Image** (`gen.yml`) and click **Run workflow**.
3. Enter a **prompt** (required string input) and optionally adjust the negative prompt, model, steps, size, or seed.
4. Click **Run workflow** and wait for the job to finish (~5–10 minutes on the CPU runner at 512×512).
5. Download the generated image from the **Artifacts** section of the workflow run (artifact name: `genmypic-image`, kept for 30 days).

The job summary also shows the settings used (model, steps, size, seed, prompt).

### Inputs

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `prompt` | string | cozy cabin prompt | Text prompt describing the image to generate |
| `negative_prompt` | string | `blurry, low quality, watermark, text` | Things to avoid |
| `model` | choice | `sdxl-turbo` | `sdxl-turbo` or `hyper-sdxl` |
| `steps` | choice | `8` | Sampling steps, **8–10** |
| `width` / `height` | choice | `512` | 512, 768, or 1024 |
| `seed` | string | `42` | Fixed seed for reproducibility; `-1` picks a random seed |

## How it works

The workflow (`.github/workflows/gen.yml`) runs on `ubuntu-24.04` and:

1. Downloads a prebuilt [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) binary (`sd-cli`), pinned to release `master-1300-43c763e`.
2. Downloads an INT8 (`q8_0` GGUF) model from Hugging Face:
   - **`sdxl-turbo`** (default): [`OlegSkutte/sdxl-turbo-GGUF`](https://huggingface.co/OlegSkutte/sdxl-turbo-GGUF) — `sd_xl_turbo_1.0.q8_0.gguf` (~3.9 GB), a single self-contained SDXL-Turbo checkpoint.
   - **`hyper-sdxl`**: [`kostakoff/stable-diffusion-xl-base-1.0-GGUF`](https://huggingface.co/kostakoff/stable-diffusion-xl-base-1.0-GGUF) — `sd_xl_base_1.0_0_Q8_0.gguf` (~4.2 GB) plus the [`ByteDance/Hyper-SD`](https://huggingface.co/ByteDance/Hyper-SD) `Hyper-SDXL-8steps-CFG-lora.safetensors` LoRA (~750 MB). Hyper-SDXL is designed for 8 steps with CFG.
3. Runs `sd-cli` for text-to-image generation with 8–10 sampling steps on CPU (euler sampler, 4 threads by default).
4. Uploads the resulting PNG (plus `info.md` with the prompt/settings) via `actions/upload-artifact`.

## Example local run

```bash
# Tools + INT8 SDXL-Turbo model
curl -fsSL -o sd-cpp.zip \
  https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1300-43c763e/sd-master-43c763e-bin-Linux-Ubuntu-24.04-x86_64.zip
mkdir -p bin models output && unzip -q -o sd-cpp.zip -d bin && chmod +x bin/sd-cli
curl -fsSL -o models/sd_xl_turbo_1.0.q8_0.gguf \
  https://huggingface.co/OlegSkutte/sdxl-turbo-GGUF/resolve/main/sd_xl_turbo_1.0.q8_0.gguf

# 8-step generation
./bin/sd-cli \
  -m models/sd_xl_turbo_1.0.q8_0.gguf \
  -p "a cozy wooden cabin in a snowy forest at sunset, warm glowing windows, ultra detailed photograph" \
  -n "blurry, low quality, watermark, text" \
  --steps 8 --cfg-scale 1.0 --sampling-method euler \
  -W 512 -H 512 -s 42 -t "$(nproc)" \
  -o output/image.png
```

For Hyper-SDXL locally, use the base GGUF with:

```bash
./bin/sd-cli \
  -m models/sd_xl_base_1.0_0_Q8_0.gguf \
  --lora-model-dir models/loras \
  -p "a cozy wooden cabin in a snowy forest at sunset, ultra detailed photograph<lora:Hyper-SDXL-8steps-CFG-lora:1>" \
  --steps 8 --cfg-scale 5.0 --sampling-method euler \
  -W 512 -H 512 -s 42 -t "$(nproc)" \
  -o output/image.png
```

## Notes

- Generation runs on CPU, so higher resolutions (768/1024) and 9–10 steps take noticeably longer. 512×512 with 8 steps is the fastest configuration.
- `steps` is validated to the 8–10 range, as requested.
- The pinned `stable-diffusion.cpp` release can be updated in the `env:` block of `gen.yml` (update the release tag, asset name, and URL together).
- Models are downloaded fresh on every run (no model files are stored in the repo).
