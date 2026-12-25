# genmypic

Generate an AI image straight from GitHub Actions using an **INT8-quantized** diffusion model, then download the result as a workflow artifact.

Available models:

- **`sdxl-turbo`** (default) — SDXL-Turbo, 8-step (and above) CFG-distilled SDXL model
- **`hyper-sdxl`** — SDXL 1.0 base + Hyper-SDXL 8-step CFG LoRA
- **`sdxl-1.0`** — standard Stable Diffusion XL 1.0 base model
- **`realistic-vision-5.1`** — Realistic Vision V5.1 (SD 1.5) photorealistic model

## How to use

1. Open the repository's **Actions** tab.
2. Select **Generate Image** (`gen.yml`) and click **Run workflow**.
3. Enter a **prompt** (required string input) and optionally adjust the model, steps, size, or seed.
4. Click **Run workflow** and wait for the job to finish (512×512 with 8 steps takes ~4–7 minutes on the 4-vCPU CPU runner; 20–30 steps take proportionally longer).
5. Download the generated image from the **Artifacts** section of the workflow run (artifact name: `genmypic-image`, kept for 30 days).

The job summary also shows the settings used (model, steps, size, seed, prompt).

### Inputs

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `prompt` | string | cozy cabin prompt | Text prompt describing the image to generate |
| `model` | choice | `sdxl-turbo` | `sdxl-turbo`, `hyper-sdxl`, `sdxl-1.0`, or `realistic-vision-5.1` |
| `steps` | choice | `8` | Sampling steps, **8–30** (plus `100`, `150`, `200`, `300`) |
| `width` / `height` | choice | `512` | 512, 768, or 1024 |
| `seed` | string | `42` | Fixed seed for reproducibility; `-1` picks a random seed |

### Recommended settings per model

| Model | Steps | CFG scale | Sampler | Size |
| --- | --- | --- | --- | --- |
| `sdxl-turbo` | 8–12 | 1.0 (fixed) | euler | 512×512 or 1024×1024 |
| `hyper-sdxl` | 8 | 5.0 (fixed) | euler | 512×512 or 1024×1024 |
| `sdxl-1.0` | 20–30 | 7.0 (fixed) | dpm++2m + karras | 1024×1024 |
| `realistic-vision-5.1` | 20–30 | 5.0 (fixed, model supports 3.5–7) | dpm++2m + karras | 512×512 |

The sampler, CFG scale, and scheduler are chosen automatically based on the selected model. Use the **steps** and **width/height** inputs to tune speed vs. quality.

## How it works

The workflow (`.github/workflows/gen.yml`) runs on `ubuntu-24.04` and:

1. Downloads a prebuilt [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) binary (`sd-cli`), pinned to release `master-1300-43c763e`.
2. Downloads the selected model:
   - **`sdxl-turbo`** (default): [`OlegSkutte/sdxl-turbo-GGUF`](https://huggingface.co/OlegSkutte/sdxl-turbo-GGUF) — `sd_xl_turbo_1.0.q8_0.gguf` (~3.9 GB), a single self-contained SDXL-Turbo checkpoint.
   - **`hyper-sdxl`**: [`kostakoff/stable-diffusion-xl-base-1.0-GGUF`](https://huggingface.co/kostakoff/stable-diffusion-xl-base-1.0-GGUF) — `sd_xl_base_1.0_0_Q8_0.gguf` (~4.2 GB) plus the [`ByteDance/Hyper-SD`](https://huggingface.co/ByteDance/Hyper-SD) `Hyper-SDXL-8steps-CFG-lora.safetensors` LoRA (~750 MB). Hyper-SDXL is designed for 8 steps with CFG.
   - **`sdxl-1.0`**: the same [`kostakoff/stable-diffusion-xl-base-1.0-GGUF`](https://huggingface.co/kostakoff/stable-diffusion-xl-base-1.0-GGUF) `sd_xl_base_1.0_0_Q8_0.gguf` (~4.2 GB) without the Hyper-SDXL LoRA, using standard CFG (7.0) and DPM++ 2M Karras.
   - **`realistic-vision-5.1`**: [`SG161222/Realistic_Vision_V5.1_noVAE`](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) — `Realistic_Vision_V5.1_fp16-no-ema.safetensors` (~2.1 GB, includes the VAE). There is no prebuilt q8_0 GGUF for V5.1, so the workflow loads the fp16 safetensors with `--type q8_0` to quantize it on load. Uses DPM++ 2M Karras with CFG 5.0.
3. Runs `sd-cli` for text-to-image generation on CPU (4 threads, using `nproc`).
4. Uploads the resulting PNG (plus `info.md` with the prompt/settings) via `actions/upload-artifact`.

## Web UI (chat-style create + edit)

The **Web UI (Image Chat)** workflow (`.github/workflows/web_ui.yml`) starts an interactive chat page on the runner and exposes it through a free **Cloudflare Quick Tunnel** (`https://*.trycloudflare.com`).

1. Open **Actions → Web UI (Image Chat) → Run workflow**.
2. Choose a `model` (`realistic-vision-5.1` by default, or `sdxl-turbo`, `hyper-sdxl`, `sdxl-1.0`) and a `timeout_minutes` lifetime (default `330`, max `345`).
3. Wait for the **Start Cloudflare Quick Tunnel and keep web UI online** step; the public URL is printed in the log and in the run's **job summary**.
4. Open the URL:
   - **Create:** type a prompt and click **Generate** (no image attached).
   - **Edit:** click **Add image** (or drag & drop a PNG/JPEG/WebP), describe the change you want, adjust **Edit strength** if needed, and click **Generate**.
   - **Iterate:** click **Edit this image** on a generated result to feed it back into the editor as the next input image.
   - **Settings:** adjust steps, size (512/768/1024), seed, and edit strength from the composer's **Settings** panel.

How it works:

- `web_ui/server.py` is a small Flask app backed by the same pinned `sd-cli` binary and model downloads as `gen.yml`. Text prompts use text-to-image; uploaded images use image-to-image (`sd-cli -i <input> --strength <value>`).
- Because the runner is CPU-only, generation is serialized through a single background worker. `POST /api/generate` returns a job id immediately and the page polls `/api/jobs/<id>` every 2 seconds, keeping each HTTP request short so it works reliably through the Cloudflare tunnel.
- Uploaded images are EXIF-rotated, converted to RGB, and center-cropped to the selected square size before editing.
- `web_ui/index.html` is the self-contained chat interface (no external CDNs or JS dependencies).
- `cloudflared` is downloaded in the workflow (pinned to `2026.12.2`) and runs `cloudflared tunnel --no-autoupdate --url http://127.0.0.1:7860`; the URL changes on every run and only works while that workflow run is active.
- The Quick Tunnel is public and has no login, so anyone with the URL can generate images while the run is online. Each image can take several minutes on CPU (for example ~4–5 minutes for 8 steps at 512×512 with Realistic Vision V5.1).

If you want to run the Web UI locally, install `python3-flask` and `python3-pil`, then:

```bash
SD_CLI=./bin/sd-cli \
SD_MODEL_PATH=./models/Realistic_Vision_V5.1_fp16-no-ema.safetensors \
SD_MODEL_TYPE=q8_0 SD_CFG_SCALE=5.0 SD_SAMPLER=dpm++2m SD_SCHEDULER=karras \
MODEL_NAME=realistic-vision-5.1 DEFAULT_STEPS=20 DEFAULT_WIDTH=512 DEFAULT_HEIGHT=512 \
python3 web_ui/server.py
# open http://127.0.0.1:7860
```

## Example local runs

Download the tool once:

```bash
curl -fsSL -o sd-cpp.zip \
  https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1300-43c763e/sd-master-43c763e-bin-Linux-Ubuntu-24.04-x86_64.zip
mkdir -p bin models output && unzip -q -o sd-cpp.zip -d bin && chmod +x bin/sd-cli
```

SDXL-Turbo (INT8 GGUF, 8 steps):

```bash
curl -fsSL -o models/sd_xl_turbo_1.0.q8_0.gguf \
  https://huggingface.co/OlegSkutte/sdxl-turbo-GGUF/resolve/main/sd_xl_turbo_1.0.q8_0.gguf

./bin/sd-cli \
  -m models/sd_xl_turbo_1.0.q8_0.gguf \
  -p "a cozy wooden cabin in a snowy forest at sunset, warm glowing windows, ultra detailed photograph" \
  --steps 8 --cfg-scale 1.0 --sampling-method euler \
  -W 512 -H 512 -s 42 -t "$(nproc)" \
  -o output/image.png
```

SDXL 1.0 base (INT8 GGUF, 25 steps, DPM++ 2M Karras):

```bash
curl -fsSL -o models/sd_xl_base_1.0_0_Q8_0.gguf \
  https://huggingface.co/kostakoff/stable-diffusion-xl-base-1.0-GGUF/resolve/main/sd_xl_base_1.0_0_Q8_0.gguf

./bin/sd-cli \
  -m models/sd_xl_base_1.0_0_Q8_0.gguf \
  -p "a cozy wooden cabin in a snowy forest at sunset, warm glowing windows, ultra detailed photograph" \
  --steps 25 --cfg-scale 7.0 --sampling-method dpm++2m --scheduler karras \
  -W 1024 -H 1024 -s 42 -t "$(nproc)" \
  -o output/image.png
```

Realistic Vision V5.1 (SD 1.5, q8_0 on load, 25 steps, DPM++ 2M Karras):

```bash
curl -fsSL -o models/Realistic_Vision_V5.1_fp16-no-ema.safetensors \
  https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/resolve/main/Realistic_Vision_V5.1_fp16-no-ema.safetensors

./bin/sd-cli \
  -m models/Realistic_Vision_V5.1_fp16-no-ema.safetensors --type q8_0 \
  -p "a cozy wooden cabin in a snowy forest at sunset, warm glowing windows, ultra detailed photograph" \
  --steps 25 --cfg-scale 5.0 --sampling-method dpm++2m --scheduler karras \
  -W 512 -H 512 -s 42 -t "$(nproc)" \
  -o output/image.png
```

For Hyper-SDXL locally, use the SDXL base GGUF with:

```bash
curl -fsSL -o models/Hyper-SDXL-8steps-CFG-lora.safetensors \
  https://huggingface.co/ByteDance/Hyper-SD/resolve/main/Hyper-SDXL-8steps-CFG-lora.safetensors

./bin/sd-cli \
  -m models/sd_xl_base_1.0_0_Q8_0.gguf \
  --lora-model-dir models \
  -p "a cozy wooden cabin in a snowy forest at sunset, ultra detailed photograph<lora:Hyper-SDXL-8steps-CFG-lora:1>" \
  --steps 8 --cfg-scale 5.0 --sampling-method euler \
  -W 512 -H 512 -s 42 -t "$(nproc)" \
  -o output/image.png
```

## Notes

- Generation runs on CPU. 512×512 with 8 steps is the fastest configuration for `sdxl-turbo` and `hyper-sdxl`; `sdxl-1.0` and `realistic-vision-5.1` are standard (non-distilled) models and need 20–30 steps for good results, so they take noticeably longer.
- `steps` accepts values from 8 to 30 (plus 100, 150, 200, 300; validated in the workflow).
- `sdxl-1.0` and `sdxl-turbo` are SDXL models and work best around 1024×1024; `realistic-vision-5.1` is SD 1.5 and works best at 512×512 (768/1024 are accepted but may show duplication artifacts).
- The pinned `stable-diffusion.cpp` release can be updated in the `env:` block of `gen.yml` (update the release tag, asset name, and URL together).
- Models are downloaded fresh on every run (no model files are stored in the repo). For `realistic-vision-5.1`, the fp16 safetensors file is quantized to q8_0 in memory while loading.
