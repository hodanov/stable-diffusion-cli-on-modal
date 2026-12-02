[日本語版 README はこちら](README_ja.md)

# Stable Diffusion CLI on Modal

This is a Diffusers-based script for running Stable Diffusion on [Modal](https://modal.com/). This script has no WebUI and only works with CLI. It performs txt2img inference and can upscale/refine outputs.

## Features

1. Image generation using txt2img or img2img.
   ![example for txt2img](assets/20230902_tile_imgs.png)
   Available versions:
   - SDXL
   - [Anima](https://huggingface.co/circlestone-labs/Anima) (anime / illustration, txt2img; see [Anima](#8-anima-anime--illustration))

2. Upscaling

| Before upscaling                                                 | After upscaling                                                  |
| ---------------------------------------------------------------- | ---------------------------------------------------------------- |
| <img src="assets/20230708204347_1172778945_0_0.png" width="300"> | <img src="assets/20230708204347_1172778945_0_2.png" width="300"> |

## Requirements

The app requires the following to run:

- python: >= 3.12
- [uv](https://docs.astral.sh/uv/) (manages the virtual environment and dependencies)
- A token for Modal.

This project uses `uv` to pin the local dependencies (mainly the `modal` CLI) via `pyproject.toml` and `uv.lock`. After installing `uv`, create the environment:

```bash
# Install uv (see https://docs.astral.sh/uv/getting-started/installation/)
brew install uv

# Create .venv and install the locked dependencies
uv sync
```

The heavy ML libraries (torch, diffusers, etc.) live in the Modal container image (`app/pyproject.toml` + `app/uv.lock`) and are not installed locally — running the CLI only needs `modal`.

And you need a modal token to use this script:

```bash
uv run modal token new
```

All `make` targets run through `uv run`, so you don't need to activate the venv manually. Please see [the documentation of Modal](https://modal.com/docs/guide) for modals and tokens.

## Running tests

```bash
make test        # or: uv run pytest
```

The tests run in the local environment (no GPU and no torch) and cover the CLI side plus the config/download logic of the Modal apps. Inference itself is not covered. CI runs the same suite with coverage.

## Getting Started

To use the script, execute the below.

1. git clone the repository.
2. Copy `./app/config.sample.yml` to `./app/config.yml`
3. Open the Makefile and set prompts.
4. Execute `make app_img` command. An application for SDXL will be deployed to Modal.
5. Execute `make prep_sdxl` command. The SDXL model will be downloaded into a Modal Volume. Run it again whenever you change the model in `config.yml`.
6. Execute `make app_vid` command. An application for Wan I2V will be deployed to Modal.
7. Execute `make prep_wan_i2v` command. The Wan I2V model will be downloaded into a Modal Volume.
8. Execute `make img_by_sdxl_txt2img` command.
9. Execute `make vid_by_wan_ti2v` command (TI2V video generation).

`--image-path` accepts any image format Pillow can decode (PNG, AVIF, JPEG, WebP, ...), so an AVIF written to `outputs/` by `make img_by_sdxl_txt2img` can be fed straight back in.

Images are generated and output to the `outputs/` directory.

## Directory structure

```txt
.
├── .env                        # Secrets manager
├── Makefile
├── README.md
├── cmd/                      # A directory with scripts to run inference.
│   ├── outputs/                # Images are outputted this directory.
...
│   └── txt2img_handler.py         # A script to run txt2img inference.
│   └── ti2v_handler.py            # A script to run TI2V inference.
├── tests/                    # Unit tests (`make test`).
│   ├── cli/                    # Tests for cmd/.
│   └── app/                    # Tests for app/ (no GPU needed).
└── app/                # A directory with config and Modal app.
    ├── app_img.py              # Modal app and inference implementation (SDXL)
    ├── app_vid.py              # Modal app and inference implementation (Wan I2V)
    ├── app_anima.py            # Modal app and inference implementation (Anima)
    ├── Dockerfile              # To build a base image.
    ├── config.yml              # To set a model, VAE and optional tools.
    ├── pyproject.toml          # Dependencies installed in the container image.
    └── uv.lock                 # Locked versions of the image dependencies.
```

## How to use

### 1. `git clone` the repository

```bash
git clone https://github.com/hodanov/stable-diffusion-modal.git
cd stable-diffusion-modal
```

### 2. Add hugging_face_token to .env file

Add hugging_face_token to .env file.

This script downloads and uses a model from HuggingFace, but if you want to use a model in a private repository, you will need to set this environment variable.

```txt
HUGGING_FACE_TOKEN="Write your hugging face token here."
```

To download Anima models or LoRAs from Civitai, also set a Civitai API key
(create one under Account Settings → API Keys on Civitai).
Civitai requires it for every download.

```txt
CIVITAI_TOKEN="Write your Civitai API key here."
```

### 3. Add the model to ./app/config.yml

Add the model used for inference. Use the Safetensors file as is. VAE, LoRA, and Textual Inversion are also configurable.

```yml
# ex)
version: "sdxl"
model:
  name: stable-diffusion-xl
  url: https://huggingface.co/replace/with/your/sdxl/model.safetensors # Safetensors file URL.
vae:
  # Optional for SDXL; keep if you provide a custom VAE.
  name: your-sdxl-vae
  url: https://huggingface.co/replace/with/your/sdxl/vae.safetensors
```

For Wan I2V, configure the model repository under `wan_i2v`:

```yml
wan_i2v:
  model:
    name: wan-i2v-a14b
    # Used when safetensors_url is not set.
    # If omitted, Wan-AI/Wan2.2-I2V-A14B-Diffusers is used.
    repo_id: Wan-AI/Wan2.2-I2V-A14B-Diffusers
    # Optional: if provided, this is prioritized over repo_id weights.
    # safetensors_url: https://huggingface.co/user/repo/resolve/main/your.safetensors
```

If you want to use LoRA and Textual Inversion, configure as follows.

```yml
# Example
loras:
  - name: lora_name.safetensors # Specify the LoRA file name. Any name is fine, but the extension `.safetensors` is required.
    url: download_link_here # Specify the download link for the safetensor file.
```

If you want to use SDXL:

```yml
version: "sdxl"
model:
  name: stable-diffusion-xl
  url: https://huggingface.co/xxxx/xxxx
```

### 4. Setting prompts

Set the prompt to Makefile.

```makefile
# ex)
img_by_sdxl_txt2img:
  cd ./cmd && uv run modal run txt2img_handler.py::main \
  --version "sdxl" \
  --prompt "A dog is running on the grass" \
  --n-prompt "" \
  --height 1024 \
  --width 1024 \
  --samples 1 \
  --steps 30 \
  --use-upscaler "True" \
  --output-format "avif"
```

- prompt: Specifies the prompt.
- n-prompt: Specifies a negative prompt.
- height: Specifies the height of the image.
- width: Specifies the width of the image.
- samples: Specifies the number of images to generate.
- steps: Specifies the number of steps.
- seed: Specifies the seed.
- use-upscaler: Enables the upscaler to increase the image resolution.
- output-format: Specifies the output format. Only avif and png are supported.

### 5. Deploy an application

Execute the below command. An application will be deployed on Modal.

```bash
make app
```

After the first deployment, download the models into the Modal Volumes.

```bash
make prep_sdxl
make prep_wan_i2v
```

### 6. Run inference

The txt2img inference is executed with the following command.

```bash
make img_by_sdxl_txt2img
```

### 7. Add or switch models

To add a new model to the volume:

1. Edit `model.name` and `model.url` in `./app/config.yml`.
2. Execute `make prep_sdxl`. The new model will be downloaded into the `sdxl-models` volume. Existing models are kept, so multiple models can live in the volume side by side.
3. Execute `make app_img`. This redeploys the app so the container picks up the new `config.yml` (no model download runs, only a quick layer update).

Steps 2 and 3 can be run at once with `make switch_sdxl`.

To switch to a model that is already in the volume, just edit `./app/config.yml` and execute `make app_img`. Running `make prep_sdxl` again is harmless: the download is skipped when the model already exists.

You can inspect or clean up the volume with the Modal CLI:

```bash
uv run modal volume ls sdxl-models
uv run modal volume rm sdxl-models /<model name>
```

To force a re-download (e.g. the URL changed but the model name stayed the same), remove the model from the volume first and then execute `make prep_sdxl`.

### 8. Anima (anime / illustration)

[Anima](https://huggingface.co/circlestone-labs/Anima) is a 2B text-to-image model for anime and illustrations. It is built on Cosmos-Predict2 with a Qwen3 text encoder and the Qwen-Image VAE, and runs through diffusers' `AnimaModularPipeline` in its own Modal app (`anima-cli`, volume `anima-models`, L4 / A10G / L40S GPU).

> **License:** Anima is released under the CircleStone Labs Non-Commercial License (plus the NVIDIA Open Model License). You may not use the model itself commercially, for example behind a paid API. You may use the generated images commercially.

1. Configure the `anima` section of `./app/config.yml` (see `config.sample.yml`).
2. Execute `make app_anima` to deploy the app.
3. Execute `make prep_anima`. It downloads `circlestone-labs/Anima-Base-v1.0-Diffusers`. When `transformer_url` is set, it also converts that ComfyUI single-file checkpoint (Turbo or Aesthetic) into the transformer and text conditioner.
4. Execute `make img_by_anima_txt2img`.

Recommended settings, from the model card:

| Variant (`transformer_url`)        | Steps | `guidance_scale` |
| ---------------------------------- | ----- | ---------------- |
| Turbo (`anima-turbo-v1.1`)         | 8-12  | 1.0              |
| Aesthetic (`anima-aesthetic-v1.1`) | 30-50 | 4.0-5.0          |
| Base (no `transformer_url`)        | 30-50 | 4.0-5.0          |

- `--guidance-scale` overrides `anima.model.guidance_scale` for a single run.
- At 1.0, the negative prompt is not used.
- Sizes must be between 512x512 and 1536x1536 pixels. They are rounded to a multiple of 16.
- `--use-upscaler "True"` re-renders the image with img2img at up to 2x, capped at 1536x1536 pixels.
- Prompts take Danbooru-style tags (lowercase, spaces instead of underscores), natural language, or both.
  - Prefix artists with `@`.
  - A good start is `masterpiece, best quality, score_7, safe,` followed by your tags.
  - Avoid `score_*` tags with the Aesthetic variant.
- An empty `--n-prompt` uses the model card's recommended negative prompt.
- Only diffusers' FlowMatch Euler scheduler is available. The model card's ComfyUI samplers (`er_sde`, `beta57`) are not.
- `transformer_url` and `loras[].url` also accept a Civitai download link:
  the link of the Download button on the model page, such as
  `https://civitai.com/api/download/models/<numeric model version id>`.
  Set `CIVITAI_TOKEN` in `.env`. Only safetensors files are supported.

Thank you.
