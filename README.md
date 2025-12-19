# Text to Image Generation with DreamShaper

A tool for Open WebUI that generates images from text prompts using ComfyUI with the DreamShaper 8 model. This integration combines Llama language models for prompt enhancement with the DreamShaper diffusion model for high-quality image generation.

## Overview

This tool enables text-to-image generation directly within Open WebUI by leveraging:
- **Llama Models**: For intelligent prompt enhancement and parameter optimization
- **DreamShaper 8**: A fine-tuned Stable Diffusion model for high-quality image generation
- **ComfyUI**: As the backend inference engine

## Features

- **LLM-Powered Prompt Enhancement**: Automatically improves user prompts using Llama models to generate better results
- **Flexible Configuration**: Extensive customization options for image generation parameters
- **Real-time Status Updates**: Progress tracking throughout the generation process
- **Automatic VRAM Management**: Unloads models after generation to free resources
- **Queue Management**: Handles multiple generation requests efficiently
- **Error Handling**: Comprehensive error messages and fallback mechanisms

## Prerequisites

- [Open WebUI](https://github.com/open-webui/open-webui) installation
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) running instance
- DreamShaper 8 model checkpoint (`DreamShaper_8_pruned.safetensors`)
- Python packages: `requests`, `pydantic`

## Installation

1. Copy `llama+dreamshaper_text_to_image.py` to your Open WebUI tools directory

2. Ensure ComfyUI is running and accessible:
   - Default Docker setup: `http://host.docker.internal:8188`
   - Native installation: `http://127.0.0.1:8188`

3. Download and place the DreamShaper 8 model in your ComfyUI `models/checkpoints/` directory

4. Install required Python dependencies:
   ```bash
   pip install requests pydantic
   ```

## Configuration

The tool can be configured through the Valves settings in Open WebUI:

### Connection Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `COMFYUI_BASE_URL` | `http://host.docker.internal:8188` | Base URL for ComfyUI API |
| `POLL_INTERVAL` | `1` | Seconds between status checks |
| `MAX_WAIT_TIME` | `300` | Maximum wait time in seconds (5 minutes) |

### Model Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHECKPOINT_NAME` | `DreamShaper_8_pruned.safetensors` | Checkpoint model to use |
| `DEFAULT_SAMPLER` | `euler` | Default sampler (euler, dpm_2, etc.) |
| `DEFAULT_SCHEDULER` | `normal` | Default scheduler |

### Generation Defaults

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DEFAULT_STEPS` | `20` | Default number of sampling steps |
| `DEFAULT_CFG` | `8.0` | Default CFG scale |
| `DEFAULT_WIDTH` | `1024` | Default image width |
| `DEFAULT_HEIGHT` | `1024` | Default image height |

### Enhancement Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `USE_LLM_PROMPT_ENHANCEMENT` | `true` | Enable LLM-powered prompt enhancement |
| `ENHANCEMENT_MODEL` | `phi3:mini` | Model to use for prompt enhancement |
| `DETAILED_OUTPUT` | `true` | Show detailed generation summary |
| `STOP_LLM_AFTER_GENERATION` | `true` | Prevent additional LLM text after image creation |

## Usage

### Basic Generation

```python
generate_image(prompt="a serene mountain landscape at sunset")
```

### Advanced Generation with Parameters

```python
generate_image(
    prompt="a futuristic cityscape with neon lights",
    negative_prompt="blurry, low quality, distorted",
    steps=30,
    cfg_scale=7.5,
    width=1280,
    height=768,
    sampler="dpm_2",
    scheduler="karras",
    seed=42
)
```

## Parameters

### Required

- `prompt` (str): Text description of the image to generate

### Optional

- `negative_prompt` (str): Things to avoid in the image (default: "text, watermark")
- `steps` (int): Number of sampling steps (default: 20)
- `cfg_scale` (float): CFG scale for guidance (default: 8.0)
- `width` (int): Image width in pixels (default: 1024)
- `height` (int): Image height in pixels (default: 1024)
- `sampler` (str): Sampler to use (default: "euler")
- `scheduler` (str): Scheduler to use (default: "normal")
- `seed` (int): Random seed for reproducibility (optional, auto-generated if not provided)

### Valid Schedulers

- `simple`
- `normal`
- `karras`
- `exponential`
- `sgm_uniform`
- `ddim_uniform`
- `beta`
- `linear_quadratic`
- `kl_optimal`

## LLM Prompt Enhancement

When enabled, the tool uses a Llama model to:
1. Analyze the user's prompt
2. Enhance it with artistic language and specific details
3. Generate an optimized negative prompt
4. Suggest optimal generation parameters (dimensions, steps, CFG scale)
5. Validate and recommend appropriate scheduler settings

This feature significantly improves generation quality by providing well-structured prompts to the image model.

## Workflow

The tool implements a ComfyUI workflow with the following nodes:
- **Checkpoint Loader**: Loads the DreamShaper 8 model
- **CLIP Text Encode**: Processes positive and negative prompts
- **Empty Latent Image**: Creates initial noise pattern
- **KSampler**: Performs the diffusion sampling
- **VAE Decode**: Converts latent image to pixels
- **Save Image**: Saves the final output

## Error Handling

The tool provides detailed error messages for common issues:
- Connection errors when ComfyUI is unavailable
- Timeout errors for long-running generations
- Invalid parameter validation
- Model loading failures

## Resource Management

After successful image generation, the tool automatically:
1. Unloads models from VRAM
2. Frees GPU memory
3. Cleans up temporary resources

This ensures optimal performance when running multiple generation requests.

## License

MIT License

## Version

0.1.0

## Author

Custom implementation for Open WebUI

## Requirements

- requests
- pydantic
- Open WebUI
- ComfyUI
