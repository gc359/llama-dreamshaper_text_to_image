"""
title: Text to Image (DreamShaper)
description: Generate images from text prompts using ComfyUI with DreamShaper 8 model. Requires a running ComfyUI instance.
author: custom
version: 0.1.0
license: MIT
requirements: requests
"""

import requests
import json
import time
import uuid
from typing import Optional
from pydantic import BaseModel, Field

# Import Open WebUI utilities for calling models
try:
    from open_webui.main import generate_chat_completions

    OPENWEBUI_AVAILABLE = True
except ImportError:
    OPENWEBUI_AVAILABLE = False


class Tools:
    class Valves(BaseModel):
        COMFYUI_BASE_URL: str = Field(
            default="http://host.docker.internal:8188",
            description="Base URL for ComfyUI API. Use 'http://host.docker.internal:8188' for Docker, or 'http://127.0.0.1:8188' for native installations",
        )
        DEFAULT_STEPS: int = Field(
            default=20, description="Default number of sampling steps"
        )
        DEFAULT_CFG: float = Field(default=8.0, description="Default CFG scale")
        DEFAULT_WIDTH: int = Field(default=1024, description="Default image width")
        DEFAULT_HEIGHT: int = Field(default=1024, description="Default image height")
        DEFAULT_SAMPLER: str = Field(
            default="euler", description="Default sampler (euler, dpm_2, etc.)"
        )
        DEFAULT_SCHEDULER: str = Field(
            default="normal", description="Default scheduler"
        )
        CHECKPOINT_NAME: str = Field(
            default="DreamShaper_8_pruned.safetensors",
            description="Checkpoint model to use",
        )
        POLL_INTERVAL: int = Field(
            default=1, description="Seconds between status checks"
        )
        MAX_WAIT_TIME: int = Field(
            default=300, description="Maximum wait time in seconds (5 minutes)"
        )
        USE_LLM_PROMPT_ENHANCEMENT: bool = Field(
            default=True,
            description="Let the LLM enhance prompts by extracting positive/negative elements and suggesting optimal parameters",
        )
        ENHANCEMENT_MODEL: str = Field(
            default="phi3:mini",
            description="Model to use for prompt enhancement (use the model ID, not the display name). Leave empty to use current chat model.",
        )
        DETAILED_OUTPUT: bool = Field(
            default=True,
            description="Show detailed generation summary. If disabled, returns minimal output to let the chat model respond naturally",
        )
        STOP_LLM_AFTER_GENERATION: bool = Field(
            default=True,
            description="Prevent the LLM from generating additional text after the image is created. Recommended: True",
        )

    def __init__(self):
        self.valves = self.Valves()

    async def generate_image(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        sampler: Optional[str] = None,
        scheduler: Optional[str] = None,
        seed: Optional[int] = None,
        __event_emitter__=None,
        __event_call__=None,
        __user__=None,
        __request__=None,
    ) -> str:
        """
        Generate an image from a text prompt using ComfyUI with DreamShaper model.

        :param prompt: Text description of the image to generate
        :param negative_prompt: Optional negative prompt (things to avoid in the image)
        :param steps: Number of sampling steps (default: 20)
        :param cfg_scale: CFG scale for guidance (default: 8.0)
        :param width: Image width in pixels (default: 1024)
        :param height: Image height in pixels (default: 1024)
        :param sampler: Sampler to use (default: euler)
        :param scheduler: Scheduler to use (default: normal)
        :param seed: Random seed for reproducibility (optional)
        """

        # Log entry to track multiple calls
        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"🔵 Tool called with prompt: {prompt[:50]}...",
                        "done": False,
                    },
                }
            )

        # Use default values if not provided
        steps = steps or self.valves.DEFAULT_STEPS
        cfg_scale = cfg_scale or self.valves.DEFAULT_CFG
        width = width or self.valves.DEFAULT_WIDTH
        height = height or self.valves.DEFAULT_HEIGHT
        sampler = sampler or self.valves.DEFAULT_SAMPLER
        scheduler = scheduler or self.valves.DEFAULT_SCHEDULER

        # Generate seed if not provided - ensure it's different each time
        if seed is None:
            import random

            seed = random.randint(1, 2**32 - 1)
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🎲 Generated random seed: {seed}",
                            "done": False,
                        },
                    }
                )

        # LLM-assisted prompt enhancement
        if (
            self.valves.USE_LLM_PROMPT_ENHANCEMENT
            and self.valves.ENHANCEMENT_MODEL
            and OPENWEBUI_AVAILABLE
            and __user__
        ):
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "🤖 Analyzing your prompt...",
                            "done": False,
                        },
                    }
                )

            try:
                import asyncio

                enhancement_prompt = f"""You are a prompt engineering assistant for image generation. Analyze the user's request and enhance it for optimal results.

User's request: "{prompt}"
Current negative prompt: "{negative_prompt or 'text, watermark'}"

Please provide:
1. An enhanced positive prompt (detailed, specific, artistic language)
2. An enhanced negative prompt (things to avoid)
3. Recommended image dimensions (width and height - common sizes: 512, 768, 1024, 1280)
4. Recommended steps (between 15-40)
5. Recommended CFG scale (between 5-12)

IMPORTANT: Only use these valid scheduler values: simple, normal, karras, exponential
DO NOT use: cosine, ddim_uniform, sgm_uniform (these will cause errors)

Format your response as JSON:
{{
    "positive_prompt": "enhanced positive prompt here",
    "negative_prompt": "enhanced negative prompt here",
    "width": 1024,
    "height": 1024,
    "steps": 25,
    "cfg_scale": 7.5,
    "scheduler": "normal",
    "reasoning": "brief explanation of choices"
}}

Only respond with valid JSON, no other text."""

                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"💭 Calling {self.valves.ENHANCEMENT_MODEL}...",
                                "done": False,
                            },
                        }
                    )

                # Call the enhancement model using Open WebUI's internal function
                # Import User model for proper type handling
                from pydantic import BaseModel

                class User(BaseModel):
                    id: str
                    email: str
                    name: str
                    role: str

                # Create User object from __user__ dict
                user_obj = User(**__user__)

                # Prepare the body/form_data
                form_data = {
                    "model": self.valves.ENHANCEMENT_MODEL,
                    "messages": [{"role": "user", "content": enhancement_prompt}],
                    "stream": False,
                }

                # Call with correct signature: (request, body, user)
                enhancement_result = await generate_chat_completions(
                    __request__, form_data, user_obj
                )

                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "📝 Processing LLM suggestions...",
                                "done": False,
                            },
                        }
                    )

                if enhancement_result:
                    import json as json_module

                    # Extract the response text - handle StreamingResponse objects
                    response_text = None

                    # If it's a dict (OpenAI-style response)
                    if isinstance(enhancement_result, dict):
                        if "choices" in enhancement_result:
                            response_text = enhancement_result["choices"][0]["message"][
                                "content"
                            ]
                        else:
                            response_text = str(enhancement_result)
                    # If it's a string
                    elif isinstance(enhancement_result, str):
                        response_text = enhancement_result
                    # If it has body_iterator (StreamingResponse from generate_chat_completions)
                    elif hasattr(enhancement_result, "body_iterator"):
                        # Collect all chunks from the streaming response
                        chunks = []
                        async for chunk in enhancement_result.body_iterator:
                            if isinstance(chunk, bytes):
                                chunk_str = chunk.decode("utf-8")
                            else:
                                chunk_str = str(chunk)
                            chunks.append(chunk_str)

                        # Join all chunks
                        full_response = "".join(chunks)

                        # Try to extract content from SSE format: "data: {...}\n\n"
                        lines = full_response.strip().split("\n")
                        for line in reversed(lines):
                            if line.startswith("data: "):
                                try:
                                    data = json_module.loads(
                                        line[6:]
                                    )  # Remove 'data: ' prefix
                                    if "choices" in data and len(data["choices"]) > 0:
                                        if "delta" in data["choices"][0]:
                                            content = data["choices"][0]["delta"].get(
                                                "content", ""
                                            )
                                            if content:
                                                response_text = (
                                                    response_text or ""
                                                ) + content
                                        elif "message" in data["choices"][0]:
                                            response_text = data["choices"][0][
                                                "message"
                                            ]["content"]
                                            break
                                except:
                                    continue

                        # If still no text, try parsing as plain JSON
                        if not response_text:
                            try:
                                data = json_module.loads(full_response)
                                if "choices" in data:
                                    response_text = data["choices"][0]["message"][
                                        "content"
                                    ]
                            except:
                                response_text = full_response
                    else:
                        response_text = str(enhancement_result)

                    if not response_text:
                        raise Exception("Could not extract response text from LLM")

                    # Remove markdown code blocks if present
                    if "```json" in response_text:
                        response_text = response_text.split("```json")[1].split("```")[
                            0
                        ]
                    elif "```" in response_text:
                        response_text = response_text.split("```")[1].split("```")[0]

                    try:
                        enhanced = json_module.loads(response_text.strip())

                        if __event_emitter__:
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": "🔧 Applying prompt enhancements...",
                                        "done": False,
                                    },
                                }
                            )

                        # Valid scheduler options for ComfyUI
                        VALID_SCHEDULERS = [
                            "simple",
                            "normal",
                            "karras",
                            "exponential",
                            "sgm_uniform",
                            "ddim_uniform",
                            "beta",
                            "linear_quadratic",
                            "kl_optimal",
                        ]

                        # Update parameters with LLM suggestions (only if not explicitly provided by user)
                        original_prompt = prompt
                        prompt = enhanced.get("positive_prompt", prompt)
                        negative_prompt = enhanced.get(
                            "negative_prompt", negative_prompt or "text, watermark"
                        )

                        if not width:
                            width = enhanced.get("width", self.valves.DEFAULT_WIDTH)
                        if not height:
                            height = enhanced.get("height", self.valves.DEFAULT_HEIGHT)
                        if not steps:
                            steps = enhanced.get("steps", self.valves.DEFAULT_STEPS)
                        if not cfg_scale:
                            cfg_scale = enhanced.get(
                                "cfg_scale", self.valves.DEFAULT_CFG
                            )

                        # Validate and apply scheduler if provided
                        if not scheduler and "scheduler" in enhanced:
                            suggested_scheduler = enhanced.get("scheduler")
                            if suggested_scheduler in VALID_SCHEDULERS:
                                scheduler = suggested_scheduler

                        if __event_emitter__:
                            reasoning = enhanced.get("reasoning", "Prompt enhanced")
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": f"✨ Enhancement complete! {reasoning}",
                                        "done": False,
                                    },
                                }
                            )
                    except Exception as e:
                        # If JSON parsing fails, continue with original params
                        if __event_emitter__:
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": "⚠️ Using original prompt (enhancement parsing failed)",
                                        "done": False,
                                    },
                                }
                            )
            except Exception as e:
                # If any error occurs, continue with original params
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⚠️ Using original prompt (enhancement error: {str(e)[:50]})",
                                "done": False,
                            },
                        }
                    )

        # Ensure negative_prompt always has a valid value for ComfyUI
        if not negative_prompt or (
            isinstance(negative_prompt, str) and negative_prompt.strip() == ""
        ):
            negative_prompt = "text, watermark"

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"🎨 Preparing generation: {width}x{height}, {steps} steps, CFG {cfg_scale}",
                        "done": False,
                    },
                }
            )

        try:
            # Validate scheduler one more time before building workflow
            VALID_SCHEDULERS = [
                "simple",
                "normal",
                "karras",
                "exponential",
                "sgm_uniform",
                "ddim_uniform",
                "beta",
                "linear_quadratic",
                "kl_optimal",
            ]
            if scheduler not in VALID_SCHEDULERS:
                scheduler = self.valves.DEFAULT_SCHEDULER
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⚠️ Invalid scheduler detected, using default: {scheduler}",
                                "done": False,
                            },
                        }
                    )

            # Build the workflow
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "⚙️ Building ComfyUI workflow...",
                            "done": False,
                        },
                    }
                )

            # Ensure prompts are proper strings (not None, not empty)
            if not isinstance(prompt, str) or not prompt.strip():
                prompt = "a beautiful image"
            if not isinstance(negative_prompt, str) or not negative_prompt.strip():
                negative_prompt = "text, watermark"

            workflow = self._build_workflow(
                prompt=prompt,
                negative_prompt=negative_prompt,
                steps=steps,
                cfg_scale=cfg_scale,
                width=width,
                height=height,
                sampler=sampler,
                scheduler=scheduler,
                seed=seed,
            )

            # Generate a unique client ID
            client_id = str(uuid.uuid4())

            # Submit the prompt to ComfyUI
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "📤 Submitting to ComfyUI server...",
                            "done": False,
                        },
                    }
                )

            prompt_response = requests.post(
                f"{self.valves.COMFYUI_BASE_URL}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            prompt_response.raise_for_status()
            prompt_id = prompt_response.json()["prompt_id"]

            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"✅ Job queued (ID: {prompt_id[:8]}...)",
                            "done": False,
                        },
                    }
                )

            # Poll for completion
            start_time = time.time()
            last_status = ""
            last_update_time = start_time

            while True:
                if time.time() - start_time > self.valves.MAX_WAIT_TIME:
                    raise TimeoutError(
                        f"Image generation exceeded {self.valves.MAX_WAIT_TIME} seconds"
                    )

                # Check history
                history_response = requests.get(
                    f"{self.valves.COMFYUI_BASE_URL}/history/{prompt_id}"
                )
                history_response.raise_for_status()
                history = history_response.json()

                if prompt_id in history:
                    history_item = history[prompt_id]
                    status = history_item.get("status", {})

                    # Check if completed
                    if (
                        status.get("status_str") == "success"
                        or "outputs" in history_item
                    ):
                        outputs = history_item.get("outputs", {})

                        # Look for image output (node 9 is SaveImage)
                        image_url = None
                        for node_id, node_output in outputs.items():
                            if "images" in node_output:
                                images = node_output["images"]
                                if images:
                                    filename = images[0]["filename"]
                                    subfolder = images[0].get("subfolder", "")
                                    image_type = images[0].get("type", "output")
                                    image_url = f"{self.valves.COMFYUI_BASE_URL}/view?filename={filename}&subfolder={subfolder}&type={image_type}"
                                    break

                        if image_url:
                            elapsed_time = int(time.time() - start_time)
                            if __event_emitter__:
                                await __event_emitter__(
                                    {
                                        "type": "status",
                                        "data": {
                                            "description": f"✅ Image generated in {elapsed_time}s!",
                                            "done": True,
                                        },
                                    }
                                )

                                await __event_emitter__(
                                    {
                                        "type": "message",
                                        "data": {
                                            "content": f"![Generated Image]({image_url})"
                                        },
                                    }
                                )

                            # Create output based on DETAILED_OUTPUT setting
                            if self.valves.DETAILED_OUTPUT:
                                # Very clear that the task is done
                                result = (
                                    f"✓ Image created successfully and displayed above."
                                )
                            else:
                                # Minimal but clear
                                result = "✓ Image created."

                            # Unload models from VRAM immediately after generation
                            try:
                                if __event_emitter__:
                                    await __event_emitter__(
                                        {
                                            "type": "status",
                                            "data": {
                                                "description": "🧹 Unloading models from VRAM...",
                                                "done": False,
                                            },
                                        }
                                    )

                                unload_response = requests.post(
                                    f"{self.valves.COMFYUI_BASE_URL}/free",
                                    json={"unload_models": True},
                                )

                                if unload_response.status_code == 200:
                                    if __event_emitter__:
                                        await __event_emitter__(
                                            {
                                                "type": "status",
                                                "data": {
                                                    "description": "✅ Models unloaded from VRAM",
                                                    "done": True,
                                                },
                                            }
                                        )
                            except Exception as unload_error:
                                # Don't fail the whole generation if unload fails
                                if __event_emitter__:
                                    await __event_emitter__(
                                        {
                                            "type": "status",
                                            "data": {
                                                "description": f"⚠️ Could not unload models: {str(unload_error)[:50]}",
                                                "done": False,
                                            },
                                        }
                                    )

                            return result
                        else:
                            raise Exception(
                                "Image generation completed but no output file found"
                            )

                    elif status.get("status_str") == "error":
                        error_msg = status.get("messages", [["Unknown error"]])[0][0]
                        raise Exception(f"ComfyUI error: {error_msg}")

                # Get queue status for progress updates
                current_time = time.time()
                elapsed = int(current_time - start_time)

                queue_response = requests.get(f"{self.valves.COMFYUI_BASE_URL}/queue")
                queue_response.raise_for_status()
                queue_data = queue_response.json()

                # Check if still in queue
                queue_running = queue_data.get("queue_running", [])
                queue_pending = queue_data.get("queue_pending", [])

                # Update status every 2 seconds
                if current_time - last_update_time >= 2:
                    last_update_time = current_time

                    if queue_running:
                        current_status = f"🎨 Generating image... ({elapsed}s elapsed)"
                        if current_status != last_status:
                            last_status = current_status
                            if __event_emitter__:
                                await __event_emitter__(
                                    {
                                        "type": "status",
                                        "data": {
                                            "description": current_status,
                                            "done": False,
                                        },
                                    }
                                )
                    elif queue_pending:
                        # Find our position in queue
                        our_position = None
                        for idx, item in enumerate(queue_pending):
                            if len(item) > 1 and item[1] == prompt_id:
                                our_position = idx + 1
                                break

                        if our_position:
                            current_status = f"⏳ Waiting in queue (position: {our_position}/{len(queue_pending)}) - {elapsed}s"
                        else:
                            current_status = f"⏳ In queue... ({elapsed}s elapsed)"

                        if current_status != last_status:
                            last_status = current_status
                            if __event_emitter__:
                                await __event_emitter__(
                                    {
                                        "type": "status",
                                        "data": {
                                            "description": current_status,
                                            "done": False,
                                        },
                                    }
                                )

                time.sleep(self.valves.POLL_INTERVAL)

        except requests.exceptions.ConnectionError:
            error_msg = f"**Connection Error** ❌\n\nI couldn't connect to ComfyUI at `{self.valves.COMFYUI_BASE_URL}`.\n\n**Please check:**\n- Is ComfyUI running?\n- Is the URL correct in the tool settings?\n- Are both services able to communicate?"
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {"description": "❌ Connection failed", "done": True},
                    }
                )
            return error_msg

        except Exception as e:
            error_msg = f"**Generation Error** ❌\n\nSomething went wrong while generating your image:\n\n`{str(e)}`\n\nPlease try again or check the ComfyUI logs for more details."
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {"description": f"❌ Error occurred", "done": True},
                    }
                )
            return error_msg

    def _build_workflow(
        self,
        prompt: str,
        negative_prompt: str,
        steps: int,
        cfg_scale: float,
        width: int,
        height: int,
        sampler: str,
        scheduler: str,
        seed: int,
    ) -> dict:
        """Build the ComfyUI workflow with the given parameters"""

        workflow = {
            "3": {
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg_scale,
                    "sampler_name": sampler,
                    "scheduler": scheduler,
                    "denoise": 1,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
                "class_type": "KSampler",
                "_meta": {"title": "KSampler"},
            },
            "4": {
                "inputs": {"ckpt_name": self.valves.CHECKPOINT_NAME},
                "class_type": "CheckpointLoaderSimple",
                "_meta": {"title": "Load Checkpoint"},
            },
            "5": {
                "inputs": {"width": width, "height": height, "batch_size": 1},
                "class_type": "EmptyLatentImage",
                "_meta": {"title": "Empty Latent Image"},
            },
            "6": {
                "inputs": {"text": prompt, "clip": ["4", 1]},
                "class_type": "CLIPTextEncode",
                "_meta": {"title": "CLIP Text Encode (Prompt)"},
            },
            "7": {
                "inputs": {"text": negative_prompt, "clip": ["4", 1]},
                "class_type": "CLIPTextEncode",
                "_meta": {"title": "CLIP Text Encode (Negative Prompt)"},
            },
            "8": {
                "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
                "class_type": "VAEDecode",
                "_meta": {"title": "VAE Decode"},
            },
            "9": {
                "inputs": {"filename_prefix": "ComfyUI", "images": ["8", 0]},
                "class_type": "SaveImage",
                "_meta": {"title": "Save Image"},
            },
        }

        return workflow
