# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import functools
import math
from typing import List

import torch
import torch.utils.checkpoint
from torch import nn
from torchvision import transforms as v2

from transformers import PretrainedConfig, PreTrainedModel, AutoProcessor
from transformers import (
    LlavaOnevisionForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2Config,
)

from diffusers.models.normalization import RMSNorm
from diffusers import SanaTransformer2DModel, UNet2DConditionModel

from models.transformer_encoder import Qwen2Encoder
from models.compile_utils import compile_with_fallback


# Ops whose outputs selective checkpointing keeps instead of recomputing: the linear
# layers' GEMMs and attention, which dominate the cost of the recomputation, while the
# cheap elementwise and normalization ops are still recomputed. Convolution outputs
# (Sana's Mix-FFN expands to 4x width) are recomputed too, to bound the extra memory.
_CHECKPOINT_SAVED_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention.default,
}
if hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention"):
    _CHECKPOINT_SAVED_OPS.add(torch.ops.aten._scaled_dot_product_cudnn_attention.default)


def _save_matmuls_policy(ctx, op, *args, **kwargs):
    if op in _CHECKPOINT_SAVED_OPS:
        return torch.utils.checkpoint.CheckpointPolicy.MUST_SAVE
    return torch.utils.checkpoint.CheckpointPolicy.PREFER_RECOMPUTE


def _is_compiling():
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return is_compiling is not None and is_compiling()


def _checkpoint(function, *args, **kwargs):
    # Selective checkpointing only inside the compiled graph, where the saved ops are
    # fixed when tracing. Run eagerly (compilation unavailable), the recomputation
    # happens in the backward pass, outside the caller's SDPA backend selection, and
    # could pick another attention op than the one saved; the eager fallback keeps
    # plain checkpointing.
    if _is_compiling() and hasattr(
        torch.utils.checkpoint, "create_selective_checkpoint_contexts"
    ):
        kwargs["context_fn"] = functools.partial(
            torch.utils.checkpoint.create_selective_checkpoint_contexts,
            _save_matmuls_policy,
        )
    return torch.utils.checkpoint.checkpoint(
        function, *args, use_reentrant=False, **kwargs
    )


_compiled_checkpoint = compile_with_fallback(_checkpoint)


def _sdpa_backends():
    # Prefer cuDNN's fused attention: on recent GPUs it is several times faster than
    # the memory-efficient kernel that masked SDPA otherwise falls back to (Sana's
    # cross-attention, the MLLM). PyTorch skips it by itself where it does not apply,
    # including under `torch.use_deterministic_algorithms`, and then takes the next
    # backend in this order.
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(
            [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ],
            set_priority=True,
        )
    except (ImportError, AttributeError, TypeError):
        return contextlib.nullcontext()


def compiled_checkpoint(function, *args, **kwargs):
    """Non-reentrant activation checkpointing of `function`, compiled together with
    the checkpoint so that the recomputation in the backward pass also runs the fused
    kernels (a compiled layer inside an eager checkpoint is recomputed eagerly).
    """
    # transformers passes `layer.__call__`, a new bound method on every call; pass the
    # layer itself so that all layers of a model share one compiled graph.
    module = getattr(function, "__self__", None)
    if isinstance(module, nn.Module) and function == module.__call__:
        function = module
    return _compiled_checkpoint(function, *args, **kwargs)


def compiled_checkpoint_causal_lm(function, hidden_states, attention_mask, *args):
    """`compiled_checkpoint` for transformers decoder layers called without a mask.

    The layer would decide `is_causal` from the query length itself; with a sequence
    length that changes between batches, torch.compile traces that length symbolically
    and cannot pass the resulting symbolic bool to SDPA, so the whole layer would fall
    back to eager. Without a mask a decoder layer over a prompt is causal; say so.
    """
    kwargs = {}
    if attention_mask is None and hidden_states.shape[1] > 1:
        kwargs["is_causal"] = True
    return compiled_checkpoint(function, hidden_states, attention_mask, *args, **kwargs)


def compiled_checkpoint_cudnn_attention(function, *args, **kwargs):
    """`compiled_checkpoint` preferring cuDNN attention. Only for layers that always see
    the same shapes: cuDNN builds an execution plan per shape, which costs more than it
    saves when the sequence length changes every batch (the MLLM's prompts).
    """
    if not _compiled_checkpoint.uses_compiled():
        return compiled_checkpoint(function, *args, **kwargs)
    with _sdpa_backends():
        return compiled_checkpoint(function, *args, **kwargs)


def _move_padding_right(input_ids, attention_mask):
    """Rotate each row so that the padding of left-padded rows comes last.

    Returns the rotated `input_ids` and `attention_mask` and the position ids of the
    rotated tokens in the original (left-padded) rows, which are what the model would
    have used: positions count from the start of the padded row. Right-padded rows
    are left as they are.
    """
    seq_len = input_ids.shape[1]
    first_token = attention_mask.int().argmax(dim=1, keepdim=True)
    positions = torch.arange(seq_len, device=input_ids.device)[None]
    index = (positions + first_token) % seq_len
    return input_ids.gather(1, index), attention_mask.gather(1, index), index


class MLLMInContextConfig(PretrainedConfig):
    model_type = "mllm-in-context"

    def __init__(
        self,
        mllm_id: str = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        diffusion_model_id: str = "Efficient-Large-Model/Sana_1600M_512px_diffusers",
        in_channels: int = 32,
        input_size: int = 32,
        num_metaqueries: int = 64,
        _gradient_checkpointing: bool = True,
        max_input_text_tokens: int = 256,
        connector_num_hidden_layers: int = 24,
        system_prompt: str = "You will be given an image or its caption. Please describe the content of the image in detail in your own words.",
        compile_blocks: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.mllm_id = mllm_id
        self.diffusion_model_id = diffusion_model_id
        self.in_channels = in_channels
        self.input_size = input_size
        self.num_metaqueries = num_metaqueries
        self._gradient_checkpointing = _gradient_checkpointing
        self.max_input_text_tokens = max_input_text_tokens
        self.connector_num_hidden_layers = connector_num_hidden_layers
        self.system_prompt = system_prompt
        self.compile_blocks = compile_blocks


class MLLMInContext(PreTrainedModel):
    config_class = MLLMInContextConfig

    def __init__(
        self,
        config: MLLMInContextConfig,
    ) -> None:
        super().__init__(config)
        self._gradient_checkpointing = config._gradient_checkpointing
        self.config = config
        if "Qwen2.5-VL" in config.mllm_id:
            self.mllm_type = "qwenvl"
        elif "Qwen" in config.mllm_id:
            self.mllm_type = "qwenlm"
        elif "Llama" in config.mllm_id:
            self.mllm_type = "llamaml"
        else:
            self.mllm_type = "llavaov"

        if self.mllm_type == "llavaov":
            self.mllm_backbone = LlavaOnevisionForConditionalGeneration.from_pretrained(
                config.mllm_id, attn_implementation="sdpa"
            )
            self.mllm_backbone.language_model.config.use_sliding_window = False
            self.mllm_backbone.language_model.config.sliding_window = None
            num_embeddings = self.mllm_backbone.get_input_embeddings().num_embeddings
            self.num_embeddings = num_embeddings
            if config.num_metaqueries > 0:
                try:
                    self.mllm_backbone.resize_token_embeddings(
                        num_embeddings + config.num_metaqueries + 2
                    )
                except:
                    self.mllm_backbone.resize_token_embeddings(
                        num_embeddings + config.num_metaqueries + 2, mean_resizing=False
                    )

            def freeze_hook(grad):
                grad[: self.num_embeddings].zero_()
                return grad

            self.mllm_backbone.language_model.model.embed_tokens.weight.register_hook(
                freeze_hook
            )
            self.mllm_hidden_size = self.mllm_backbone.config.text_config.hidden_size
            self.mllm_backbone.language_model.lm_head = nn.Identity()

            self.tokenizer = AutoProcessor.from_pretrained(config.mllm_id)
            self.tokenizer.tokenizer.padding_side = "left"
            self.tokenizer.resize_fn = v2.Compose([v2.Resize(384), v2.CenterCrop(384)])
            # 0.5B 896

        elif self.mllm_type == "qwenvl":
            self.mllm_backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.mllm_id, attn_implementation="sdpa"
            )
            self.mllm_backbone.model.config.use_sliding_window = False
            self.mllm_backbone.model.config.sliding_window = None
            num_embeddings = self.mllm_backbone.get_input_embeddings().num_embeddings
            self.num_embeddings = num_embeddings
            if config.num_metaqueries > 0:
                try:
                    self.mllm_backbone.resize_token_embeddings(
                        num_embeddings + config.num_metaqueries + 2
                    )
                except:
                    self.mllm_backbone.resize_token_embeddings(
                        num_embeddings + config.num_metaqueries + 2, mean_resizing=False
                    )

            def freeze_hook(grad):
                grad[: self.num_embeddings].zero_()
                return grad

            self.mllm_backbone.model.embed_tokens.weight.register_hook(freeze_hook)
            self.mllm_hidden_size = self.mllm_backbone.config.hidden_size
            self.mllm_backbone.lm_head = nn.Identity()

            min_pixels = 256 * 28 * 28
            max_pixels = 1280 * 28 * 28
            self.tokenizer = AutoProcessor.from_pretrained(
                config.mllm_id, min_pixels=min_pixels, max_pixels=max_pixels
            )
            self.tokenizer.tokenizer.padding_side = "left"
            self.tokenizer.resize_fn = None
            # 3B 2048
            # 7B 3584

        else:
            raise ValueError(f"Unsupported model: {config.mllm_id}")

        self.tokenizer.mllm_type = self.mllm_type
        self.tokenizer.max_input_text_tokens = config.max_input_text_tokens
        self.tokenizer.num_metaqueries = config.num_metaqueries
        self.tokenizer.system_prompt = config.system_prompt
        self.pad_token_id = getattr(
            self.tokenizer, "tokenizer", self.tokenizer
        ).pad_token_id
        if config.num_metaqueries > 0:
            tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
            tokenizer.add_special_tokens(
                {
                    "additional_special_tokens": [
                        f"<pad_token_{i}>"
                        for i in range(num_embeddings - len(tokenizer))
                    ]
                }
            )
            tokenizer.add_special_tokens(
                {
                    "additional_special_tokens": ["<begin_of_img>", "<end_of_img>"]
                    + [f"<img{i}>" for i in range(self.tokenizer.num_metaqueries)]
                }
            )
            self.boi_token_id = tokenizer.convert_tokens_to_ids("<begin_of_img>")
            self.eoi_token_id = tokenizer.convert_tokens_to_ids("<end_of_img>")

        if "Sana" in config.diffusion_model_id:
            self.transformer = SanaTransformer2DModel.from_pretrained(
                config.diffusion_model_id,
                subfolder="transformer",
                torch_dtype=torch.bfloat16,
            )
            # self.transformer.caption_projection = nn.Identity()
            input_scale = math.sqrt(5.5)
            # 2304 --> 2240

        elif "stable-diffusion-v1-5" in config.diffusion_model_id:
            self.transformer = UNet2DConditionModel.from_pretrained(
                config.diffusion_model_id, subfolder="unet"
            )
            input_scale = 1
            # 768

        else:
            raise ValueError(f"Unsupported model: {config.diffusion_model_id}")

        self.connector_in_dim = self.mllm_hidden_size
        self.connector_out_dim = (
            getattr(self.transformer.config, "caption_channels", None)
            or getattr(self.transformer.config, "encoder_hid_dim", None)
            or getattr(self.transformer.config, "cross_attention_dim", None)
        )

        norm = RMSNorm(self.connector_out_dim, eps=1e-5, elementwise_affine=True)
        with torch.no_grad():
            norm.weight.fill_(input_scale)

        encoder = Qwen2Encoder(
            Qwen2Config(
                hidden_size=self.connector_in_dim,
                intermediate_size=self.connector_in_dim * 4,
                num_hidden_layers=config.connector_num_hidden_layers,
                num_attention_heads=self.connector_in_dim // 64,
                num_key_value_heads=self.connector_in_dim // 64,
                initializer_range=0.014,
                use_cache=False,
                rope=True,
                qk_norm=True,
            ),
        )
        self.connector = nn.Sequential(
            encoder,
            nn.Linear(self.connector_in_dim, self.connector_out_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.connector_out_dim, self.connector_out_dim),
            norm,
        )

        if config._gradient_checkpointing:
            try:
                self.mllm_backbone.gradient_checkpointing_enable(
                    {"use_reentrant": False}
                )
                if config.compile_blocks:
                    for module in self.mllm_backbone.modules():
                        if getattr(module, "gradient_checkpointing", False):
                            module._gradient_checkpointing_func = (
                                compiled_checkpoint_causal_lm
                            )
            except:
                pass
            if not isinstance(self.connector, nn.Identity):
                for module in self.connector:
                    if isinstance(module, Qwen2Encoder):
                        module.gradient_checkpointing_enable({"use_reentrant": False})
                        if config.compile_blocks:
                            module._gradient_checkpointing_func = (
                                compiled_checkpoint_cudnn_attention
                            )
            if config.compile_blocks and isinstance(
                self.transformer, SanaTransformer2DModel
            ):
                self.transformer.enable_gradient_checkpointing(
                    compiled_checkpoint_cudnn_attention
                )
            else:
                self.transformer.enable_gradient_checkpointing()

    def get_tokenizer(self):
        return self.tokenizer

    def get_tokenize_fn(self):
        return self.tokenize

    def get_resize_fn(self):
        return self.resize_fn

    @staticmethod
    @torch.no_grad()
    def tokenize(
        tokenizer, caption, image=None, text_response=None, add_generation_prompt=True
    ):
        if not isinstance(caption, List):
            caption = [caption]

        prefix = (
            [
                {
                    "role": "system",
                    "content": (
                        tokenizer.system_prompt
                        if tokenizer.mllm_type == "qwenlm"
                        else [{"type": "text", "text": tokenizer.system_prompt}]
                    ),
                },
            ]
            if tokenizer.system_prompt is not None
            else []
        )

        if not add_generation_prompt or tokenizer.num_metaqueries <= 0:
            suffix = ""
        else:
            suffix = (
                "\n<begin_of_img>"
                + "".join([f"<img{i}>" for i in range(tokenizer.num_metaqueries)])
                + "<end_of_img><|im_end|>"
            )

        caption = [
            tokenizer.decode(
                tokenizer(text=cap, return_tensors="pt", padding=False).input_ids[
                    0, : tokenizer.max_input_text_tokens
                ]
            )
            for cap in caption
        ]
        if image is not None:
            # If image is not a list, wrap it in a list
            if not isinstance(image, list):
                image = [image]
            # If each batch item is not a list, wrap it in a single-element list (or empty list if None)
            for i, img in enumerate(image):
                if img and not isinstance(img, list):
                    image[i] = [img]

            # Resize each image in each batch if resize_fn is not None
            if tokenizer.resize_fn is not None:
                image = [
                    [tokenizer.resize_fn(sub_img) for sub_img in imgs] if imgs else None
                    for imgs in image
                ]

            conversations = [
                prefix
                + [
                    {
                        "role": "user",
                        "content": (
                            [{"type": "image"} for _ in imgs]
                            + [{"type": "text", "text": cap}]
                            if imgs
                            else [{"type": "text", "text": cap}]
                        ),
                    },
                ]
                for cap, imgs in zip(caption, image)
            ]
            kwargs = {"images": [imgs for imgs in image if imgs]}

        elif tokenizer.mllm_type in ["qwenlm", "llamaml"]:
            conversations = [
                prefix
                + [
                    {
                        "role": "user",
                        "content": cap,
                    },
                ]
                for cap in caption
            ]
            kwargs = dict()

        else:
            conversations = [
                prefix
                + [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": cap}],
                    },
                ]
                for cap in caption
            ]
            kwargs = dict()

        prompts = [
            tokenizer.apply_chat_template(conv, add_generation_prompt=True)
            for conv in conversations
        ]
        if text_response is not None:
            prompts = [p + t.strip() for p, t in zip(prompts, text_response)]
        if tokenizer.num_metaqueries > 0:
            prompts = [p + suffix for p in prompts]
        text_inputs = tokenizer(
            text=prompts,
            return_tensors="pt",
            padding=True,
            **kwargs,
        )

        if tokenizer.mllm_type == "qwenvl" and "pixel_values" in text_inputs:
            text_inputs["pixel_values"] = text_inputs["pixel_values"].unsqueeze(0)
        return text_inputs.values()

    def encode_condition(
        self, input_ids, attention_mask, pixel_values, image_sizes, **kwargs
    ):
        if (
            self.mllm_type == "llavaov"
            and pixel_values is None
            and attention_mask is not None
        ):
            # Text-only prompts are left-padded. Rotate each row so that its padding comes
            # last and keep every token's original position: each prompt token then
            # attends to exactly the tokens it attended to under the padding mask, with
            # plain causal attention. Without a mask, SDPA runs its causal flash kernel
            # instead of the much slower masked memory-efficient one. Padding outputs are
            # never used (only the MetaQuery tokens are read below).
            input_ids, attention_mask, position_ids = _move_padding_right(
                input_ids, attention_mask
            )
            prompt_embeds = self.mllm_backbone(
                input_ids=input_ids,
                position_ids=position_ids,
            ).logits
        elif self.mllm_type == "llavaov":
            prompt_embeds = self.mllm_backbone(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                attention_mask=attention_mask,
            ).logits
        elif self.mllm_type == "qwenvl":
            prompt_embeds = self.mllm_backbone(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_sizes,
                attention_mask=attention_mask,
            ).logits
        elif self.mllm_type in ["qwenlm", "llamaml"]:
            prompt_embeds = self.mllm_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits
        else:
            raise ValueError(f"Unsupported model: {self.mllm_type}")

        if self.tokenizer.num_metaqueries > 0:
            # The tokenizer puts exactly `num_metaqueries` tokens between <begin_of_img>
            # and <end_of_img> in every prompt. Gather them from each row's
            # <begin_of_img> position, found on the device: selecting them with
            # `torch.where` and a boolean mask synchronizes with the host several
            # times per batch.
            boi_pos = (input_ids == self.boi_token_id).int().argmax(dim=1)
            offsets = torch.arange(
                1, self.tokenizer.num_metaqueries + 1, device=input_ids.device
            )
            index = boi_pos[:, None] + offsets[None, :]
            prompt_embeds = prompt_embeds.gather(
                1, index[..., None].expand(-1, -1, prompt_embeds.size(-1))
            )
            attention_mask = attention_mask.gather(1, index)
        return self.connector(prompt_embeds), attention_mask

    def forward(self, x, timestep, prompt_embeds=None, attention_mask=None):
        if isinstance(self.transformer, SanaTransformer2DModel):
            model_pred = self.transformer(
                hidden_states=x,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=attention_mask,
            ).sample
            return model_pred
        elif isinstance(self.transformer, UNet2DConditionModel):
            model_pred = self.transformer(
                sample=x,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
            ).sample
            return model_pred
        else:
            raise ValueError(
                f"Unsupported model: {self.transformer.__class__.__name__}"
            )
