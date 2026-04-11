# Copyright (c) 2024-2025 Microsoft
# Licensed under The MIT License [see LICENSE for details]

from functools import partial
from typing import Optional, Tuple

import torch
from transformers.cache_utils import Cache

from .modules.forward import attn_forward, decoding_forwards, prefill_forwards

from .modules.minference_forward import (
    minference_forward
)

from .utils import glm_forward

@torch.jit.script
def apply_rotary_pos_emb_glm4(
    x: torch.Tensor, rope_cache: torch.Tensor
) -> torch.Tensor:
    # x: [b, np, sq, hn]
    b, np, sq, hn = x.size(0), x.size(1), x.size(2), x.size(3)
    rot_dim = rope_cache.shape[-2] * 2
    x, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    # truncate to support variable sizes
    rope_cache = rope_cache[:sq]
    xshaped = x.reshape(b, np, sq, rot_dim // 2, 2)
    rope_cache = rope_cache.view(-1, 1, sq, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * rope_cache[..., 0] - xshaped[..., 1] * rope_cache[..., 1],
            xshaped[..., 1] * rope_cache[..., 0] + xshaped[..., 0] * rope_cache[..., 1],
        ],
        -1,
    )
    x_out2 = x_out2.flatten(3)
    return torch.cat((x_out2, x_pass), dim=-1)

ATTN_FORWRAD = {
    "minference": minference_forward,
}

def forward_llama_decoder_layer(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[
        Tuple[torch.Tensor, torch.Tensor]
    ] = None,  # necessary, but kept here for BC
    chunk_size: int = 96_000,
    **kwargs,
) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
    residual = hidden_states.clone()
    batch, seq_len, embed_dim = hidden_states.shape
    if chunk_size == -1:
        chunk_size = seq_len

    for start_idx in range(0, seq_len, chunk_size):
        end_idx = min(seq_len, start_idx + chunk_size)
        hidden_states[:, start_idx:end_idx, :] = self.input_layernorm(
            hidden_states[:, start_idx:end_idx, :]
        )

    # Self Attention
    attention_outputs = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states, self_attn_weights = attention_outputs[:2]
    if residual.device != hidden_states.device:
        residual = residual.to(hidden_states.device)
    hidden_states = residual + hidden_states

    # Fully Connected
    for start_idx in range(0, seq_len, chunk_size):
        end_idx = min(seq_len, start_idx + chunk_size)
        part_hidden_states = hidden_states[:, start_idx:end_idx, :].clone()
        part_hidden_states = self.post_attention_layernorm(part_hidden_states)
        part_hidden_states = self.mlp(part_hidden_states)
        hidden_states[:, start_idx:end_idx, :] += part_hidden_states

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)

    if use_cache and len(attention_outputs) == 3:
        outputs += (attention_outputs[-1],)

    return outputs

def patch_glm_4_1m(model, config):
    Attention = model.transformer.encoder.layers[0].self_attention.__class__
    Transformer = model.transformer.encoder.__class__

    prefill_forward = prefill_forwards[config.attn_type]
    decoding_forward = decoding_forwards[config.kv_type]

    attn_forward = glm_forward(
        prefill_forward=prefill_forward,
        decoding_forward=decoding_forward,
        attn_forward_config=config.attn_kwargs,
        class_name="attn_forward",
    )
    transformer_forward = glm_forward(
        prefill_forward=None,
        decoding_forward=None,
        attn_forward_config=None,
        class_name="transformer_forward",
    )

    def update_module(m):
        if isinstance(m, Attention):
            m.forward = (
                lambda self, *args, **kwargs: attn_forward(self, *args, **kwargs)
            ).__get__(m, Attention)
        if isinstance(m, Transformer):
            m.forward = (
                lambda self, *args, **kwargs: transformer_forward(self, *args, **kwargs)
            ).__get__(m, Transformer)

    model.apply(update_module)
    print(f"Patched model for {config.attn_type} ..")
    return model


def attention_patch(model, config):
    if model.__class__.__name__ == "ChatGLMForConditionalGeneration":
        model = patch_glm_4_1m(model, config)
        return model

    Attention = model.model.layers[0].self_attn.__class__
    Model = model.model.__class__
    DecoderLayer = model.model.layers[0].__class__

    prefill_forward = prefill_forwards[config.attn_type]
    decoding_forward = decoding_forwards[config.kv_type]

    custom_rope_func = None  # apply custom rope func if needed
    forward = partial(
        attn_forward,
        prefill_forward=prefill_forward,
        decoding_forward=decoding_forward,
        attn_forward_config=config.attn_kwargs,
        customized_rope_func=custom_rope_func,
    )

    def update_module(m):
        if isinstance(m, Attention):
            m.forward = (
                lambda self, *args, **kwargs: forward(self, *args, **kwargs)
            ).__get__(m, Attention)
        if isinstance(m, DecoderLayer):
            m.forward = forward_llama_decoder_layer.__get__(m, DecoderLayer)

    model.apply(update_module)
    return model