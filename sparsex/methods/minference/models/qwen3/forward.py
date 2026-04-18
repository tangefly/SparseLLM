from typing import Optional

import torch
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from extras import is_pkg_version_ge

def qwen3_attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_value: Optional[Cache] = None,
    past_key_values: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    # additional parameters
    prefill_forward=None,
    attn_forward_config=None,
    **kwargs,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    kvcache = past_key_values if past_key_values is not None else past_key_value
    if kvcache is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = kvcache.update(key_states, value_states, self.layer_idx, cache_kwargs)

    # Use of GQA requires aligning the dimensions of Q, K, and V during computation.
    if query_states.size(1) != key_states.size(1):
        key_states = repeat_kv(key_states, query_states.size(1) // key_states.size(1))
        value_states = repeat_kv(value_states, query_states.size(1) // value_states.size(1))

    batch_size, q_len, _ = hidden_states.size()

    dropout_rate = self.attention_dropout if self.training else 0.0

    flash_attention_kwargs = {}
    if is_pkg_version_ge("transformers", "5.0.0"):
        flash_attention_kwargs["attn_implementation"] = "flash_attention_2"

    if kvcache is None or q_len > 1:
    # if not use_cache or q_len == past_key_value.get_seq_length(self.layer_idx):  
        # use no cache or prefilling
        if prefill_forward is not None:
            prefill_kwargs = {
                "attention_mask": attention_mask,
                "layer_idx": self.layer_idx,
                "num_hidden_layers": self.config.num_hidden_layers,
                "attn_forward_config": attn_forward_config,
            }
            # [batch_size, num_heads, q_len, head_dim]
            attn_output = prefill_forward(
                query_states,
                key_states,
                value_states,
                prefill_kwargs,
            )
            # [batch_size, q_len, num_heads, head_dim]
            attn_output = attn_output.transpose(1, 2).contiguous()

        else:  # if not specified, use flash attention
            # [batch_size, q_len, num_heads, head_dim]
            use_varlen = (q_len > 1)
            attn_output = _flash_attention_forward(
                query_states.transpose(1, 2),
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                attention_mask,
                q_len,
                position_ids=position_ids if use_varlen else None,
                dropout=dropout_rate,
                sliding_window=getattr(self, "sliding_window", None),
                is_causal=self.is_causal,
                **flash_attention_kwargs
            )
    else:  # decoding
        use_varlen = (q_len > 1)
        attn_output = _flash_attention_forward(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            attention_mask,
            q_len,
            position_ids=position_ids if use_varlen else None,
            dropout=dropout_rate,
            sliding_window=getattr(self, "sliding_window", None),
            is_causal=self.is_causal,
            **flash_attention_kwargs
        )

    assert attn_output.size(1) == q_len

    if not output_attentions:
        attn_weights = None

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)

    return attn_output, attn_weights