# Copyright (c) 2024-2025 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import inspect
import json
import os
from importlib import import_module
import torch
import math
from torch import nn

from transformers.utils import is_flash_attn_2_available
from transformers.models.llama.modeling_llama import repeat_kv

from ..ops.block_sparse_flash_attention import block_sparse_attention
from ..ops.pit_sparse_flash_attention import vertical_slash_sparse_attention
from ..ops.streaming_kernel import streaming_forward

try:
    from flash_attn import flash_attn_func
except ImportError:
    from ..ops.flash_attn_triton import _flash_attn_triton_decoding as flash_attn_func

last_q = 64
arange = torch.arange(last_q, device="cuda")
LAST_Q_MASK = arange[None, None, :, None] >= arange[None, None, None, :]
ROPE_TYPE = None
SEARCH_MASK = None

def set_rope_type(self):
    global ROPE_TYPE
    if ROPE_TYPE is not None:
        return
    if "seq_len" in inspect.signature(self.rotary_emb.forward).parameters:
        if "position_ids" in inspect.signature(self.rotary_emb.forward).parameters:
            ROPE_TYPE = "seq_len,position_ids"
        else:
            ROPE_TYPE = "seq_len"
    elif "max_seq_len" in inspect.signature(self.rotary_emb.forward).parameters:
        ROPE_TYPE = "max_seq_len"
    else:
        ROPE_TYPE = "position_ids"

def get_cos_sin(self, value_states, kv_seq_len, position_ids):
    if "inv_freq" in self.rotary_emb.__dict__ is not None and value_states.device != self.rotary_emb.inv_freq.device:
        value_states = value_states.to(self.rotary_emb.inv_freq.device)
        position_ids = position_ids.to(self.rotary_emb.inv_freq.device)
    if value_states.device != position_ids.device:
        position_ids = position_ids.to(value_states.device)
    if ROPE_TYPE == "seq_len":
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    elif ROPE_TYPE == "seq_len,position_ids":
        cos, sin = self.rotary_emb(value_states, position_ids=position_ids, seq_len=kv_seq_len)
    elif ROPE_TYPE == "max_seq_len":
        if position_ids is not None and position_ids[0][0] < 0:
            kv_seq_len -= position_ids[0][0].item()
            position_ids = position_ids - position_ids[0][0]
        cos = self.rotary_emb(kv_seq_len)
        if position_ids is not None:
            cos = cos[position_ids.to(cos.device)]
        else:
            cos = cos[None, :kv_seq_len]
        sin = None
    else:
        cos, sin = self.rotary_emb(value_states, position_ids)
    return cos, sin


def init_minference_parameters(self):
    config = self.config.to_dict()
    self.starting_layer = config.get("starting_layer", 0)
    self.is_search = config.get("is_search", False)

    self.ne_inf = None
    self.config_path = config.get("config_path", "")
    if (
        self.config_path is not None and
        os.path.exists(self.config_path) and
        self.layer_idx < len(json.load(open(self.config_path)))
    ):
        self.best_pattern = {int(ii): jj for ii, jj in json.load(open(self.config_path))[self.layer_idx].items()}
    else:
        self.best_pattern = {}
    self.vertical, self.slash = None, None

    # import apply_rotary_pos_emb
    if "apply_rotary_pos_emb" not in self.__dict__:
        global apply_rotary_pos_emb
        model_path = self.rotary_emb.__class__.__module__
        apply_rotary_pos_emb = getattr(import_module(model_path), "apply_rotary_pos_emb")
        self.apply_rotary_pos_emb = True

def sum_all_diagonal_matrix(mat: torch.tensor):
    b, h, n, m = mat.shape
    zero_mat = torch.zeros((b, h, n, n)).to(mat.device) # Zero matrix used for padding
    mat_padded =  torch.cat((zero_mat, mat, zero_mat), -1) # pads the matrix on left and right
    mat_strided = mat_padded.as_strided((1, 1, n, n + m), (1, n * (2 * n + m), 2 * n + m + 1, 1)) # Change the strides
    sum_diags = torch.sum(mat_strided, 2) # Sums the resulting matrix's columns
    return sum_diags[:,:,1:]

def gather(t, dim, i):
    """A broadcasting version of torch.gather."""
    dim += (dim < 0) * t.ndim
    return t.gather(dim, i.expand(*t.shape[:dim], i.shape[dim], *t.shape[dim + 1 :]))

def gather_qkv(q, k, v, attention_mask):
    attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.size(-1)) + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_output = torch.matmul(attn_weights, v)
    return attn_output

def search_pattern(q, k, head):
    q_len = q.shape[2]
    head_dim = q.shape[-1]

    def vertical_and_slash(vertical_size, slash_size):
        last_q = 64
        q_len = q.shape[2]
        device = q.device

        # === qk ===
        qk_idxs = torch.arange(q_len - last_q, q_len, device=device)
        qk = torch.matmul(q[:, :, qk_idxs, :], k.transpose(2, 3)) / math.sqrt(head_dim)
        qk = qk + attention_mask[:, :, qk_idxs]
        qk = torch.nn.functional.softmax(qk, dim=-1, dtype=torch.float32)

        # === vertical ===
        vertical = qk.sum(-2, keepdim=True)
        vertical[..., :30] = torch.inf
        vertical_topk = torch.topk(-vertical, q_len - vertical_size, dim=-1).indices

        # === slash ===
        slash = sum_all_diagonal_matrix(qk)[..., :-last_q + 1]
        slash[..., -30:] = torch.inf
        slash_indices = torch.topk(slash, slash_size, dim=-1).indices - (q_len - 1)

        # ======= 核心优化：无 broadcast、无 diag =======
        slash_mask = torch.zeros((q_len, q_len), device=device, dtype=torch.bool)

        offsets = slash_indices.reshape(-1)
        offsets = offsets[(offsets > -q_len) & (offsets < q_len)]

        for d in offsets:  # ⚠️ 这里仍然是 loop，但已经是最优折中
            if d >= 0:
                i = torch.arange(0, q_len - d, device=device)
                j = i + d
            else:
                j = torch.arange(0, q_len + d, device=device)
                i = j - d

            slash_mask[i, j] = True

        slash_mask = slash_mask.unsqueeze(0).unsqueeze(0).to(q.dtype)

        # === est_attn ===
        est_attn = torch.ones_like(attn_weights)

        est_attn.scatter_(
            3,
            vertical_topk.expand_as(est_attn[:, :, :, :vertical_topk.shape[-1]]),
            0,
        )

        est_attn = est_attn + slash_mask
        est_attn = (est_attn > 0).to(q.dtype)

        est_attn = torch.tril(est_attn)

        # === 最终 ===
        attn_weights_x = attn_weights * est_attn

        pattern_score = (
            attn_weights_x[:, :, 2500:]
            .sum(-1)
            .mean(-1)
            .squeeze()
            .float()
            .detach()
            .cpu()
            .numpy()
        )

        return pattern_score

    def vertical_and_slash_old(vertical_size, slash_size):
        last_q = 64
        q_len = q.shape[2]

        # === qk 计算 ===
        qk_idxs = torch.arange(q_len - last_q, q_len, device=q.device)
        qk = torch.matmul(q[:, :, qk_idxs, :], k.transpose(2, 3)) / math.sqrt(head_dim)
        qk = qk + attention_mask[:, :, qk_idxs]
        qk = torch.nn.functional.softmax(qk, dim=-1, dtype=torch.float32)

        # === vertical ===
        vertical = qk.sum(-2, keepdim=True)
        vertical[..., :30] = torch.inf
        vertical_topk = torch.topk(-vertical, q_len - vertical_size, dim=-1).indices

        # === slash ===
        slash = sum_all_diagonal_matrix(qk)[..., :-last_q + 1]
        slash[..., -30:] = torch.inf
        slash_indices = torch.topk(slash, slash_size, dim=-1).indices - (q_len - 1)

        # 构造对角 mask（避免 CPU sparse）
        slash_mask = torch.zeros((q_len, q_len), device=q.device)

        offsets = slash_indices.reshape(-1)

        valid = (offsets > -q_len) & (offsets < q_len)
        offsets = offsets[valid]

        for d in offsets.tolist():  # 这里用tolist避免.item()问题
            length = q_len - abs(d)
            slash_mask += torch.diag(torch.ones(length, device=q.device), diagonal=d)

        slash_mask = slash_mask.unsqueeze(0).unsqueeze(0)

        # === est_attn ===
        est_attn = torch.ones_like(attn_weights)

        est_attn.scatter_(3, vertical_topk.expand_as(est_attn[:, :, :, :vertical_topk.shape[-1]]), 0)

        est_attn = est_attn + slash_mask
        est_attn = (est_attn > 0).float()
        est_attn = torch.tril(est_attn)

        # === 最终结果 ===
        attn_weights_x = attn_weights * est_attn
        pattern_score = (
            attn_weights_x[:, :, 2500:]
            .sum(-1)
            .mean(-1)
            .squeeze()
            .float()
            .detach()
            .cpu()
            .numpy()
        )

        return pattern_score

    def stream_llm(vertical_size, slash_size):
        q_len = q.shape[2]
        device = q.device

        i = torch.arange(q_len, device=device)

        # 构造 band mask（替代 tril+triu）
        diff = i.unsqueeze(1) - i.unsqueeze(0)
        mask = (diff <= 0) & (diff >= -slash_size)

        # vertical 全连接列
        mask[:, :vertical_size] = True

        mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,N,N]

        # 应用 mask
        attn_weights_x = attn_weights.masked_fill(~mask, 0)

        pattern_score = (
            attn_weights_x[:, :, 2500:]
            .sum(-1)
            .mean(-1)
            .squeeze()
            .float()
            .detach()
            .cpu()
            .numpy()
        )

        return pattern_score

    def block_sparse(topk_ratio, slash_size=None):
        device = q.device
        q_len = q.shape[2]

        block_size = 32
        block_num = (q_len + block_size - 1) // block_size
        pad_len = block_num * block_size

        # 1. padding（避免 zeros + copy）
        if pad_len > q_len:
            pad_q = torch.nn.functional.pad(q, (0, 0, 0, pad_len - q_len))
            pad_k = torch.nn.functional.pad(k, (0, 0, 0, pad_len - q_len))
        else:
            pad_q = q
            pad_k = k

        # 2. block mean ----
        block_q = pad_q.view(1, 1, block_num, block_size, head_dim).mean(-2)
        block_k = pad_k.view(1, 1, block_num, block_size, head_dim).mean(-2)

        # 3. block attention
        qk = torch.matmul(block_q, block_k.transpose(2, 3))
        qk = qk + attention_mask[:, :, :block_num, :block_num]

        # 4. topk
        est_attn = torch.ones_like(qk)

        block_topk = torch.topk(
            -qk, block_num - block_num // topk_ratio, dim=-1
        ).indices

        est_attn.scatter_(3, block_topk, 0)

        # 5. block -> token mask（避免 repeat）
        # 用 expand 替代 repeat（不实际复制内存）
        est_attn = est_attn.unsqueeze(3).unsqueeze(-1)  # [1,1,B,1,B,1]
        est_attn = est_attn.expand(-1, -1, -1, block_size, -1, block_size)
        est_attn = est_attn.reshape(1, 1, pad_len, pad_len)[..., :q_len, :q_len]

        # 6. causal
        est_attn = torch.tril(est_attn)

        # 7. 应用
        attn_weights_x = attn_weights * est_attn

        pattern_score = (
            attn_weights_x[:, :, 2500:]
            .sum(-1)
            .mean(-1)
            .squeeze()
            .float()
            .detach()
            .cpu()
            .numpy()
        )

        return pattern_score

    global SEARCH_MASK
    if SEARCH_MASK is None:
        attention_mask = torch.full((q_len, q_len), torch.finfo(q.dtype).min, device="cuda")
        mask_cond = torch.arange(attention_mask.size(-1), device="cuda")
        attention_mask.masked_fill_(mask_cond < (mask_cond + 1).view(attention_mask.size(-1), 1), 0)
        attention_mask = attention_mask[None, None, :].to(q.device)
        SEARCH_MASK = attention_mask
    else:
        attention_mask = SEARCH_MASK.to(q.device)
    attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(head_dim) + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    best_s, best_v, best_score, best_ty = 0, 0, 0, ""
    all_info = []
    for ty, fc in [("stream_llm", stream_llm), ("vertical_and_slash", vertical_and_slash), ("block_sparse", block_sparse)]:
        if ty == "stream_llm":
            vs_list = [(100, 800)]
        elif ty == "vertical_and_slash":
            vs_list = [(30, 800), (100, 750), (500, 700), (3500, 100)]
        else:
            vs_list = [(8, 1)]
        for v_size, s_size in vs_list:
            score = fc(v_size, s_size)
            score = score.item()
            all_info.append([ty, v_size, s_size, score])
            if score > best_score:
                best_score = score
                best_s, best_v = s_size, v_size
                best_ty = ty
    if best_ty == "stream_llm":
        best_ty = "vertical_and_slash"
    if best_ty == "block_sparse":
        best_ty, best_v, best_s = "vertical_and_slash", 1000, 6096
    print(head, best_ty, best_v, best_s, best_score)
    return (best_ty, best_v, best_s, best_score)

def minference_forward():
    def forward(
        self,
        hidden_states,
        attention_mask,
        position_ids,
        past_key_value,
        output_attentions,
        use_cache,
        **kwargs,
    ):
        self.init_minference_parameters()
        self.ne_inf = torch.finfo(hidden_states.dtype).min

        bsz, q_len, _ = hidden_states.size()

        if "q_proj" in self.__dict__["_modules"]:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)
        else:
            qkv = self.qkv_proj(hidden_states)
            query_pos = self.num_heads * self.head_dim
            key_value_pos = query_pos // self.num_key_value_groups
            query_states, key_states, value_states = torch.split(qkv, [query_pos, key_value_pos, key_value_pos], -1)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        set_rope_type(self)
        cos, sin = get_cos_sin(self, value_states, kv_seq_len, position_ids)
        if ROPE_TYPE == "max_seq_len":
            if cos.device != query_states.device:
                cos = cos.to(query_states.device)
            query_states = apply_rotary_pos_emb(query_states, cos)
            key_states = apply_rotary_pos_emb(key_states, cos)
        else:
            if position_ids is not None and position_ids.device != cos.device:
                position_ids = position_ids.to(cos.device)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        if self.is_search:
            if os.path.exists(self.config_path):
                config_list = json.load(open(self.config_path))
                if self.config.num_hidden_layers == len(config_list):
                    assert False, f"Search completed. The config is located in {self.config_path}."
            else:
                config_list = []
            config = {}
            print("Layer", self.layer_idx)
        if q_len != 1:
            output = torch.empty_like(query_states)
            for head in range(query_states.size(1)):
                q = query_states[:, head, :, :].unsqueeze(1)
                k = key_states[:, head, :, :].unsqueeze(1)
                v = value_states[:, head, :, :].unsqueeze(1)
                if self.is_search and self.layer_idx >= len(config_list):
                    config[head] = search_pattern(q, k, head)
                if self.layer_idx >= self.starting_layer and not self.is_search:
                    attn_output = self.gather_last_q_vertical_slash_topk_v4(q, k, v, head)
                elif is_flash_attn_2_available():
                    attn_output = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1,2), 0.0, softmax_scale=None, causal=q_len != 1).view(bsz, 1, q_len, self.head_dim)
                else:
                    attn_output = gather_qkv(q, k, v, attention_mask)
                output[:, head:head + 1] = attn_output
            if self.is_search:
                if len(config):
                    config_list.append(config)
                with open(self.config_path, 'w') as json_file:
                    json.dump(config_list, json_file)
        else:
            output = flash_attn_func(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1,2), 0.0, softmax_scale=None, causal=q_len != 1).view(bsz, query_states.size(1), q_len, self.head_dim)
        attn_output = output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value

    return forward


def minference_prefill_kernel(
    q, k, v, head_id, layer_idx,
    config,
):
    head_dim = q.size(-1)
    def vertical_and_slash_kernel(q, k, v, vertical_size, slash_size):
        vertical_size, slash_size  = min(q_len, max(vertical_size, 30)), min(q_len, max(slash_size, 50))
        last_q = min(64, q_len)
        qk = torch.einsum(f'bhmk, bhnk -> bhmn', q[:,:,-last_q:,:], k) / math.sqrt(head_dim)
        qk[:, :, :, -last_q:] = torch.where(LAST_Q_MASK[...,-last_q:,-last_q:].to(q.device), qk[:, :, :, -last_q:], -torch.inf)
        qk = torch.nn.functional.softmax(qk, dim=-1, dtype=torch.float32)
        vertical = qk.sum(-2, keepdim=True)
        vertical[...,:30] = torch.inf
        vertical_topk = torch.topk(vertical, vertical_size, -1).indices

        slash = sum_all_diagonal_matrix(qk)[...,:-last_q + 1]
        slash[...,-100:] = torch.inf
        slash_topk = slash
        slash = (q_len - 1) - torch.topk(slash, slash_size, -1).indices

        return vertical_slash_sparse_attention(q, k, v, vertical_topk, slash)

    def block_sparse_kernel(q, k, v, vertical_size=None, slash_size=None):
        topk = 100
        return block_sparse_attention(q, k, v, topk)

    q_len = q.shape[2]
    ty, vertical_size, slash_size, _ = config["best_pattern"][layer_idx].get(str(head_id), ("vertical_and_slash", 1000, 6096, 1))

    if "minference_ratio" in config:
        vertical_size = int(vertical_size * config.get("minference_ratio", 1))
        slash_size = int(slash_size * config.get("minference_ratio", 1))
    fc = {
        "stream_llm": streaming_forward,
        "vertical_and_slash": vertical_and_slash_kernel,
        "block_sparse": block_sparse_kernel,
    }[ty]
    return fc(q, k, v, vertical_size, slash_size)

def minference_prefill_forward(
    query_states, key_states, value_states,
    prefill_kwargs,
):
    starting_layer = prefill_kwargs["attn_forward_config"].get("starting_layer", 0)
    is_search = prefill_kwargs["attn_forward_config"].get("is_search", False)
    config_path = prefill_kwargs["attn_forward_config"].get("config_path", None)
    layer_idx = prefill_kwargs["layer_idx"]
    num_hidden_layers = prefill_kwargs["num_hidden_layers"]

    # Load or initialize search configs
    config_list = []
    if is_search:
        if config_path and os.path.isfile(config_path):
            with open(config_path, "r") as f:
                config_list = json.load(f)
            if len(config_list) == num_hidden_layers:
                raise RuntimeError(f"Search already completed; see {config_path}.")
        print(f"--- Searching layer {layer_idx} ---")

    bsz, _, q_len, head_dim = query_states.shape
    output = torch.empty_like(query_states)
    new_config: dict[int, dict] = {}

    for head in range(query_states.size(1)):
        q = query_states[:, head, :, :].unsqueeze(1)
        k = key_states[:, head, :, :].unsqueeze(1)
        v = value_states[:, head, :, :].unsqueeze(1)

        if is_search and layer_idx >= len(config_list):
            new_config[head] = search_pattern(q, k, head)
        
        if layer_idx >= starting_layer and not is_search:
            attn_output = minference_prefill_kernel(q, k, v, head, layer_idx, prefill_kwargs["attn_forward_config"])
        else:
            attn_output = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1,2), 0.0, softmax_scale=None, causal=q_len != 1).view(bsz, 1, q_len, head_dim)
        output[:, head:head + 1] = attn_output

    # Save updated search configs
    if is_search and new_config and config_path:
        config_list.append(new_config)
        with open(config_path, "w") as f:
            json.dump(config_list, f, indent=2)
    return output
