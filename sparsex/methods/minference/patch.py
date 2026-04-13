# Copyright (c) 2024-2025 Microsoft
# Licensed under The MIT License [see LICENSE for details]

from functools import partial
from .modules.forward import PREFILL_MAPPING, FORWARD_MAPPING

def attention_patch(model, config):
    model_type = model.config.model_type

    Attention = model.model.layers[0].self_attn.__class__

    prefill_forward = PREFILL_MAPPING[config.attn_type]

    forward = partial(
        FORWARD_MAPPING[model_type],
        prefill_forward=prefill_forward,
        attn_forward_config=config.attn_kwargs
    )

    def update_module(m):
        if isinstance(m, Attention):
            m.forward = (
                lambda self, *args, **kwargs: forward(self, *args, **kwargs)
            ).__get__(m, Attention)

    model.apply(update_module)
    return model