# Copyright (c) 2024-2025 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import random

import torch
from args import parse_args
from eval_utils import (
    DATA_NAME_TO_MAX_NEW_TOKENS,
    create_prompt,
    load_data,
    check_benchmark_availability
)
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    GenerationConfig,
)
from core.mapping import minference_get_model

def truncate_input(input: list, max_length: int, manner="middle"):
    if max_length < 0:
        return input
    if len(input) <= max_length:
        return input
    if manner == "middle":
        split = max_length // 2
        return input[0:split] + input[-split:]
    else:
        return None


def truncate_by_tokens(input, tok, max_tokens, manner: str = "middle"):
    tokens = tok.encode(input)
    len_before = len(tokens)
    print(f"# tokens before: {len_before}")
    tokens = truncate_input(tokens, max_length=max_tokens, manner=manner)
    len_after = len(tokens)  # type: ignore
    print(f"# tokens after: {len_after}")
    assert len_after <= len_before
    assert len_after <= max_tokens or max_tokens < 0
    return tokens


def get_pred(
    model,
    tok: AutoTokenizer,
    input_text: str,
    max_input_length: int,
    generation_config: GenerationConfig = None,
) -> str:
    """
    Truncate down to 128k then make inference.
    """
    input_tokens = truncate_by_tokens(input_text, tok, max_input_length)
    input_tensors = {
        "input_ids": torch.tensor(input_tokens).unsqueeze(0).to(model.device)
    }
    
    outputs = model.generate(**input_tensors, generation_config=generation_config)

    output = outputs[0, len(input_tokens) :]
    output = tok.decode(output, skip_special_tokens=True)
    output = output.strip()

    print("Chunked generation:", output)
    return output


def load_model(
    model_name: str,
    config_path: str
):
    kwargs = {"is_search": True, "config_path": config_path}
    model, tokenizer = minference_get_model(model_name, kwargs)
    model = model.to("cuda")

    return model, tokenizer

if __name__ == "__main__":
    args = parse_args()
    model_name = args.model_name_or_path
    max_seq_length = args.max_seq_length
    real_model_name = model_name.split("/")[-1]
    data_name = args.task
    config_path = args.config_path
    sample_num = 1

    # Download Dataset
    print("Check data ...")
    check_benchmark_availability(args.data_dir)

    # Model
    print("Load model ...")
    model, tokenizer = load_model(
        model_name,
        config_path
    )
    results = {}

    max_new_tokens = DATA_NAME_TO_MAX_NEW_TOKENS[data_name]
    if max_new_tokens >= max_seq_length:
        max_new_tokens = 500
    
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        num_return_sequences=1,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )

    # Data
    examples = load_data(data_name, data_dir=args.data_dir)

    print("======== Search Pattern ========")
    print(f"# sample_num: {sample_num}")
    print(f"Max new tokens: {max_new_tokens}")

    selected_sample = random.sample(examples, sample_num)

    for i, eg in tqdm(enumerate(selected_sample), total=len(selected_sample), desc=f"Search ..."):
        input_text = create_prompt(eg, data_name, real_model_name, args.data_dir)
        print(f"====== Example {i} ======")

        messages = [
            {"role": "user", "content": input_text},
        ]

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True, 
            tokenize=False
        )

        pred = get_pred(
            model,
            tokenizer,
            inputs,
            max_input_length=max_seq_length - max_new_tokens,
            generation_config=generation_config,
        )
