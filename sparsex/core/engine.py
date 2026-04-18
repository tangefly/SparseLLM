from transformers.tokenization_utils_base import BatchEncoding
from .mapping import SUPPORT_ATTENTION_TYPE, FUNCTION_MAPPING

class InferEngine:
    def __init__(
        self,
        model_name: str = None,
        attn_type: str = None,
        device: str = "cuda",
        attn_kwargs: dict = None,
        **kwargs,
    ):
        self.model_name = model_name
        self.attn_type = attn_type
        self.device = device
        self.attn_kwargs = attn_kwargs

        self.model, self.tokenizer = self.get_model(self.model_name, self.attn_type)
    
    def get_model(self, model_name: str, attn_type: str):
        if self.attn_type not in SUPPORT_ATTENTION_TYPE:
            raise ValueError(f"{self.attn_type} is not supported now!")
        model, tokenizer = FUNCTION_MAPPING[attn_type](model_name, self.attn_kwargs)
        model = model.to(self.device)

        return model, tokenizer

    def chat(self, prompt: str, max_new_tokens: int = 512) -> str:

        messages = [
            {"role": "user", "content": prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True
        )
        
        if isinstance(inputs, BatchEncoding):
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )
        else:
            inputs = inputs.to(self.model.device)
            outputs = self.model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
            )
        
        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return response
