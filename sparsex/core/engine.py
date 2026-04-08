from methods import MInference
from transformers import pipeline
from transformers import AutoTokenizer

class InferEngine:
    def __init__(
        self,
        model_name: str = None,
        **kwargs,
    ):
        self.model_name = model_name

    def chat(self, prompt: str) -> str:
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        messages = [
            {"role": "user", "content": prompt},
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        pipe = pipeline("text-generation", model=self.model_name, torch_dtype="auto", device_map="auto")

        minference_patch = MInference(
            attn_type="minference",   # 默认 sparse 方法
            model_name=self.model_name
        )

        pipe.model = minference_patch(pipe.model)

        output = pipe(
            prompt,
            max_new_tokens=2048,
            do_sample=False
        )

        output = output[0]["generated_text"]

        return output