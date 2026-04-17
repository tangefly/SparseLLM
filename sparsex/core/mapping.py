from transformers import AutoModelForCausalLM, AutoTokenizer
from methods import MInference

SUPPORT_ATTENTION_TYPE = ["minference"]

def minference_get_model(model_name: str, attn_kwargs: dict):

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto"
    )

    minference_patch = MInference(
        attn_type="minference",
        model_name=model_name
    )

    model = minference_patch(model)

    return model, tokenizer

FUNCTION_MAPPING = {
    "minference": minference_get_model
}