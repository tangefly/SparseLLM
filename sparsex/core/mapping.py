from transformers import AutoModelForCausalLM, AutoTokenizer
from methods import MInference

SUPPORT_ATTENTION_TYPE = ["minference"]

def minference_get_model(model_name: str, attn_kwargs: dict = None):

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto"
    )

    if attn_kwargs == None:
        attn_kwargs = {}
    
    minference_patch = MInference(
        attn_type="minference",
        model_name=model_name,
        **attn_kwargs
    )

    model = minference_patch(model)

    return model, tokenizer

FUNCTION_MAPPING = {
    "minference": minference_get_model
}