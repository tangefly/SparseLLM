from core import InferEngine

if __name__ == "__main__":
    model_name = "/home/tanger/workspace/models/Qwen2.5-7B-Instruct"
    engine = InferEngine(model_name=model_name, attn_type="minference")
    output = engine.chat("介绍一下你自己！")
    print(output)