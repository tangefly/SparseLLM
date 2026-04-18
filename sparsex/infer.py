from core import InferEngine

if __name__ == "__main__":
    # Qwen2.5-7B-Instruct
    # model_name = "/home/xiaoxunpeng/workplace/Models/Qwen2.5-7B-Instruct"
    # engine = InferEngine(model_name=model_name, attn_type="minference")
    # output = engine.chat("介绍一下你自己！")
    # print(output)

    # /public/home/xiaoxunpeng/Models/Qwen3-8B
    # model_name = "/public/home/xiaoxunpeng/Models/Qwen3-8B"
    # engine = InferEngine(model_name=model_name, attn_type="minference")
    # output = engine.chat("介绍一下你自己！")
    # print(output)

    # /public/home/xiaoxunpeng/Models/Qwen3-4B
    model_name = "/public/home/xiaoxunpeng/Models/Qwen3-4B"
    engine = InferEngine(model_name=model_name, attn_type="minference")
    output = engine.chat("介绍一下你自己！", max_new_tokens = 20480)
    print(output)