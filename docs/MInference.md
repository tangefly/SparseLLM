## Supported Models

| Model                                                             | Model size                       | Attention             |
| ----------------------------------------------------------------- | -------------------------------- | -------------------- |
| [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25)                 | 7B      | FullAttention                    |
| [Qwen3](https://huggingface.co/collections/Qwen/qwen3)                 | 4B/9B      | FullAttention                    |

## Tools

### Generate Attention Config For New Model

```
cd ./sparsex/methods/minference/tools/search
# Example
bash search_pattern.sh Qwen3-8B 40960 -1 minference
```