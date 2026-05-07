## Getting Started

### Installation

```
# install sparse-attention
git clone https://github.com/tangefly/sparse-attention.git
cd sparse-attention
pip install .

# install flash-attention
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
python setup.py install

# install transformers
pip install transformers

# install sparsex
pip install -e .
```

### Usage

```
cd sparsex
python infer.py \
    --model_name /home/tanger/workspace/models/Qwen3-4B \
    --attn_type minference \
    --max_new_tokens 20480
```

## Supported Methods

| Method                                         | Stage   | Usage |
| ---------------------------------------------- | ------- | ----- |
| [MInference](https://arxiv.org/abs/2407.02490) | prefill | [MInference.md](https://github.com/tangefly/SparseX/blob/main/docs/MInference.md)      |

