# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

# TASKS=("kv_retrieval" "longbook_choice_eng" "math_find" "longbook_qa_chn" "longbook_qa_eng" "longdialogue_qa_eng" "code_debug" "longbook_sum_eng" "number_string" "passkey")
TASKS=("longbook_sum_eng")

export TOKENIZERS_PARALLELISM=false
SCRIPT_DIR=$(dirname "$0")

for task in ${TASKS[@]}; do
echo $task
python "$SCRIPT_DIR/search_pattern.py" \
    --task $task \
    --model_name_or_path ${1} \
    --data_dir ./data \
    --output_dir ./results \
    --max_seq_length $2 \
    --rewrite \
    --num_eval_examples $3 --topk 1 --starting_layer 0 --attn_type $4
done

# bash search_pattern.sh gradientai/Llama-3-8B-Instruct-262k 160000 -1 minference
# bash search_pattern.sh /public/home/xiaoxunpeng/Models/Qwen3-8B 40960 -1 minference

CUDA_VISIBLE_DEVICES=7 \
python search_pattern.py \
    --task longbook_sum_eng \
    --model_name_or_path /public/home/xiaoxunpeng/Models/Qwen3-4B \
    --data_dir ./data \
    --output_dir ./results \
    --max_seq_length 40960 \
    --rewrite \
    --num_eval_examples -1 --topk 1 --starting_layer 0 --attn_type minference \
    --is_search \
    --config_path /home/xiaoxunpeng/workplace/SparseX/sparsex/methods/minference/configs/Qwen3_4B_Think_40k_best_pattern.json