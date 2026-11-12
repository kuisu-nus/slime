source scripts/models/qwen3.5-35B-A3B-vl.sh
PYTHONPATH=/root/Megatron-LM/ torchrun --nproc-per-node 8 \
   tools/convert_hf_to_torch_dist.py \
   ${MODEL_ARGS[@]} \
   --hf-checkpoint /eds-data/home/kuisu/01.data/03.model/Qwen3.5-35B-A3B-FP8/ \
   --save /eds-data/home/kuisu/01.data/03.model/Qwen3.5-35B-A3B-FP8_torch_dist/
