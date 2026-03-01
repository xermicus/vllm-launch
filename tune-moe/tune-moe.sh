#!/usr/bin/env bash
# Generate an optimized fused MoE (Mixture of Experts) Triton kernel config
# for MiniMax-M2.5 on this GPU (RTX PRO 6000 Blackwell).
#
# vLLM ships pre-tuned configs for common GPUs but not this one, so it falls
# back to conservative defaults. This script runs an exhaustive grid search
# over Triton block sizes, warp counts, and pipeline stages for each batch
# size, then writes the best config to vLLM's built-in configs directory.
#
# Uses Ray to distribute the search across all 4 GPUs in parallel.
# Stop any running vLLM servers first -- this will saturate all GPUs.
#
# The benchmark script is from vLLM's source repo (not installed with pip):
#   https://github.com/vllm-project/vllm/blob/v0.15.1/benchmarks/kernels/benchmark_moe.py
set -euo pipefail

/home/neo/code/vllm-launch/.venv/bin/python ./benchmark_moe.py \
  --model /home/neo/huggingface/MiniMaxAI/MiniMax-M2.5 \
  --tp-size 4 \
  --dtype fp8_w8a8 \
  --tune \
  --trust-remote-code \
  --save-dir /home/neo/code/vllm-launch/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/configs/
