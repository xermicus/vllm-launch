# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

vLLM workspace for serving LLMs as OpenAI-compatible API servers over LAN. Runs on a multi-GPU setup (4x NVIDIA GPUs, CUDA arch 12.0, CUDA 13.0) at `192.168.178.14`.

## Running

Uses `uv` as the package manager. Python 3.12.10 exact.

```bash
# Install dependencies
uv sync

# Launch a model server (default port 9001)
./launch-llm.py --cfg qwen3-coder-next.json
./launch-llm.py --cfg glm-4.7-fp8.json --port 9002
```

The script is directly executable via its uv shebang (`#!/usr/bin/env -S uv run --pre`).

## Architecture

Single-script launcher (`launch-llm.py`) that:
1. Sets env vars (CUDA arch, torch inductor cache) before importing torch/vllm
2. Configures TF32 precision globally
3. Reads a JSON config file specifying model path and vLLM serve args
4. Runs vLLM's OpenAI-compatible API server via uvloop

Model configs are JSON files at the repo root. Each has an `"args"` array of vLLM CLI arguments (model path, tensor parallelism, tool/reasoning parsers, etc.). To add a new model, create a new JSON config following the same pattern.

Base server args (host, port, seed, prefix caching, priority scheduling) are hardcoded in `launch-llm.py`. Model-specific args come from the JSON config and are appended.

## Dependencies

Key packages: `vllm==0.15.1`, `torch==2.9.1`, `transformers==4.56.1`. PyTorch wheels come from the cu130 index. vLLM is pinned to a specific GitHub release wheel.
