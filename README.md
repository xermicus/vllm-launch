# vLLM launch

vLLM workspace for serving LLMs as OpenAI-compatible API servers over LAN. Runs on a NVIDIA multi-GPU setup.

> **Note**
> Arch Linux currently ships GCC 16 and CUDA 13, which is an incompatible combination.
> Workaround: Install the `gcc15` or keep a gcc 15 install at `/opt/gcc-15/usr/bin/g++`.

## Obtaining models

A main feature of this script is that you control where you want to store the models.

For example using [huggingface CLI](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli):

```bash
hf download --local-dir /home/neo/models/MiniMaxAI/MiniMax-M2.7 MiniMaxAI/MiniMax-M2.7
```

Then you just edit the config JSON files with the model path.

## Running

Uses `uv` as the package manager. Python 3.12.10 exact.

```bash
# Install dependencies
uv sync

# Launch a model server (default equals to --port 9001)
./launch-llm.py --cfg cfg/minimax-m27.json
```

The script is directly executable via its uv shebang (`#!/usr/bin/env -S uv run --pre`).

## More details

Single-script launcher (`launch-llm.py`) that:
1. Sets env vars (CUDA arch, torch inductor cache) before importing torch/vllm
2. Configures TF32 precision globally
3. Reads a JSON config file specifying model path and vLLM serve args
4. Runs vLLM's OpenAI-compatible API server via uvloop

Model configs are JSON files at `cfg/`. Each has an `"args"` array of vLLM CLI arguments (model path, tensor parallelism, tool/reasoning parsers, etc.). To add a new model, create a new JSON config following the same pattern.

Base server args (host, seed, prefix caching, priority scheduling) are hardcoded in `launch-llm.py`. Model-specific args come from the JSON config and are appended.

