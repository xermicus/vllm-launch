#!/usr/bin/env -S uv run --pre

import os
import json

os.nice(20)

import sys
from pathlib import Path
from dataclasses import dataclass
from jsonargparse import CLI

cwd = Path(os.path.dirname(os.path.abspath(__file__)))
os.chdir(cwd)
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cwd / "compile_cache")
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ["VLLM_SLEEP_WHEN_IDLE"] = "1"

# nvcc (CUDA 13.2) cannot parse gcc 16's libstdc++ headers (deducing-this, __builtin_is_virtual_base_of);
# pin runtime JITs (flashinfer, etc.) to gcc 15 if present. Respects an existing NVCC_PREPEND_FLAGS/NVCC_CCBIN
# override, and is a no-op on systems with a compatible host gcc (≤14) or no gcc 15 installed.
if "NVCC_PREPEND_FLAGS" not in os.environ and "NVCC_CCBIN" not in os.environ:
    for _gxx in ("/usr/bin/g++-15", "/opt/gcc-15/usr/bin/g++"):
        if os.path.exists(_gxx):
            os.environ["NVCC_PREPEND_FLAGS"] = f"-ccbin {_gxx}"
            break

import torch

torch.backends.fp32_precision = "tf32"
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"
torch.backends.cudnn.rnn.fp32_precision = "tf32"

import transformers
import vllm
import uvloop

from vllm.entrypoints.utils import cli_env_setup
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.utils.argparse_utils import FlexibleArgumentParser


@dataclass(kw_only=True)
class Args:
    port: int = 9001
    cfg: Path


if __name__ == "__main__":
    cmdline_args = CLI(Args, as_positional=False)
    with open(cmdline_args.cfg, "r") as fp:
        config = json.loads(fp.read())

    for k, v in config.get("env", {}).items():
        os.environ[k] = v

    cli_env_setup()
    parser = FlexibleArgumentParser(
        description="vLLM OpenAI-Compatible RESTful API server."
    )
    parser = make_arg_parser(parser)
    # .venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py
    args = [
        "--host",
        "0.0.0.0",
        "--port",
        str(cmdline_args.port),
        "--seed",
        "234785107",
        "--download-dir",
        str(cwd / "download"),
        "--enable-prefix-caching",
        "--scheduling-policy",
        "priority",
        "--disable-access-log-for-endpoints",
        "/health,/metrics,/ping"
    ]
    args = args + config["args"]
    args = parser.parse_args(args)
    validate_parsed_serve_args(args)
    uvloop.run(run_server(args))
