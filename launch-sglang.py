#!/usr/bin/env -S uv run --pre --no-project
# /// script
# requires-python = "==3.12.10"
# dependencies = [
#     "jsonargparse>=4.40.1",
#     "torch==2.9.1",
#     "torchaudio==2.9.1",
#     "torchvision==0.24.1",
#     "sglang @ git+https://github.com/sgl-project/sglang.git@main#subdirectory=python",
#     "sgl-kernel @ https://github.com/sgl-project/whl/releases/download/v0.3.21/sgl_kernel-0.3.21%2Bcu130-cp312-abi3-manylinux2014_x86_64.whl",
#     "flashinfer-python==0.6.4",
#     "flashinfer-jit-cache==0.6.4",
# ]
#
# [tool.uv]
# index-strategy = "unsafe-best-match"
# prerelease = "allow"
# override-dependencies = [
#     "torch==2.9.1",
#     "torchaudio==2.9.1",
#     "torchvision==0.24.1",
#     "sgl-kernel @ https://github.com/sgl-project/whl/releases/download/v0.3.21/sgl_kernel-0.3.21%2Bcu130-cp312-abi3-manylinux2014_x86_64.whl",
#     "flashinfer-python==0.6.4",
#     "flashinfer-cubin==0.6.4",
#     "flashinfer-jit-cache==0.6.4",
#     "nvidia-cudnn-cu13>=9.15",
# ]
#
# [[tool.uv.index]]
# url = "https://download.pytorch.org/whl/cu130"
#
# [[tool.uv.index]]
# url = "https://flashinfer.ai/whl/cu130"
# ///

import os
import json
import sys
from pathlib import Path
from dataclasses import dataclass
from jsonargparse import CLI

cwd = Path(os.path.dirname(os.path.abspath(__file__)))

os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cwd / "compile_cache")
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"

os.nice(20)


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

    from sglang.srt.server_args import prepare_server_args
    from sglang.launch_server import run_server

    sys.argv = [
        "sglang.launch_server",
        "--host", "0.0.0.0",
        "--port", str(cmdline_args.port),
        "--random-seed", "234785107",
        "--download-dir", str(cwd / "download"),
        "--schedule-policy", "fcfs",
    ] + config["args"]

    server_args = prepare_server_args(sys.argv[1:])
    run_server(server_args)
