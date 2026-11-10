# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import functools
import logging

import torch

logger = logging.getLogger(__name__)


def _compile_config():
    # AOTAutograd's CUDA-graph-safe RNG functionalization (on by default since
    # PyTorch 2.6) seeds fresh generator states from the CPU generator the first time
    # a graph with a random op runs (SDPA counts as one), which shifts every later
    # random draw of the training loop compared to eager. We do not use CUDA graphs;
    # the non-graph-safe path saves and restores the CUDA RNG state around
    # recomputation, as eager checkpointing does, and draws nothing.
    functorch_config = getattr(torch._functorch, "config", None)
    if hasattr(functorch_config, "graphsafe_rng_functionalization"):
        return functorch_config.patch(graphsafe_rng_functionalization=False)
    return contextlib.nullcontext()


def compile_with_fallback(fn, **compile_kwargs):
    """Wrap `fn` with `torch.compile`, falling back to eager if compilation fails.

    torch.compile needs a working Triton toolchain for the current GPU. When it is
    missing (or compilation fails for any other reason) the first call raises; we log
    the error once and run `fn` eagerly from then on, so the result only depends on
    whether the compiled path is available, never on the caller.
    """
    if not hasattr(torch, "compile"):
        return fn

    compiled = torch.compile(fn, **compile_kwargs)
    use_compiled = True

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal use_compiled
        if use_compiled:
            try:
                with _compile_config():
                    return compiled(*args, **kwargs)
            except Exception as exc:
                use_compiled = False
                logger.warning(
                    f"torch.compile failed for {getattr(fn, '__qualname__', fn)}, "
                    f"running eagerly instead: {exc}"
                )
        return fn(*args, **kwargs)

    return wrapper
