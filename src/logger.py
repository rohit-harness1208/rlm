"""
RLM Logger
==========
Centralised logging configuration for the Fractal-Context RLM agent.
All modules import `log` from here so formatting is consistent.

Log levels used:
  DEBUG   — low-level internals (message contents, token slices)
  INFO    — normal flow (query received, node entered, answer ready)
  WARNING — recoverable issues (fallback triggered, depth cap hit)
  ERROR   — unexpected failures
"""

import logging
import sys


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("rlm")
    if logger.handlers:
        return logger  # already configured (e.g. during hot-reload)

    logger.setLevel(logging.DEBUG)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


log = _build_logger()
