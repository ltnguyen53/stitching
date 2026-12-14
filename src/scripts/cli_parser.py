#!/usr/bin/env python3
"""Shared argument parser with consistent English help and error messages."""

from __future__ import annotations

import argparse
import sys


class EnglishArgumentParser(argparse.ArgumentParser):
    """Argument parser that consistently displays English help and errors."""

    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "Usage:", 1)

    def format_help(self) -> str:
        content = super().format_help()
        content = content.replace("usage:", "Usage:", 1)
        content = content.replace("options:", "Options:", 1)
        content = content.replace("show this help message and exit", "Show this help message and exit.")
        return content

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, f"Argument error: {message}\n")
