#!/usr/bin/env python3
"""Public EnSIMem Step-6 entry point for LoCoMo."""

from importlib import import_module


def main() -> None:
    implementation = import_module("ensimem_generation")
    implementation.main()


if __name__ == "__main__":
    main()
