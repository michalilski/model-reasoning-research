"""Print one dotted key from a YAML config, e.g. `llm.model`."""

import argparse
from pathlib import Path

import yaml


def lookup(config: dict, dotted_key: str) -> object:
    """Walk a nested dict along a dotted key."""
    value: object = config
    for part in dotted_key.split("."):
        value = value[part]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("key")
    args = parser.parse_args()
    print(lookup(yaml.safe_load(args.config.read_text()), args.key))


if __name__ == "__main__":
    main()
