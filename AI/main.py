import json
from pathlib import Path
from training import run


def main():
    root = Path(__file__).resolve().parent
    config = json.loads((root / "hyperparameters.json").read_text(encoding="utf-8"))
    run(root, config)


if __name__ == "__main__":
    main()
