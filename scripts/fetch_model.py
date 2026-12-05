"""Download and verify the trained helmet weights (best.pt) named in model-manifest.json.

    python scripts/fetch_model.py            # download once; does nothing if best.pt exists
    python scripts/fetch_model.py --url URL  # use a mirror (e.g. a Hugging Face Hub file URL)

The app also does this automatically on first start.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/fetch_model.py`
from helmet.model_files import ensure_model  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="download from this URL instead of the manifest URL")
    parser.add_argument("--target", type=Path, help="where to save (default: best.pt in the project root)")
    args = parser.parse_args(argv)
    print(ensure_model(args.target, url=args.url))


if __name__ == "__main__":
    main()
