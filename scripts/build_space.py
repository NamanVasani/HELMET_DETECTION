"""Assemble a ready-to-upload Hugging Face Space folder in dist/space (see DEPLOY.md).

    python scripts/build_space.py [--with-weights]

Copies space/app.py, space/requirements.txt, space/README.md, the helmet/ package (without the dashboard's static
files), thresholds.json, model-manifest.json and the sample photos. --with-weights also copies best.pt so the Space
does not need to download it from the GitHub Release on first start.
"""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def build(output, with_weights=False):
    output = Path(output)
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copy2(ROOT / "space" / name, output / name)
    shutil.copytree(ROOT / "helmet", output / "helmet", ignore=shutil.ignore_patterns("__pycache__", "static"))
    for name in ("thresholds.json", "model-manifest.json"):
        shutil.copy2(ROOT / name, output / name)
    (output / "samples").mkdir()
    for path in sorted((ROOT / "samples").glob("*.jpg")) + [ROOT / "samples/ATTRIBUTION.md"]:
        shutil.copy2(path, output / "samples" / path.name)
    if with_weights:
        shutil.copy2(ROOT / "best.pt", output / "best.pt")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "dist/space")
    parser.add_argument("--with-weights", action="store_true")
    args = parser.parse_args()
    output = build(args.output, args.with_weights)
    print(f"Space folder ready: {output}")
    for path in sorted(output.rglob("*")):
        if path.is_file() and "helmet" not in path.relative_to(output).parts[:1]:
            print("  ", path.relative_to(output))


if __name__ == "__main__":
    main()
