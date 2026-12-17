"""Caption-masked inference with the fine-tuned SigLIP2 ensemble."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from methods.current import ROOT, Detector, verify_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        verify_artifacts(args.models)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    detector = Detector(args.models, offline=args.offline, use_captions=False)
    row = SimpleNamespace(figure_id=args.image.stem, image_path=args.image.resolve(), caption="",
                          page=None, docling_label=None)
    score, = detector.predict([row])
    print(json.dumps({"scientific_figure_probability": score["p_sci"], "scientific_figure": score["pred_sci"]}))


if __name__ == "__main__":
    main()
