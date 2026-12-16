"""Copy the hand-picked few-shot figures for prompt into datasets/prompts/fewshot/.

Figures were chosen by viewing candidates from datasets/work/unused_papers.parquet only.
Each image is downsized (longest side <= 512 px); paper_ids are recorded in papers.json so
they can be excluded from every later split.
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image

FEWSHOT = [  # (example id, figure_id, role)
    ("ex1", "dc5755a9-d2d9-4bfd-9885-3c8d9556b40a_fig03", "mixed + multi-technique (EM + diffraction), spectra are not imaging"),
    ("ex2", "98410581-ad71-4499-bbca-f8f209ab5215_fig10", "false-colour acquired image (infrared thermography) vs computed heatmap; + SEM"),
    ("ex3", "5a662faa-e18e-4d81-b95b-83ab9116bff0_fig08", "confusable pair: AFM looks like SEM; caption decides; mixed"),
    ("ex4", "16cef9e2-c3d1-4e53-87d0-1410108dd4c6_fig04", "scientific image with none of the 16 (PET)"),
    ("ex5", "42d5c1f9-cd2a-4f35-9bf4-a4b0833053b8_fig07", "simulation render on brain surface + box plot -> negative"),
    ("ex6", "eb8edecc-f963-4d56-989a-2e474495e009_fig02", "photo of lab equipment / setup -> negative"),
]
OUT = Path("datasets/prompts/fewshot")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    unused = set(pd.read_parquet("datasets/work/unused_papers.parquet").paper_id)
    man = pd.read_parquet("data/corpus_manifest.parquet").set_index("figure_id")
    records = []
    for ex, fid, role in FEWSHOT:
        row = man.loc[fid]
        assert row.paper_id in unused, fid
        im = Image.open(row.image_path).convert("RGB")
        im.thumbnail((512, 512))
        im.save(OUT / f"{ex}.png")
        records.append({"example": ex, "figure_id": fid, "paper_id": row.paper_id,
                        "unit": row.unit, "source_image": row.image_path, "role": role,
                        "size": list(im.size)})
    (OUT / "papers.json").write_text(json.dumps(
        {"paper_ids": sorted({r["paper_id"] for r in records}), "examples": records}, indent=1))
    print(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
