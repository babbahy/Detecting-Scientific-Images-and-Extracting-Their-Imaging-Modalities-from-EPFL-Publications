[← README](../README.md)

# Full pipeline: papers → Docling → our model → dashboard

`src/pipeline.py` runs every stage on EPFL papers. It needs the [Setup](../README.md#setup) and `models.zip` unzipped (our model in `data/models/`; `figures.zip` is not needed). Downloading papers needs an Infoscience API token: `cp .env.example .env`, then paste a token (the file says how to get one). Without a token Infoscience answers automated requests with a CAPTCHA. Every step resumes where it stopped and skips work already done.

```sh
# A quick check on a few papers, in a separate folder (a few minutes):
python src/pipeline.py all --work data/demo --units LBEN --papers 3 --new-only --max-pages 30

# Everything: all papers of the 43 labs in config/units.txt (about 5,000 PDFs, 44 GB), then the dashboard.
python src/pipeline.py all --workers 2 --processes 3 --half
```

`all` runs the steps below in order and then opens the dashboard on http://localhost:8501. Each step can also be run on its own (add the same `--work` folder to each):

| Step | Command | Writes (under `--work`, by default the repository root) |
|---|---|---|
| 1. Papers | `python src/pipeline.py download` (options `--units LBEN LSENS`, `--papers N` per lab, newest first, `--new-only` to skip papers of our dataset, `--max-pages P`) | `downloads/<lab>/<paper uuid>/`: the PDF and `meta.json` |
| 1, by hand | `python src/pipeline.py add paper.pdf --uuid <uuid> --unit LBEN --title "..." --year 2024`, for a PDF saved in a browser from `https://infoscience.epfl.ch/entities/publication/<uuid>` | the same |
| 2. Docling | `python src/pipeline.py convert --workers 2` | `downloads/.../docling/`: figure images, captions, markdown |
| 3. Figure table | `python src/pipeline.py manifest`: drops figures under 100 pixels and near-duplicates found in 3+ papers, links the sentences that cite each figure, marks figures of our dataset | `data/corpus_manifest.parquet` |
| 4. Our model | `python src/pipeline.py score --processes 3 --half`: fine-tuned SigLIP 2 + BGE captions, the probability that each figure is scientific and 16 technique scores | `data/corpus/scores.parquet`, `data/corpus/thumbs/` |
| 5. Dashboard | `python src/pipeline.py dashboard` (or `streamlit run src/dashboard.py -- --data <work>/data/corpus`) | – |

`python src/pipeline.py status` shows how far each step got. Steps 2 to 4 are the code that built the delivered corpus: on three papers, Docling re-extracted 18 of their 19 kept figures pixel for pixel. Docling and scoring dominate the run time; on an Apple-silicon laptop the full corpus takes about a day. `--workers` (PDFs converted at the same time, about 3 GB of memory each, default 2) and `--processes` (copies of our model sharing the figures in chunks of 512, about 4 GB each, default 1) only make the run faster: the scores are the same with any number.
