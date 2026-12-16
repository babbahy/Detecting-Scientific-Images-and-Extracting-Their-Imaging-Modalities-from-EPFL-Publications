# Verification report: datasets

## Re-run on the released build (2026-12-16, evening): PASS

`python experiments/dataset/verify/verify.py` was re-run on the released dataset (3,766 sample figures,
110 enrichment figures, 68 rare-test figures). Leakage, near-duplicates, provenance, sampling, enrichment, datasheet and
review-queue checks pass. The near-duplicate failure described below is fixed: 0 pairs at Hamming distance <= 4
between any two of train, val, test, enrichment and rare_test. The consistency check reports one expected difference:
4 figures of `work/sample.parquet` are not in the detection tables. They are the 4 training figures removed after
labelling because a held-out figure lies within Hamming distance 8 (distances 6, 6, 6 and 8), as described in the
datasheet and in Appendix B of the report. Raw output: `experiments/dataset/verify/verify_results.json`.

The rest of this file is the first verification, of an earlier build (3,770 rows, 115 enrichment figures), kept as a
record.


Independent verifier, 2026-12-16. Every number was recomputed from the files on disk (parquets, raw label JSON, maps, `data/corpus_manifest.parquet`) by `experiments/dataset/verify/verify.py`, which imports no builder code. Its raw output is in `experiments/dataset/verify/verify_results.json`. No file under `datasets/` or `experiments/dataset/` was modified apart from this report and the `verify/` folder.

## Overall verdict: FAIL (one check, narrow fix)

Nine of the ten checks pass. Check 2 (near-duplicates) fails: 3 enrichment (modality train) figures are near-identical copies of 3 rare_test figures, all `depth_imaging`. They come from different versions of the same work, filed under different `paper_id`s. Because rare_test has only 7 `depth_imaging` positives, this inflates any rare_test depth_imaging score. The fix is small: drop those 3 rare_test figures, or drop the 2 enrichment papers and re-run enrichment. With that fixed, the verdict would be PASS WITH CAVEATS. The caveats are the sub-threshold train/test duplicates and the pilot/val overlap described below.

## Results per check

| # | check | result | key numbers |
|---|---|---|---|
| 1 | Leakage | PASS | 0 shared papers across det/mod train/val/test. Enrichment and rare_test share 0 papers with the sample and 0 with each other. Few-shot papers (6) and pilot papers (50) appear 0 times, as papers or as figures, in any file. splits.json paper_split agrees with every detection row (0 mismatches). |
| 2 | Near-duplicates (pHash Hamming <= 4) | **FAIL** | Distance <= 4: train-val 0, train-test 0, val-test 0, enrichment-val 0, enrichment-test 0, rare_test-train 0, **enrichment-rare_test 3**. 0 duplicate figure_ids within or across files. 0 enrichment or rare_test figures appear in detection. |
| 3 | Consistency | PASS | Detection has 3,770 rows and matches sample.parquet figure for figure (0 missing, 0 extra, 0 split mismatches, 0 task_id mismatches, 0 metadata mismatches). Modality sample rows = 1,197 = detection scientific rows. All are is_scientific with the same split and labels. Non-scientific rows: 0 with any technique, 0 with is_mixed. Enrichment rows exist only in modality/train (115). All 3,953 image paths exist. prompt_hash is the same in all 5,150 rows and equals the recomputed sha256 of prompt.md (`31b25c19…f522`); prompt.sha256 agrees. |
| 4 | Label provenance | PASS | Final labels were recomputed from raw JSON for every row (detection and modality train/val/test, enrichment, rare_test): 0 mismatches on is_scientific, is_mixed and the 16 techniques, and 0 label_source mismatches. haiku_*/opus_* columns match the raw JSON. Sample: 2,046 Opus-labelled figures, 153 disagreements, 153 adjudications (0 disagreements without one, 0 adjudications without a disagreement). Topup: 444 Haiku-positive candidates, all Opus-labelled, 54 disagreements, all adjudicated. No missing or unmapped label files. No non-boolean raw values. |
| 5 | Sampling | PASS | 38 labs, at most 15 papers per lab, 534 papers. All 37 labs with >= 3 papers appear in all three splits (UPGALLINI has 1 paper). Figure shares: train 2,639 (70.0%), val 566 (15.0%), test 565 (15.0%). Paper shares: 327 / 104 / 103 (61.2 / 19.5 / 19.3%). |
| 6 | Enrichment rules | PASS | 8 techniques had fewer than 40 train positives before enrichment. 115 figures added, each with `enriched_for` set and that flag true. No lab exceeds max(5, ceil(added/3)); infrared_imaging/IVRL is exactly at its cap of 9. All 115 enrichment and 68 rare_test figures were Opus-checked and come from the correct pool. rare_test is exactly the set of eligible figures (68 of 68). |
| 7 | Datasheet | PASS | Every number in sections 2 to 8 was recomputed: 0 mismatches. All six required limitations are stated. |
| 8 | Blindness | PASS | Opus task inputs (`work/tasks`, `audit_p*/tasks`, `topup_audit/tasks`) contain only id, path, caption and mentions, with no labels. Over all 1,131 val/test figures: 285 identical quotes (all caption quotes), 0 identical "visual:" descriptions, 0 Opus outputs mentioning Haiku. The 40-figure sample shows no copying. |
| 9 | Quality spot check | PASS | All 15 final labels follow the rubric. A few are boundary cases (below). |
| 10 | Review tooling | PASS | `py_compile` of review_app.py and 04_merge_human.py: OK. review_queue has 1,199 rows = 566 val + 565 test + 68 rare_test, each exactly once, with the correct split. The CSV has the same ids. |

## Discrepancies in full

### D1 (check 2, FAIL): enrichment vs rare_test near-duplicates

These are files `modality/train.parquet` (source=enrichment) vs `modality/rare_test.parquet`, joined on `figure_id` to the `phash` column of the corpus manifest. Expected 0 pairs at distance <= 4; found 3:

| enrichment figure (train) | rare_test figure | Hamming distance | why |
|---|---|---|---|
| `12361b6b-524e-41d6-950d-2d8780499b70_fig07` (LTS4 thesis "Graph Signal Processing…") | `56687fc6-eb58-4244-828a-66f2b4811dc2_fig01` (LTS4 article "Graph-based compression of dynamic 3D point cloud sequences") | 4 | same point-cloud figure; the thesis reuses the article |
| `12361b6b-…_fig08` | `56687fc6-…_fig02` | 4 | same ("yellow dress" point cloud; identical caption text) |
| `918abd7f-1af2-4e96-a98f-5d241850b7f0_fig07` (AQUA, 128×128 SPAD LiDAR, conference) | `fcad82b5-720f-4106-a463-16b46f33dc4f_fig08` (AQUA, same sensor, journal) | 0 | identical image |

All three are `depth_imaging`, and rare_test has only 7 `depth_imaging` positives, so 3 of the 7 have a copy in train. This happens because the builder deduplicates by paper_id and within-paper pHash. Different publications of the same work have different paper_ids. The datasheet line "cross-split: 0" is true for train/val/test but does not cover enrichment vs rare_test.

### D2 (check 2, caveat): train/test duplicates just above the threshold

At Hamming distance 6 there are 3 train-test pairs. I viewed 2 of them, and both are the same figure in two publications:

- `c79bc7d0-…_fig03` (train, LBEM thesis) vs `9532bd95-…_fig03` (test, LBEM article): the same ptychography workflow diagram. Both are labelled non-scientific.
- `d42f889b-…_fig05` (train, LNS) vs `3a3f7cf3-…_fig01` (test, LNS): the same STM image of Co adatoms with re-plotted XAS/XMCD panels. Both are labelled scientific, mixed and scanning_probe_microscopy.
- `3b8216f9-…_fig03` vs `724c7f07-…_fig02` (LBP, two theses): similar membrane schematics. Not viewed.

These do not violate the `<= 4` rule, but they are real leakage: theses and the articles they contain can land in different splits. Matching on normalised title across splits found nothing (the titles differ), so detecting these pairs would take a looser pHash threshold or a check on author overlap and caption similarity.

### D3 (check 1/2, caveat): a pilot paper duplicates a val paper

Pilot paper `e51d6f3c-…` and val paper `f9c6812c-…` have the same title, "Ultrathin liquid cells for microsecond time-resolved cryo-EM". Figure `e51d6f3c-…_fig04` (pilot) matches `f9c6812c-…_fig03` (val) at Hamming distance 2. The pilot was used to freeze the prompt, so one val figure was effectively seen while the prompt was being tuned. The impact is minor because the pilot is not training data.

### Other observations (not failures)

- "Split 70/15/15" holds for figures. For papers the shares are 61/19/19, because train papers have more figures.
- Opus rejected 17 of the 825 Haiku-positive train figures, yet only 14 became non-scientific in the final labels: adjudication kept 3 of them scientific. This is consistent with the datasheet.
- remote_sensing stayed at 11 (below 40) although 18 eligible pool figures went unused. All 18 are from CVLAB (15 papers), so the lab cap correctly blocked them. depth_imaging (2 unused, both CVLAB) is blocked the same way.

## Datasheet (check 7) detail

I recomputed every number in these places and found 0 mismatches:

- §3, the per-split table (5 rows × 6 columns).
- §4, the per-technique table (16 techniques plus "none of 16" and the total, × 5 columns).
- §5, val and test: confusion counts (val 180/6/12/368; test 185/2/12/366), kappa (val 0.929, test 0.945), and per-technique both / Haiku-only / Opus-only / F1, all from raw JSON.
- §6, train noise: 825 Haiku positives, all 825 checked, 17 rejected; 1,814 negatives, 90 checked, Opus calls 3 scientific (2 after adjudication); 1,724 unchecked negatives; extrapolation 38.3 (stated 38) and 57.5 (stated 57); Wilson interval 10.5 to 133.5 (stated 11 to 134); 87 adjudications; 16 changed (2 up, 14 down).
- §7, label-source table and human-review counts (all 0).
- §8, the enrichment table, including lab breakdowns; total 115 figures from 23 labs; the "below 40" and "below 15" lists.
- §2, prompt hash, 15 papers per lab and 38 labs, and the pilot (50 figures, kappa 1.000, 0 disagreements, recomputed from `work/pilot/labels`).

The "within-paper duplicates removed: 30" figure could not be checked independently, because the removed figures are not stored.

The Limitations section (§9) states every required item:

- human review is pending: yes
- sampling is lab-balanced: yes
- enrichment is keyword-biased: yes
- enriched techniques need a prior correction: yes
- train negatives were only spot-checked: yes
- test is to be evaluated once: yes

It also notes that the pilot was easy and that rare_test should not be used to estimate precision. It does **not** mention the D1 or D2 duplicate risk across versions of the same work.

## Check 8: blindness sample (40 random val/test figures)

The 9 identical quotes in the sample are all verbatim caption sentences, which is expected. The "visual:" descriptions are worded independently. In 03376, 03020, 02771 and 03339, for example, both describe the same panels in different words. Confidences differ in 33 of 40. Where the two labellers disagree (03314, 03510, 02970, 03639), they cite different evidence, which is what independent labelling looks like. I found nothing suggesting copying.

## Check 9: spot checks (15 images viewed)

Adjudicated val/test figures:

1. `71d86b4a-…_fig04` (LBEN). Final: scientific, mixed, fluorescence, optical, EM, SPM. Panel a is a white-light micrograph, b and c are PL maps, e is a KPFM map, and d, f, g are plots. Adding EM rests on the in-text "overlaid on SEM" mention (evidence rule 3). **Follows the rubric**; the EM flag is borderline.
2. `b1fdc6af-…_fig03` (FLEXLAB). Final: mixed, optical, natural. Panel a is a 1 mm-scale micrograph, b and e to i are camera photos of knots, and c is a model render. Panel d is a knotted vortex visualisation, not fluorescence. **Follows the rubric.**
3. `96f3d04f-…_fig14` (CVLAB). Final: mixed, natural. Oblique aerial camera frames with predicted and ground-truth masks shown alone (N5), so mixed. Natural rather than remote_sensing is correct because the views are not nadir. **Follows the rubric.**
4. `a6f98828-…_fig09` (EMSI). Final: mixed, natural. Photos of printed parts with cm and mm scale bars are the measured result (N4 contrast); the rest are plots. Haiku had called it negative. **Follows the rubric.**
5. `96f3d04f-…_fig07` (CVLAB). Final: mixed, remote_sensing. A nadir aerial "input patch" about 1/6 of the figure width sits inside an architecture diagram. **Follows the rubric (size-rule boundary case).**

Enrichment figures for the rarest techniques:

6. `6806af7f-…_fig02` (CVLAB, for remote_sensing). Final: mixed, fluorescence, optical, remote, astronomy. Brainbow/confocal, brightfield/fundus, aerial/satellite, H-alpha Sun, and a simulation panel. **Correct.**
7. `62ee1512-…_fig03` (LTS2, for astronomy). WMAP and NVSS observed sky maps. **Correct.**
8. `6ddbc534-…_fig01` (LTS4, for depth_imaging). Final: mixed, natural, depth. Kinect colour and depth frames in a pipeline diagram. **Correct.**
9. `52e0be03-…_fig07` (LIFMET, for signal_maps). Final: MRI, signal_maps. EEG microstate topographies with source maps on anatomical MRI. **Acceptable.** The microstate maps are cluster templates of measured EEG, and source localisation is computed, so this is a boundary case.
10. `782e09a8-…_fig01` (IVRL, for infrared_imaging). Visible, NIR and dehazed photos of a landscape. Natural and infrared. **Correct.**

Random train figures that Haiku called non-scientific (all `haiku_only`):

11. `92b9d0bd-…_fig14` (FLEXLAB): plots and simulated shell renders. Negative, **correct.**
12. `2430f9ce-…_fig07` (LAPD): pipeline with small stimulus-image thumbnails, plus scatter and box plots. Negative under the size rule, **correct.**
13. `a1bc983d-…_fig17` (LUMES): optical schematic. **Correct.**
14. `2ad2971d-…_fig118` (LWE): network schematic. **Correct.**
15. `b87e69cb-…_fig04` (LSENS): force-distance plot. **Correct.**

---

## Addendum: re-run after the near-duplicate fix (2026-12-16)

The builder added a cross-split near-duplicate filter (pHash Hamming distance <= 8) to `03_assemble.py` and regenerated every output. 11 figures were dropped (4 from train, 7 from the enrichment pool); they are listed in `dropped_near_duplicates.csv`. The verifier's script `experiments/dataset/verify/verify.py` was then re-run unchanged on the new files:

| Check | Result |
|---|---|
| 1 Leakage | PASS |
| 2 Near-duplicates | PASS: 0 pairs at distance <= 8 for every split pair, including enrichment vs rare_test |
| 3 Consistency | Flagged, by design: the script expects detection to match the 3,770-figure sample exactly, and 4 train figures were deliberately dropped (detection total 3,766). Every other sub-check is 0 mismatches. |
| 4 Label provenance | PASS |
| 5 Sampling | PASS |
| 6 Enrichment rules | PASS |
| 7 Datasheet numbers | PASS |

Checks 8 to 10 (blindness, image spot check, review tooling) were not repeated; the labels they cover did not change. Verdict after the fix: PASS WITH CAVEATS (see D2 and D3 above and the Limitations section of DATASHEET.md).
