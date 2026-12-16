# Labelling judgement calls (prompt_r1)

One line each; section numbers refer to prompt_r1.md.

## Scope of "scientific"
- Acquired = 2D detector measurement of a real object; false colour, denoising, stitching, tomographic slices/MIPs and annotation overlays keep it acquired (S2).
- One legible acquired panel anywhere makes the whole figure scientific; tiny icon thumbnails inside diagrams do not count (>= ~1/6 figure width, or scale bar / own panel letter) (S2).
- Photos of lab equipment, setups, devices, chips, prototypes, robots, facilities are NOT scientific even though they are real photographs (N4, ex6).
- Camera photos whose content is the study's data (organisms, sample appearance, scenes/frames fed to an algorithm, field sites) ARE scientific -> natural_images (N4).
- Author headshots, journal covers, logos are negative.
- 3D surface/isosurface/mesh renders of reconstructed volumes (cryo-EM density maps, organ surfaces) are models, not images; 2D slices, projections, micrographs and 2D class averages are acquired (N7, ex5).
- Colour maps with non-spatial axes (energy, angle, frequency, time; e.g. ARPES) are plots, except 2D detector diffraction patterns and signal_maps (N1).
- Spectrograms / EEG topomaps / seismic sections of MEASURED signals are scientific (signal_maps) by the task definition; the same maps of simulated or statistical data are negative (N1).
- Anything captioned simulated/computed/modelled/rendered/synthetic is non-acquired, even if photorealistic (N2, evidence rule 6).
- Software screenshots are negative unless the main pane is a legible acquired image; window chrome alone does not make it mixed (N6).
- Data drawn on visible satellite/aerial imagery = remote_sensing; drawn maps and street-map basemaps = negative (N8).
- Segmentation masks shown alone (without the image) and image-derived plots are negative (N5).
- If the caption describes an image but the crop shows only plots, label from the crop: negative (evidence rule 4).

## Mixed figures
- is_mixed = true iff scientific AND at least one non-acquired panel/inset (plot, spectrum curve, table, schematic, render, equipment photo) (S2).
- Scale bars, arrows, colour bars, outlines, overlays, acquired zoom/diffraction insets do NOT make a figure mixed (S2, ex2).
- A small drawn orientation/anatomy sketch in its own tile counts as a non-acquired panel -> mixed (ex4).

## None of the 16
- Ultrasound, PET, SPECT, scintigraphy, photoacoustic, neutron radiography, LBIC/EL maps, EIT: scientific with all 16 flags false (S4, ex4).

## Technique boundaries
- Flags are independent: set every flag met by at least one acquired panel.
- Instrument named in caption/mentions beats visual appearance (AFM vs SEM) (ex3).
- Fluorescence vs optical: emitted-light/fluorophore -> fluorescence; brightfield/DIC/phase/polarised -> optical; merged channels -> both.
- Photoluminescence images of materials -> fluorescence_imaging; per-pixel spectral maps (PL spectral, Raman, EDX/EELS, CL, MSI) -> spectroscopic_imaging.
- OCT, endoscopy, fundus, holography/QPI, stereo microscope -> optical_imaging.
- Natural vs optical: no magnifying optics, macroscopic (cm-m) scale -> natural_images; microscope/micrograph/µm scale bar -> optical_imaging.
- Natural vs remote sensing: nadir earth-observation -> remote_sensing; forward-looking drone/vehicle frames -> natural_images.
- EBIC and EBSD maps -> electron_microscopy (acquired in an SEM).
- STEM-EDX/EELS maps -> electron_microscopy + spectroscopic_imaging.
- SAED/CBED/LEED/RHEED/2D XRD/GIWAXS detector images -> diffraction_patterns; real-space X-ray (radiography, CT, XRF maps, ptychography) -> xray_imaging.
- FFTs computed from HRTEM/AFM images add no flag (computed, not a recorded pattern).
- XRF elemental maps -> xray_imaging + spectroscopic_imaging; FTIR imaging -> infrared_imaging + spectroscopic_imaging; MRSI -> MRI + spectroscopic_imaging.
- Histology is a specimen flag: also set optical_imaging (chromogenic) or fluorescence_imaging (fluorescent stains).
- Gels/blots: gel_blot_imaging alone, never with natural/optical/fluorescence.
- Astronomy: add infrared_imaging / xray_imaging only when the band is stated.
- fMRI activation overlaid on anatomical MRI -> MRI; glass-brain/surface renders of statistics only -> negative.
- Optical profilometry height maps -> depth_imaging; AFM height maps -> scanning_probe_microscopy; model-predicted depth -> no depth flag.
- XPS/Raman/XRD spectrum curves are plots: no spectroscopic_imaging, no diffraction_patterns (ex1).
- Never set a flag only because of the paper's topic or lab (evidence rule 3, ex5).

## Few-shot selection
- 6 examples, all from datasets/work/unused_papers.parquet, chosen by viewing; paper_ids in fewshot/papers.json are excluded from all later data.
