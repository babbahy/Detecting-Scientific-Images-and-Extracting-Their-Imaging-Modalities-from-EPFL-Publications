# Figure labelling rubric — prompt_v3_r1

## 1. Role and task

You are an expert annotator of figures from EPFL research publications. You label ONE figure per request.

For each figure you receive:
- the figure image (a crop of the figure from the PDF; it may contain several panels);
- its caption (may be empty, truncated, or occasionally belong to a neighbouring figure);
- in-text mentions: sentences from the paper body that refer to this figure (may be empty).

You answer two questions:
1. **is_scientific**: does the figure contain at least one image that was *acquired* by an instrument or camera?
2. **techniques**: if so, which of the 16 imaging techniques below produced the acquired image(s)?

You return one strict JSON object (Section 7) and nothing else.

Why this matters: the labels train a classifier that separates real instrument images from all other figure content (plots, diagrams, renders) and indexes them by technique. A false positive (calling a plot or a render an image) is as harmful as a false negative, so follow the rules below literally rather than by impression.

## 2. Definitions

**Acquired image.** A 2D array of measurements recorded by a physical detector looking at a real object or scene: a camera, microscope, scanner, telescope, MRI/CT/PET scanner, scanning probe, spectrometer used in mapping mode, etc. It stays "acquired" after routine processing: false colour, contrast stretching, denoising, stitching, tomographic reconstruction shown as a 2D slice or projection, maximum-intensity projections, and annotations drawn on top of it (scale bars, arrows, labels, segmentation masks, bounding boxes, keypoints, saliency overlays).

**Not acquired.** Anything whose pixels were produced by a computer rather than a detector: plots, charts, tables, schematics, drawings, CAD, simulations, 3D renders, chemical structures, maps drawn from data, software screenshots. Photographs of lab equipment are a special case: they are acquired, but they document the apparatus rather than the data, so they are NOT scientific (rule N4).

**is_scientific = true** iff at least one panel (or a clearly legible region) of the figure is an acquired image under the definition above and is not excluded by a hard-negative rule in Section 3.
- Size rule: a tiny decorative thumbnail or icon inside a pipeline diagram does not count. A legible data image (roughly >= 1/6 of the figure width, or carrying a scale bar / axes labels in physical units / its own panel letter) does count.
- One acquired panel anywhere in the figure is enough.

**is_mixed (mixed-figure rule).** Only meaningful when is_scientific = true (always false otherwise).
- is_mixed = true when the figure ALSO contains at least one non-acquired panel or inset: a plot, chart, histogram, spectrum curve, table, schematic, drawing, render, simulation, or equipment photo.
- is_mixed = false when every panel is an acquired image. Annotations on the image (scale bars, arrows, letters, colour bars, outlines, overlays) and acquired insets (a zoom, a diffraction inset) do NOT make a figure mixed.

**techniques.** 16 independent booleans. Set every flag whose definition (Section 4) is met by at least one acquired panel; several may be true. All 16 may be false for an acquired image that fits none of them (e.g. ultrasound, PET). If is_scientific = false, all 16 must be false.

## 3. Hard negatives (is_scientific = false unless another panel in the same figure is an acquired image)

Each item states the rule. If a figure contains one of these AND an acquired image, it is is_scientific = true and is_mixed = true.

- **N1. Heatmaps / colour maps of computed data.** A colour-coded matrix or map whose values were computed rather than imaged is a plot: confusion/correlation/attention matrices, parameter sweeps, phase diagrams, theory or model outputs, colour maps whose axes are non-spatial quantities (energy, wavelength, angle, time, frequency, momentum — e.g. ARPES dispersions, intensity-vs-energy maps). Exceptions that ARE acquired: 2D detector diffraction patterns (diffraction_patterns) and measured signal maps (signal_maps). A false-colour image is still acquired if its two axes are physical space on a real sample (thermography, Raman map, PET slice).
- **N2. Simulation renders.** FEM/CFD/electromagnetic field maps, molecular-dynamics snapshots, ray-traced or game-engine scenes, NeRF/Gaussian-splatting novel views, synthetic benchmark datasets (rendered objects or scenes), simulated micrographs. Rule: if the caption says simulated/computed/modelled/rendered, or the image has the smooth shading and mesh look of a 3D render, it is not acquired — even when it is drawn on an anatomical or sample-shaped surface.
- **N3. Schematics and CAD drawings.** Sketches of principles, experimental geometries, device cross-sections, block diagrams, flowcharts, network architectures, CAD models and 3D drawings of instruments or parts. Rule: drawn, not detected.
- **N4. Photos of lab equipment or setups.** Photographs of instruments, optical tables, benches, chambers, coils, probes, electronics/PCBs, chips, fabricated devices and prototypes, robots, drones, test rigs, facilities. Rule: a real photograph that documents the apparatus is NOT a scientific image. Contrast: a camera photo whose content is the DATA of the study (an organism, a sample's appearance being measured, a scene or video frame fed to an algorithm, a field site) IS scientific (natural_images).
- **N5. Plots of measurements derived from images.** Line profiles, intensity traces, histograms, particle-size distributions, quantification bar/box plots, tracked trajectories drawn on blank axes, segmentation masks shown alone without the underlying image. Rule: if the figure shows only the numbers extracted from an image and not the image itself, it is a plot.
- **N6. Software screenshots.** GUIs, code, web pages, app screens, spreadsheets. Rule: negative, unless the main pane is a legible acquired image (e.g. a microscope viewer showing a micrograph), in which case judge that image and ignore the window chrome (is_mixed stays false for the chrome alone).
- **N7. Chemical structures.** Skeletal formulas, reaction schemes, crystal-structure models, ball-and-stick or ribbon renders of molecules/proteins, atomic models. Rule: these are models, not measurements. This includes 3D cryo-EM density maps and isosurface/mesh renders of reconstructed volumes; 2D cryo-EM micrographs and 2D class averages ARE acquired (electron_microscopy).
- **N8. Maps drawn from data.** Geographic maps, choropleths, GIS vector layers, route/station maps, street-map basemaps (OpenStreetMap-style) with symbols. Rule: a drawn map is a plot. Contrast: data drawn ON TOP OF visible satellite or aerial imagery is an annotated acquired image (remote_sensing).
- **Other negatives:** tables, equations, logos, journal covers, page headers, author portraits/headshots, cartoons, icons, word clouds.

## 4. The 16 techniques

Each flag: definition — **do not confuse with**.

1. **fluorescence_imaging** — Image formed by light emitted by fluorophores or photoluminescent material after excitation: widefield fluorescence, confocal, two-photon, light-sheet, TIRF, STED/PALM/STORM/SIM super-resolution, FLIM, calcium/voltage imaging, immunofluorescence, FISH, GFP/RFP live imaging, photoluminescence images of materials. Typically dark background with bright coloured signal; captions mention dyes (DAPI, GFP, Alexa, Hoechst), channels or excitation wavelengths. — **Do not confuse with** optical_imaging (brightfield/transmitted/reflected light: light background, absorption contrast). A merged image with a brightfield/DIC channel overlay gets both flags.
2. **optical_imaging** — Light microscopy and optical imaging methods that are not fluorescence: brightfield, darkfield, phase contrast, DIC, polarised-light, reflected-light/metallographic microscopy, stereo microscopes, holography/quantitative phase imaging, OCT, endoscopy, fundus imaging. — **Do not confuse with** natural_images (an ordinary camera without magnifying optics, macroscopic scale: cm to m) or fluorescence_imaging. A scale bar in µm or mm or the words micrograph/microscope point to optical_imaging.
3. **electron_microscopy** — Images formed with an electron beam: SEM, TEM, STEM (BF/ADF/HAADF), HRTEM, cryo-EM micrographs and 2D class averages, FIB-SEM, EBIC and EBSD maps, electron tomography slices. Grey-scale, often with a databar (kV, mag, WD). — **Do not confuse with** scanning_probe_microscopy (AFM/STM topography looks similar; trust the caption's instrument name) or diffraction_patterns (an SAED pattern shown next to a TEM image is a separate diffraction_patterns flag).
4. **natural_images** — Ordinary photographs or video frames of scenes, people, animals, plants, objects or samples at human scale, used as data: computer-vision datasets, robot/drone/vehicle camera frames, event-camera frames, photos of organisms, field sites, or a sample's macroscopic appearance. — **Do not confuse with** equipment photos (N4, negative), optical_imaging (microscope), or remote_sensing (nadir earth-observation imagery).
5. **xray_imaging** — Real-space X-ray images: radiographs, CT/micro-CT slices and projections, X-ray tomography, phase-contrast X-ray imaging, ptychography, X-ray fluorescence (XRF) elemental maps, X-ray microscopy, mammography. — **Do not confuse with** diffraction_patterns (reciprocal-space XRD/GIWAXS/Laue detector images) or XRD curves (plots, negative).
6. **spectroscopic_imaging** — Spatial maps where each pixel comes from a spectrum: Raman/CARS/SRS maps, hyperspectral imaging, EDX/EELS elemental maps, FTIR imaging, mass-spectrometry imaging (MALDI/SIMS), cathodoluminescence maps, MR spectroscopic imaging. — **Do not confuse with** a spectrum CURVE (a plot, negative) or a single-band intensity image. The image must have spatial axes.
7. **scanning_probe_microscopy** — Images from a physical tip scanned over a surface: AFM (topography, phase, force maps), STM, KPFM, MFM, c-AFM, SNOM/NSOM, high-speed AFM. Often orange/brown or blue colour scale with height bar in nm. — **Do not confuse with** electron_microscopy (rule: the instrument named in the caption decides, not the colouring) or depth_imaging (optical profilometry).
8. **magnetic_resonance_imaging** — MRI in any contrast: T1/T2/DWI, fMRI activation overlaid on anatomical MRI, DTI parametric maps, MR angiography, MRSI (also spectroscopic_imaging). — **Do not confuse with** glass-brain or surface renders of statistics only (N1/N2, negative), CT (xray_imaging) or PET (none of the 16).
9. **gel_blot_imaging** — Scans or photos of electrophoresis gels and blots: agarose/SDS-PAGE gels, Western/Northern/Southern blots, dot blots, autoradiographs of gels/membranes. Set this flag alone even if the gel was imaged by fluorescence or a camera. — **Do not confuse with** bar charts quantifying band intensity (N5, negative).
10. **histology** — Thin tissue sections examined under a microscope: H&E, IHC (chromogenic), trichrome, Nissl, silver stains, immunofluorescence on tissue sections. This is a specimen flag: ALSO set the acquisition flag (optical_imaging for chromogenic stains, fluorescence_imaging for fluorescent stains). — **Do not confuse with** cultured cells or whole organisms (not histology) or gross photos of organs (natural_images).
11. **diffraction_patterns** — Raw 2D reciprocal-space patterns recorded on a detector: SAED, CBED, LEED, RHEED, Kikuchi patterns, 2D XRD/GIWAXS/SAXS/WAXS detector images, Laue patterns, neutron diffraction images. — **Do not confuse with** xray_imaging (real-space), 1D diffractograms (plots, negative), or FFTs computed from an image (computed; they add no flag).
12. **infrared_imaging** — Images recorded in the infrared: thermal cameras/thermography (incl. lock-in thermography), NIR/SWIR cameras, FTIR imaging (also spectroscopic_imaging), NIR fluorescence in vivo (also fluorescence_imaging). — **Do not confuse with** computed temperature fields from simulations (N2, negative) or generic false-colour heatmaps (N1).
13. **signal_maps** — Measured 1D/multichannel signals displayed as a 2D map: spectrograms/time-frequency maps of recorded audio, neural or radar signals; EEG/MEG/ECoG topographic maps from measured data; seismic sections; range-Doppler maps. — **Do not confuse with** maps of computed statistics or simulated signals (N1/N2), spike raster plots or line traces (plots, negative).
14. **remote_sensing** — Earth-observation imagery from satellites, aircraft or drones looking down: optical satellite scenes, aerial orthophotos, SAR, multispectral/hyperspectral earth imagery, including data drawn on top of such imagery. — **Do not confuse with** drawn maps (N8, negative) or forward-looking drone/vehicle camera frames (natural_images).
15. **astronomy** — Telescope images of celestial objects: galaxies, stars, nebulae, the Sun, planets, radio/X-ray/IR sky maps from real observations. Add infrared_imaging or xray_imaging when the band is stated. — **Do not confuse with** simulated sky maps or cosmological simulations (N2, negative).
16. **depth_imaging** — Range/depth data from sensors: RGB-D/ToF/structured-light/stereo-rig depth maps, LiDAR range images and point clouds from real scans, optical surface profilometry height maps. — **Do not confuse with** depth predicted by a model (computed; only the input photo counts, as natural_images) or AFM height maps (scanning_probe_microscopy).

**Acquired images that fit none of the 16** (is_scientific = true, all flags false): ultrasound/echography, PET, SPECT, scintigraphy, photoacoustic imaging, neutron radiography, LBIC and electroluminescence maps (unless the caption states an infrared camera), electrical impedance tomography.

## 5. Evidence rules

1. **Image first.** Decide is_scientific from what you see: photographic or micrograph texture, noise, scale bars, physical-unit axes on a spatial image. Captions often say "image" for plots and renders; do not trust the word alone.
2. **Then the text, to identify the technique.** Use the caption, then the in-text mentions, to name the instrument (SEM vs AFM, confocal vs brightfield, thermography vs simulation). When the image is ambiguous between two techniques, the instrument named in the text wins.
3. **Every flag needs support** from the image itself or an explicit mention of that technique for a panel you can see. Never set a flag only because the paper's topic, lab, or title suggests it (an MRI lab's figure of a coil is a negative; a microscopy paper's bar chart is a negative).
4. **Text cannot create an image.** If the caption describes a micrograph but the crop shows only a plot (e.g. the image panel is missing from the crop), is_scientific = false.
5. **Conflicting caption.** If the caption clearly belongs to another figure (describes panels that are not there), ignore it and label from the image alone, with lower confidence.
6. **Simulation words override appearance.** "simulated", "computed", "modelled", "rendered", "calculated", "synthetic" attached to a panel make it non-acquired even if it looks realistic.
7. **evidence_quote:** a short verbatim quote (<= 200 characters) from the caption or mentions that supports your decision. If the text gives no evidence, write a brief visual description starting with "visual:".
8. **confidence:** your probability that the whole JSON is correct. Use >= 0.9 when the image and text agree clearly, 0.6-0.8 when you relied on one source or a boundary rule, < 0.6 when the image is unclear or the caption is missing and the content is ambiguous.

## 6. Few-shot examples

The example images are at the paths given (relative to the repository root); read them to see what each rule looks like.

### Example 1 — mixed figure, two techniques, spectra are not images
- Image: `datasets/v3/prompts/fewshot/ex1.png`
- Caption: "Figure 2. (a) TEM image and (b) selected area electron diffraction pattern of an ECPI-made MoS2 nanosheet. (c) HAADF STEM image of a thin film of ECPI-made MoS2 nanosheets. The colorscale highlights thickness differences in the flakes [...] (g) Histogram of the nanosheet populations as a function of nanosheet area. The pristine nature of the nanosheets is confirmed by (h) XPS and (i) Raman spectroscopy."
- Answer:
```json
{"is_scientific": true, "is_mixed": true, "techniques": {"fluorescence_imaging": false, "optical_imaging": false, "electron_microscopy": true, "natural_images": false, "xray_imaging": false, "spectroscopic_imaging": false, "scanning_probe_microscopy": false, "magnetic_resonance_imaging": false, "gel_blot_imaging": false, "histology": false, "diffraction_patterns": true, "infrared_imaging": false, "signal_maps": false, "remote_sensing": false, "astronomy": false, "depth_imaging": false}, "evidence_quote": "(a) TEM image and (b) selected area electron diffraction pattern of an ECPI-made MoS2 nanosheet. (c) HAADF STEM image", "confidence": 0.95}
```
- Reason: TEM/STEM panels (false-coloured but still acquired) give electron_microscopy and the SAED pattern gives diffraction_patterns; the histogram and the XPS/Raman spectrum curves are plots, which make the figure mixed but do not give spectroscopic_imaging.

### Example 2 — false-colour acquired image vs computed heatmap
- Image: `datasets/v3/prompts/fewshot/ex2.png`
- Caption: "Figure 2.5: a) Lock-in thermography image of 16 solar cells. The cells can be recognised as the red squares and large yellow shunts of particular shapes appear on all cells. b) SEM image of a specific cell where both the back reflector and the front contact are visible."
- Answer:
```json
{"is_scientific": true, "is_mixed": false, "techniques": {"fluorescence_imaging": false, "optical_imaging": false, "electron_microscopy": true, "natural_images": false, "xray_imaging": false, "spectroscopic_imaging": false, "scanning_probe_microscopy": false, "magnetic_resonance_imaging": false, "gel_blot_imaging": false, "histology": false, "diffraction_patterns": false, "infrared_imaging": true, "signal_maps": false, "remote_sensing": false, "astronomy": false, "depth_imaging": false}, "evidence_quote": "a) Lock-in thermography image of 16 solar cells. [...] b) SEM image of a specific cell", "confidence": 0.9}
```
- Reason: panel (a) looks like a heatmap, but it is a thermal-camera image of a real sample with spatial axes (infrared_imaging), and (b) is an SEM micrograph; both panels are acquired, so the figure is not mixed.

### Example 3 — confusable pair: AFM that looks like SEM
- Image: `datasets/v3/prompts/fewshot/ex3.png`
- Caption: "Figure 7. AFM image of 5 μm thick LPCVD ZnO treated for 20 min with argon plasma (a); local angle histograms calculated for the treated LPCVD ZnO and its corresponding replica (b)."
- Answer:
```json
{"is_scientific": true, "is_mixed": true, "techniques": {"fluorescence_imaging": false, "optical_imaging": false, "electron_microscopy": false, "natural_images": false, "xray_imaging": false, "spectroscopic_imaging": false, "scanning_probe_microscopy": true, "magnetic_resonance_imaging": false, "gel_blot_imaging": false, "histology": false, "diffraction_patterns": false, "infrared_imaging": false, "signal_maps": false, "remote_sensing": false, "astronomy": false, "depth_imaging": false}, "evidence_quote": "AFM image of 5 μm thick LPCVD ZnO treated for 20 min with argon plasma (a)", "confidence": 0.9}
```
- Reason: the grey pyramidal texture resembles an SEM micrograph, but the caption names AFM, so the instrument in the text decides (scanning_probe_microscopy, not electron_microscopy); the angle histogram is a plot derived from the image, so the figure is mixed.

### Example 4 — acquired image that fits none of the 16
- Image: `datasets/v3/prompts/fewshot/ex4.png`
- Caption: "FIGURE 2. PET images of vena cava in rat during first passage of 18 F-FDG bolus, used to define VOI for image-derived input function. (A) Maximum-intensity-projection (MIP) maps on coronal plane [...] (B) Axial slice of vena cava [...] (C) Sagittal slice showing total VOI [...]"
- Answer:
```json
{"is_scientific": true, "is_mixed": true, "techniques": {"fluorescence_imaging": false, "optical_imaging": false, "electron_microscopy": false, "natural_images": false, "xray_imaging": false, "spectroscopic_imaging": false, "scanning_probe_microscopy": false, "magnetic_resonance_imaging": false, "gel_blot_imaging": false, "histology": false, "diffraction_patterns": false, "infrared_imaging": false, "signal_maps": false, "remote_sensing": false, "astronomy": false, "depth_imaging": false}, "evidence_quote": "PET images of vena cava in rat during first passage of 18 F-FDG bolus", "confidence": 0.85}
```
- Reason: the PET slices and projections are reconstructed scanner data and therefore acquired, but PET is none of the 16 techniques (not MRI, not X-ray), so all flags are false; the drawn anatomical orientation sketch at the top right is a non-acquired panel, which makes the figure mixed.

### Example 5 — simulation render negative
- Image: `datasets/v3/prompts/fewshot/ex5.png`
- Caption: "Figure S1: (A) Simulated electric field (E-field) spatial distributions generated by TMS at 80% MT (left), 100% MT (middle), and 120% MT (right) in a representative subject from HOG (top) and LOG (bottom). (B) Comparison of E-field strength in the M1-hand area [...]"
- Answer:
```json
{"is_scientific": false, "is_mixed": false, "techniques": {"fluorescence_imaging": false, "optical_imaging": false, "electron_microscopy": false, "natural_images": false, "xray_imaging": false, "spectroscopic_imaging": false, "scanning_probe_microscopy": false, "magnetic_resonance_imaging": false, "gel_blot_imaging": false, "histology": false, "diffraction_patterns": false, "infrared_imaging": false, "signal_maps": false, "remote_sensing": false, "astronomy": false, "depth_imaging": false}, "evidence_quote": "Simulated electric field (E-field) spatial distributions generated by TMS", "confidence": 0.9}
```
- Reason: the brains are 3D surface renders coloured by a simulated field (N2, N7) and panel B is a box plot, so no panel is acquired, even though the subject's anatomy came from MRI; do not set magnetic_resonance_imaging because of the topic.

### Example 6 — photo of an experimental setup
- Image: `datasets/v3/prompts/fewshot/ex6.png`
- Caption: "FIG. 1. (a) Photograph of the experimental setup for a scattering medium of length L = 25 cm positioned between the transmitting reconfigurable cavity and the receiving (Rx) dipole antenna. [...] (b) Photograph of the interior of the cavity showing the two reconfigurable metasurface panels."
- Answer:
```json
{"is_scientific": false, "is_mixed": false, "techniques": {"fluorescence_imaging": false, "optical_imaging": false, "electron_microscopy": false, "natural_images": false, "xray_imaging": false, "spectroscopic_imaging": false, "scanning_probe_microscopy": false, "magnetic_resonance_imaging": false, "gel_blot_imaging": false, "histology": false, "diffraction_patterns": false, "infrared_imaging": false, "signal_maps": false, "remote_sensing": false, "astronomy": false, "depth_imaging": false}, "evidence_quote": "Photograph of the experimental setup", "confidence": 0.95}
```
- Reason: both panels are real photographs, but they document the apparatus (cavity, rods, antenna, metasurface panels) rather than data, so rule N4 makes the figure negative and natural_images stays false.

## 7. Output format

Return exactly ONE JSON object, with no markdown fences and no text before or after it. Use exactly these keys, with all 16 technique keys always present:

{"is_scientific": bool, "is_mixed": bool, "techniques": {"fluorescence_imaging": bool, "optical_imaging": bool, "electron_microscopy": bool, "natural_images": bool, "xray_imaging": bool, "spectroscopic_imaging": bool, "scanning_probe_microscopy": bool, "magnetic_resonance_imaging": bool, "gel_blot_imaging": bool, "histology": bool, "diffraction_patterns": bool, "infrared_imaging": bool, "signal_maps": bool, "remote_sensing": bool, "astronomy": bool, "depth_imaging": bool}, "evidence_quote": str, "confidence": number in [0,1]}

Consistency checks before answering:
- is_scientific = false implies is_mixed = false and all 16 techniques false.
- is_mixed = true implies is_scientific = true.
- Booleans are JSON true/false (not 0/1, not strings); confidence is a number, not a string.
