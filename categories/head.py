"""Selection and scoring for the trained 16-category one-vs-rest head."""
from __future__ import annotations

import re

import numpy as np

CATEGORIES = (
    "fluorescence imaging", "optical imaging", "electron microscopy", "natural images",
    "x-ray imaging", "spectroscopic imaging", "scanning probe microscopy",
    "magnetic resonance imaging", "gel / blot imaging", "histology", "diffraction patterns",
    "infrared imaging", "signal maps (spectrogram / eeg / seismic)", "remote sensing",
    "astronomy", "depth imaging",
)


# Original D1 map B, applied to existing annotation strings during preparation.
ACRONYMS = {
    r"\bcryo-?em\b": "cryo electron microscopy", r"\bsem\b": "scanning electron microscopy",
    r"\btem\b": "transmission electron microscopy", r"\bstem\b": "scanning transmission electron microscopy",
    r"\bafm\b": "atomic force microscopy", r"\bstm\b": "scanning tunneling microscopy",
    r"\bsicm\b": "scanning ion conductance microscopy", r"\bkpfm\b": "kelvin probe force microscopy",
    r"\bfmri\b": "functional magnetic resonance imaging", r"\bmri\b": "magnetic resonance imaging",
    r"\bmrs\b": "magnetic resonance spectroscopy", r"\bct\b": "computed tomography",
    r"\bpet\b": "positron emission tomography", r"\boct\b": "optical coherence tomography",
    r"\bedx\b|\beds\b": "energy-dispersive x-ray spectroscopy", r"\bdic\b": "differential interference contrast",
    r"\bica\b": "invasive coronary angiography", r"\bvsd\b": "voltage-sensitive dye", r"\bpl\b": "photoluminescence",
    r"\bir\b": "infrared", r"\blidar\b": "lidar depth", r"\bh&e\b": "histology h&e",
    # Additional terms seen in the training set.
    r"\bsted\b": "stimulated emission depletion fluorescence microscopy",
    r"\bstorm\b": "stochastic optical reconstruction microscopy", r"\bpalm\b": "photoactivated localization microscopy",
    r"\bsmlm\b": "single-molecule localization microscopy", r"\bshg\b": "second harmonic generation",
    r"\bftir\b": "fourier transform infrared spectroscopic", r"\bmaldi\b": "maldi mass spectrometry",
    r"\beeg\b": "electroencephalography", r"\bxfel\b": "x-ray free electron laser",
    r"\bleed\b": "low-energy electron diffraction", r"\bsar\b": "synthetic aperture radar",
}

# (parent, regex on the expanded lowercase string)
PARENTS: list[tuple[str, str]] = [
    ("electron microscopy", r"electron micro|cryo.?electron|electron tomograph"),
    ("scanning probe microscopy", r"atomic force|scanning tunnel|scanning probe|ion conductance|kelvin probe|scanning near-field|"
                                  r"near-field scanning|piezoresponse"),
    ("fluorescence imaging", r"fluoresc|confocal|calcium imaging|voltage-sensitive|gfp|two-photon|light-sheet|"
                             r"widefield (?:imaging|functional|calcium)|wide-?field micro|super-resolution|-paint\b|dna-paint|"
                             r"localization micro|stimulated emission|stochastic optical|structured illumination|live-cell|"
                             r"single-particle tracking|single-molecule imaging|brainbow|immunostain"),
    ("optical imaging", r"optical micro|optical imag|optical image|bright-?field|light micro|white-light|differential interference|"
                        r"phase.contrast|side-view|profilometr|interferom|speckle|laser scanning micro|dark-?field|shadowgraph|"
                        r"second harmonic|holograph|phase imaging|time-lapse micro|high-speed (?:imaging|video|camera)|"
                        r"plate imaging|bacterial (?:spot|growth)|elispot|metallograph|melt pool|total internal reflection|"
                        r"optical diffraction tomograph|traction force|beam profil|plasmonic imaging|photocurrent micro|"
                        r"particle tracking strain"),
    ("histology", r"histolog|h&e|immunohisto|in situ hybrid"),
    ("gel / blot imaging", r"gel electro|\bblot|sds-page|electrophoretic mobility"),
    ("magnetic resonance imaging", r"magnetic resonance imag|\bmri\b|functional mri|\bbold\b|fat fraction|b1\+ map|"
                                   r"\bt1 map|\bt2\*? ?(?:map|-weighted|weighted)|mp2rage|diffusion tensor|snr map"),
    ("magnetic resonance spectroscopy", r"magnetic resonance spectro"),
    ("x-ray imaging", r"x-ray|ptychograph|radiograph|angiograph|computed tomography"),
    ("diffraction patterns", r"diffraction|diffractive"),
    ("ultrasound / acoustic imaging", r"ultrasound|sonograph|echograph|acoustic imaging|photoacoustic"),
    ("optical coherence tomography", r"optical coherence"),
    ("positron emission tomography", r"positron"),
    ("natural images", r"natural image|photograph|video frame|street|scene|person|animal|object photo|\bface|people|"
                       r"plant|nature|behaviou?ral (?:video|imaging)|video tracking|360-degree|pose estimation|"
                       r"semantic segmentation|superpixel|handwritten|scanned text|adversarial"),
    ("light field imaging", r"light field|epipolar"),
    ("infrared imaging", r"infrared|thermal|mid-ir"),
    ("spectroscopic imaging", r"photoluminescence|reflectance|energy-dispersive|raman|hyperspectral|spectroscop|"
                              r"spectral imag|spectroscopic|mass spectromet|luminescence imaging"),
    ("signal maps (spectrogram / eeg / seismic)", r"spectrogram|electroencephalograph|eeg topograph|seismic|delay-doppler|"
                                                 r"audio signal|acoustic monitoring"),
    ("remote sensing", r"remote sens|satellite|aerial|bathymetr|synthetic aperture radar"),
    ("astronomy", r"astronom|telescope"),
    ("depth imaging", r"depth|lidar|range imag"),
    ("flow visualization", r"flow visual|streak|particle image veloc|dye-based flow"),
]
_COMPILED = [(n, re.compile(p)) for n, p in PARENTS]
# parent -> regex that vetoes it (avoid double-counting one modality under two parents)
EXCLUDE = {
    "spectroscopic imaging": re.compile(r"magnetic resonance spectro"),
    "x-ray imaging": re.compile(r"energy-dispersive|diffraction|electron laser"),  # XRD / XFEL diffraction -> diffraction
    "optical imaging": re.compile(r"confocal|fluoresc"),
    "diffraction patterns": re.compile(r"diffraction tomograph"),
    "infrared imaging": re.compile(r"fourier transform infrared"),  # FTIR imaging -> spectroscopic
    "fluorescence imaging": re.compile(r"x-ray fluoresc"),
}
OTHER = "other"


def expand(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s).lower().strip().replace("_", " "))
    for pat, rep in ACRONYMS.items():
        s = re.sub(pat, rep, s)
    return s.replace("bright field", "bright-field").replace("brightfield", "bright-field")


def parents_of(mod: str) -> set[str]:
    s = expand(mod)
    out = {n for n, rx in _COMPILED if not (n in EXCLUDE and EXCLUDE[n].search(s)) and rx.search(s)}
    return out or {OTHER}


def parent_set(mods, drop_other: bool = False) -> set[str]:
    out: set[str] = set()
    for m in (mods if mods is not None else []):
        out |= parents_of(str(m))
    if drop_other:
        out.discard(OTHER)
    return out


def select(probabilities, vocabulary, threshold):
    """Emit the highest-scoring category and any other category above the fitted cutoff."""
    scores = np.asarray(probabilities)
    if scores.ndim != 2 or scores.shape[1] != len(vocabulary) or not np.isfinite(scores).all():
        raise ValueError("Invalid category scores")
    for row in scores:
        ranked = np.argsort(-row, kind="stable")
        yield [(vocabulary[i], float(row[i])) for rank, i in enumerate(ranked)
               if rank == 0 or row[i] >= threshold]


class CategoryHead:
    def __init__(self, artifact):
        self.scaler = artifact.sc
        self.models = artifact.models
        self.vocabulary = tuple(artifact.vocab)
        self.threshold = float(artifact.tau)
        if self.vocabulary != CATEGORIES or len(self.models) != len(CATEGORIES):
            raise ValueError(f"Unexpected fitted category vocabulary: {self.vocabulary}")

    def probabilities(self, features):
        scaled = self.scaler.transform(features)
        return np.column_stack([model.predict_proba(scaled)[:, 1] if model is not None else np.zeros(len(features))
                                for model in self.models])

    def predict(self, features):
        return select(self.probabilities(features), self.vocabulary, self.threshold)
