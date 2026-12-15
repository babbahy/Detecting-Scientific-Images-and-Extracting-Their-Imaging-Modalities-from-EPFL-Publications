"""Selection and scoring for the trained 16-category one-vs-rest head."""
from __future__ import annotations

import re

import numpy as np

UNKNOWN = "Unknown"
CATEGORIES = (
    "fluorescence imaging", "optical imaging", "electron microscopy", "natural images",
    "x-ray imaging", "spectroscopic imaging", "scanning probe microscopy",
    "magnetic resonance imaging", "gel / blot imaging", "histology", "diffraction patterns",
    "infrared imaging", "signal maps (spectrogram / eeg / seismic)", "remote sensing",
    "astronomy", "depth imaging",
)


# Map each annotation separately. The probe can be either electrons or X-rays in ptychography.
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
    ("electron microscopy", r"electron micro|cryo.?electron|electron tomograph|electron ptychograph"),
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
    ("x-ray imaging", r"x-ray|radiograph|angiograph|computed tomography"),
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
    "optical imaging": re.compile(r"confocal|fluoresc|x-ray"),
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
    if mod in CATEGORIES:
        return {mod}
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


def targets(modalities):
    """Project free-text annotations onto the outputs supported by the fitted head."""
    return parent_set(modalities) & set(CATEGORIES)


def select(probabilities, vocabulary, threshold):
    """Abstain when no class clears the fitted cutoff. Unknown has no fitted score."""
    scores = np.asarray(probabilities)
    if scores.ndim != 2 or scores.shape[1] != len(vocabulary) or not np.isfinite(scores).all():
        raise ValueError("Invalid category scores")
    thresholds = np.broadcast_to(threshold, (len(scores),))
    if not np.all((thresholds > 0) & (thresholds <= 1)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected probabilities and a cutoff in (0, 1].")
    for row, cutoff in zip(scores, thresholds, strict=True):
        ranked = np.argsort(-row, kind="stable")
        yield [(vocabulary[i], float(row[i])) for i in ranked if row[i] >= cutoff] or [(UNKNOWN, None)]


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


# Use specific acquisition terms in captions. Bare SEM (standard error of
# the mean), isolated 'contrast' and generic 'imaging' are too ambiguous.
_CAPTION_PATTERNS = {
    "fluorescence imaging": r"fluorescen\w*|confocal|gfp|dapi|tirf|d?storm microscopy|dna.paint|light.sheet|two.photon|flim",
    "optical imaging": r"bright[ -]?field|phase.contrast|optical micro\w*|light microscopy|dic (?:images?|microscopy)|high.speed (?:video|imaging)|second harmonic (?:generation|imaging)",
    "electron microscopy": r"(?:cryo[ -]?)?(?:electron micro\w*|electron tomograph\w*|em maps?|em reconstruction\w*)|cryo[ -]?em|(?:hr|cryo[ -]?)?tem|(?:sem|stem) (?:micrographs?|images?)|haadf",
    "natural images": r"camera (?:frames?|images?)|video frames?|photographs? of (?:the )?(?:animal|person|bird|scene)\w*",
    "x-ray imaging": r"x.ray (?:tomogr\w*|images?|imaging|micro\w*|radiogr\w*)|micro[ -]?ct|computed tomography|xrf maps?",
    "spectroscopic imaging": r"(?:raman|edx|edxs|eels|spectral|hyperspectral|photoluminescence) (?:maps?|mapping|imag\w*)",
    "scanning probe microscopy": r"afm|atomic force microscop\w*|scanning tunneling microscop\w*|sicm|stm (?:images?|topograph\w*)",
    "magnetic resonance imaging": r"f?mri|magnetic resonance imag\w*|t[12].?(?:weighted|maps?|mapping)|pdff maps?",
    "gel / blot imaging": r"(?:western|northern|southern) blot\w*|immunoblot\w*|gel electrophoresis|sds.page",
    "histology": r"histolog\w*|h\s?&\s?e|hematoxylin|immunohistochem\w*|in situ hybridization",
    "diffraction patterns": r"diffraction (?:patterns?|images?)|saed|pacbed",
    "infrared imaging": r"(?:infrared|thermal|ir) (?:images?|imaging|camera)|thermograph\w*",
    "signal maps (spectrogram / eeg / seismic)": r"spectrograms?|eeg topograph\w*|seismic (?:images?|maps?|sections?)",
    "remote sensing": r"satellite (?:images?|imagery)|landsat|sentinel.2|remote sensing|aerial (?:images?|photographs?)",
    "astronomy": r"galax(?:y|ies)|telescope|astronomical|hubble|jwst",
    "depth imaging": r"depth (?:maps?|imaging|images?)|lidar|range images?",
}
_CUES = [re.compile(r"\b(?:" + _CAPTION_PATTERNS[name] + r")\b", re.I) for name in CATEGORIES]


def caption_evidence(captions):
    return np.array([[bool(pattern.search(text)) for pattern in _CUES] for text in captions])
