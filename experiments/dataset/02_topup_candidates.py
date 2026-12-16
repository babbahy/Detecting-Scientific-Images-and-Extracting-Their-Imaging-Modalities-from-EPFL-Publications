import pandas as pd, json, re, os, random, math
from collections import defaultdict
random.seed(42)
m = pd.read_parquet('data/corpus_manifest.parquet')
unused = set(pd.read_parquet('datasets/work/unused_papers.parquet').paper_id)
fs = set(json.load(open('datasets/prompts/fewshot/papers.json'))['paper_ids'])
sp = json.load(open('datasets/splits.json'))
pilot = set(sp['pilot_paper_ids']); sample = pd.read_parquet('datasets/work/sample.parquet')
sample_p = set(sample.paper_id)
assert not (unused & pilot) and not (unused & sample_p)
pool = m[m.paper_id.isin(unused - fs)].copy()
pool['text'] = (pool.caption.fillna('') + ' ' + pool.in_text_mentions.apply(lambda x: ' '.join(x) if x is not None else '')).str.lower()
KW = {
 'remote_sensing': r"satellite|landsat|sentinel-?[12]\b|\baerial (image|photo|view|imag)|orthophoto|remote sens|\buav (image|imag|photo)|drone (image|imag|photo)|\bmodis\b|\bsar image|multispectral image|\bndvi\b",
 'astronomy': r"telescope|galax(y|ies)|nebula|\bhubble\b|sky survey|star field|\bjwst\b|james webb|\bsdss\b|\bastronom|supernova|exoplanet|\bcosmic microwave|\bstellar\b",
 'depth_imaging': r"depth (map|image|imag|estimation)|rgb-?d\b|time[- ]of[- ]flight|disparity map|lidar|point cloud|range image|depth sensor|\bkinect\b|stereo (image|pair|depth)|monocular depth",
 'infrared_imaging': r"infra-?red (image|imag|camera|thermograph|photo)|thermal (image|imag|camera|map)|thermograph|\bir (image|imag|camera|thermograph)|thermal infrared|\bflir\b|\bnir (image|imag)",
 'signal_maps': r"spectrogram|\beeg\b|electroencephal|seismic (section|profile|image|data)|scalogram|time-frequency (map|represent|image)|topograph(y|ic) map of|\bmeg\b|\becog\b|wavelet transform|\bmel[- ]spectro",
 'diffraction_patterns': r"diffraction pattern|\bsaed\b|selected[- ]area (electron )?diffraction|\bsaxs\b|\bwaxs\b|\bgiwaxs\b|\bgisaxs\b|\blaue\b|\brheed\b|\bleed\b|\bxrd pattern|diffractogram|electron diffraction|\bebsd pattern|kikuchi|\b2d (saxs|waxs|xrd)",
 'spectroscopic_imaging': r"raman (map|imag)|\bed[sx] (map|mapping|elemental)|\beels (map|spectrum image|imag)|hyperspectral|mass spectrometry imag|\bftir (imag|map)|spectral imag|elemental map|\btof-sims\b|\bmaldi\b.*imag|chemical imag|spectro-?microscop|\bstxm\b|\bsrs (imag|microscop)|\bcars (imag|microscop)",
 'gel_blot_imaging': r"western blot|sds-?page|immunoblot|agarose gel|gel electrophoresis|northern blot|southern blot|\bblots?\b|native page|coomassie|\bgel (image|imag)|loading control",
 'histology': r"histolog|\bh&e\b|h\s?&\s?e stain|hematoxylin|haematoxylin|eosin|immunohistochem|masson|stained section|tissue section|\bihc\b|paraffin|cryosection|immunofluorescence|toluidine|sirius red|alcian",
}
NEED = dict(remote_sensing=110, astronomy=110, depth_imaging=110, infrared_imaging=100, signal_maps=100, diffraction_patterns=100, spectroscopic_imaging=70, gel_blot_imaging=60, histology=60)
IMG = {'photograph','full_page_image','geographical_map','other','screenshot_from_computer'}
hits = {}
for t, rx in KW.items():
    c = re.compile(rx)
    hits[t] = pool[pool.text.apply(lambda s: bool(c.search(s)))].copy()
    print(t, len(hits[t]), hits[t].paper_id.nunique())
# Route B: unavailable (data/predictions only has is_scientific; modalities has 1220 keyword canonical labels, not per-technique probs)
sel = {}
for t in NEED:
    h = hits[t].copy()
    h['nkw'] = h.text.apply(lambda s: len(re.findall(KW[t], s)))
    h['cap_hit'] = h.caption.fillna('').str.lower().apply(lambda s: bool(re.search(KW[t], s)))
    h['rk'] = h.docling_label.isin(IMG).astype(int)*2 + h.cap_hit.astype(int)*1.5 + h.nkw.clip(upper=3)*0.2
    h['r'] = [random.random() for _ in range(len(h))]
    h = h.sort_values(['rk', 'r'], ascending=[False, True])
    n = NEED[t]
    labcap = max(1, math.ceil(n / 3))
    def pick(labcap):
        chosen, lab, pap = [], defaultdict(int), defaultdict(int)
        # keep ~25% of slots for chart-like: pass 1 ranks all; image-like first naturally but interleave
        img = h[h.docling_label.isin(IMG)]; ch = h[~h.docling_label.isin(IMG)]
        nch = int(n * 0.2)
        order = []
        for tier, lim in ((img, n - nch), (ch, nch), (img, n), (ch, n)):
            order += [(r, lim) for r in tier.itertuples()]
        for r, lim in order:
            if len(chosen) >= n: break
            if r.figure_id in {c.figure_id for c in chosen}: continue
            if lab[r.unit] >= labcap or pap[r.paper_id] >= 3: continue
            # tier limits
            if lim < n and len(chosen) >= lim and False: pass
            chosen.append(r); lab[r.unit] += 1; pap[r.paper_id] += 1
        return chosen
    # simpler tiering: image tier up to n-nch, then chart, then remaining
    chosen = pick(labcap)
    if len(chosen) < min(30, len(h)) or (len(chosen) < n and len(h) > len(chosen)):
        c2 = pick(n)
        if len(chosen) < 30: chosen = c2
    sel[t] = chosen
    print(t, 'selected', len(chosen))
rows = {}
for t, ch in sel.items():
    for r in ch:
        d = rows.setdefault(r.figure_id, dict(r._asdict()) | {'target_techniques': []})
        d['target_techniques'].append(t)
df = pd.DataFrame(rows.values())
if len(df) > 900:
    raise SystemExit('over cap %d' % len(df))
df['route'] = 'A'
# pools by paper
paper_techs = defaultdict(set)
for r in df.itertuples():
    for t in r.target_techniques: paper_techs[r.paper_id].add(t)
ppool = {}
for t in sorted(NEED, key=lambda t: NEED[t]):  # rarest first (by order of need small first)
    ps = sorted(p for p, ts in paper_techs.items() if t in ts)
    random.shuffle(ps)
    k = round(0.75 * len(ps))
    ntrain = sum(ppool.get(p) == 'topup_train' for p in ps)
    for p in ps:
        if p in ppool: continue
        if ntrain < k: ppool[p] = 'topup_train'; ntrain += 1
        else: ppool[p] = 'rare_test'
df['pool'] = df.paper_id.map(ppool)
df = df.sort_values(['paper_id', 'figure_id']).reset_index(drop=True)
df['topup_id'] = [f'{i:05d}' for i in range(len(df))]
out = df[['topup_id','figure_id','paper_id','unit','year','image_path','caption','in_text_mentions','docling_label','target_techniques','route','pool']].copy()
out['in_text_mentions'] = out.in_text_mentions.apply(lambda x: [str(i) for i in x] if x is not None else [])
# asserts
assert not (set(out.paper_id) & (sample_p | pilot | fs))
assert all(os.path.exists(p) for p in out.image_path)
assert out.groupby('paper_id').pool.nunique().max() == 1
assert out.figure_id.is_unique
os.makedirs('datasets/work/topup/tasks', exist_ok=True)
for f in os.listdir('datasets/work/topup/tasks'): os.remove('datasets/work/topup/tasks/' + f)
out.to_parquet('datasets/work/topup/candidates.parquet')
for r in out.itertuples():
    json.dump(dict(figure_id=r.figure_id, image_path=r.image_path, caption=r.caption if isinstance(r.caption, str) else '', in_text_mentions=list(r.in_text_mentions)),
              open(f'datasets/work/topup/tasks/{r.topup_id}.json', 'w'))
assert len(os.listdir('datasets/work/topup/tasks')) == len(out)
print('N', len(out))
for t in NEED:
    s = out[out.target_techniques.apply(lambda x: t in x)]
    print(t, len(s), s.pool.value_counts().to_dict(), 'labs', s.unit.nunique(), s.unit.value_counts().head(3).to_dict(), 'papers', s.paper_id.nunique())
