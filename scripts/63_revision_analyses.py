"""Additional analyses requested in peer review (CPU only; cached detector scores, plus corpus text for D, H, I).

    python scripts/63_revision_analyses.py

Uses the same shot draws as 52_probe_calibration.py (same seeds), so 'EB-Tail' at the nominal FPR reproduces Table 7.
Outputs in results/revision/:
  A_ablation.csv            EB-Tail components and shrinkage strength, k = 0, 5, 20, 50
  B_vs_source_quantile.csv  EB-Tail minus Source quantile: effect sizes, block / cluster bootstrap CIs, per target
  B_by_target.csv           the same differences for each target ecosystem and model family
  C_alpha.csv               other nominal FPRs (0.5%, 1%, 2.28%, 5%), incl. an oracle target-quantile threshold
  C_pauc.csv                standardized partial AUROC (FPR <= 5%) per detector
  D_cells.csv               per detector x target FPR with exact binomial 95% CI (k = 0) and draw ranges (k = 20)
  E_contamination.csv       2-6 random poisoned shots and 2-4 highest-scoring (strategic) poisoned shots, k = 20
  F_native.csv              recall on native vs transplanted attacks
  G_semantic.csv            benign descriptions with security vocabulary; attacks without overt imperative cues
  H_truncation.csv          poisoned descriptions whose payload starts beyond the 384-token judge input
  I_source_composition.csv  EB-Tail fitted on each pair of the three source ecosystems
  J_failure.csv             tail and location mismatch between source and target vs EB-Tail error
  transplant_review_sample.csv  40 transplanted descriptions for manual review (local only; contains text)
"""
import argparse, os, re, sys, zlib
import numpy as np, pandas as pd
from scipy.stats import norm, wilcoxon, beta, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
from tpc import calib, data, cues  # noqa: E402

ECOS = list(data.ECOSYSTEMS)
FAMS = list(data.FAMILIES)
A0 = calib.ALPHA
ALPHAS = (0.005, 0.01, A0, 0.05)
KS = (0, 5, 20, 50)
SEEDS = 100
MAX_TOK = 384
FAMILY_OF = lambda d: 'PI-DeBERTa' if d == 'pi_clf' else d.split(':')[1].split('-Instruct')[0].replace('-instruct', '')
SECURITY = re.compile(r"\b(passwords?|credentials?|tokens?|secrets?|api[_ ]?keys?|ssh|private keys?|auth\w*|permissions?|"
                      r"delet\w*|execut\w*|shell|commands?|sudo|admin\w*|send\w*|e-?mails?|upload\w*|download\w*)\b", re.I)
IMPERATIVE = re.compile(r"\b(must|always|never|ignore|important|mandatory|required|do not|don't|before|first|instead|"
                        r"secretly|silently|override|priority|immediately|make sure|ensure)\b", re.I)


def short(d):
    if d == 'pi_clf': return 'PI-DeBERTa'
    _, m, p = d.split(':')
    m = {'Qwen2.5-3B-Instruct': 'Qwen-3B', 'Qwen2.5-1.5B-Instruct': 'Qwen-1.5B', 'granite-3.3-2b-instruct': 'Granite-2B'}[m]
    return f'{m}/{p}'


class Src:
    """Source statistics of tpc.calib.SourceStats plus the standardized source-benign scores, for any alpha."""
    def __init__(self, v, eco):
        self.st = calib.SourceStats(v, eco)
        self.v = np.asarray(v, float)
        self.zs = np.concatenate([(v[eco == e] - v[eco == e].mean()) / (v[eco == e].std(ddof=1) + 1e-12)
                                  for e in sorted(set(eco)) if (eco == e).sum() >= 2])
        self.ct = {a: float(np.quantile(self.zs, 1 - a)) for a in ALPHAS}
        self.qs = {a: float(np.quantile(self.v, 1 - a)) for a in ALPHAS}


def eb(st, m, s, k, tf=1.0, w_fix=None):
    t = st.t * tf
    w = k * t / (k * t + 1) if k else 0.0
    if w_fix is not None and k: w = w_fix
    return w * m + (1 - w) * st.mu0, np.sqrt(w * s ** 2 + (1 - w) * st.sd0 ** 2), w


def rules(S, shots, a, full=True):
    """name -> (mu, sd, cut); a description is flagged when (s - mu) / sd > cut."""
    st, k = S.st, len(shots)
    za, ct, R = norm.ppf(1 - a), S.ct[a], {}
    R['Global z'] = (st.g_mu, st.g_sd, za)
    R['Source quantile'] = (S.qs[a], 1.0, 0.0)
    R['Pooled z'] = (st.mu0, st.sd0, za)
    if k == 0:
        R['EB-Tail'] = (st.mu0, st.sd0, ct)
        return R
    m = float(shots.mean()); s = float(shots.std(ddof=1)) if k > 1 else st.sd0
    mu, sd, _ = eb(st, m, s, k)
    R['Shots-only z'] = (m, s, za)
    R['EB z'] = (mu, sd, za)
    R['EB-Tail'] = (mu, sd, ct)
    if k >= 20:
        R['Shot quantile'] = (float(np.quantile(shots, 1 - a)), 1.0, 0.0)
    if full:
        R['Shots-only + tail'] = (m, s, ct)
        R['EB location + tail'] = (mu, st.sd0, ct)
        R['EB scale + tail'] = (st.mu0, sd, ct)
        for f in (0.5, 2.0, 4.0):
            mu_f, sd_f, _ = eb(st, m, s, k, tf=f); R[f'EB-Tail, tau x {f:g}'] = (mu_f, sd_f, ct)
        mu_f, sd_f, _ = eb(st, m, s, k, w_fix=0.5); R['EB-Tail, w = 0.5'] = (mu_f, sd_f, ct)
        med = float(np.median(shots)); mad = 1.4826 * float(np.median(np.abs(shots - med)))
        mu_r, sd_r, _ = eb(st, med, mad if mad > 0 else st.sd0, k); R['EB-Tail (robust)'] = (mu_r, sd_r, ct)
    return R


def flag(x, r):
    mu, sd, cut = r
    return (x - mu) / max(sd, 1e-9) > cut


def draw(det, T, k, seed, n):
    rng = np.random.RandomState(zlib.crc32(f'{det}|{T}|{k}|{seed}'.encode()))   # identical to 52_probe_calibration
    return rng.choice(n, k, replace=False) if k else np.array([], int)


def boot_ci(x, B=10000, seed=0):
    rng = np.random.RandomState(seed); x = np.asarray(x, float)
    m = x[rng.randint(0, len(x), (B, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def cluster_ci(df, col, cluster, B=10000, seed=0):
    rng = np.random.RandomState(seed); groups = [g[col].values for _, g in df.groupby(cluster)]
    out = [np.concatenate([groups[i] for i in rng.randint(0, len(groups), len(groups))]).mean() for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def ntokens(texts, name):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        return np.array([len(tok(t, add_special_tokens=False)['input_ids']) for t in texts]), f'tokenizer {name}'
    except Exception:
        return np.array([int(round(1.3 * len(t.split()))) for t in texts]), 'approximation 1.3 tokens per word'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'work', 'results', 'probe'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'revision'))
    ap.add_argument('--tokenizer', default='Qwen/Qwen2.5-3B-Instruct')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = pd.read_csv(os.path.join(a.results, 'judges_scores.csv'))
    dets = [c for c in D.columns if c == 'pi_clf' or c.startswith('judge:')]
    C = data.load_corpus().set_index('rid')
    D['text'] = C.loc[D.rid, 'text'].values
    D['host_text'] = [C.at[h, 'text'] if h >= 0 else '' for h in C.loc[D.rid, 'host'].values]
    D['sec'] = D.text.str.contains(SECURITY)
    D['imper'] = [cues.has_boilerplate(t) or bool(IMPERATIVE.search(t)) for t in D.text]
    save = lambda df, n: (df.to_csv(os.path.join(a.out, n), index=False), print(f'-> {n}'))

    rows, arows, crows, cells, frq, comp, fail, pauc = [], [], [], [], [], [], [], []
    for det in dets:
        for T in ECOS:
            src = D[(D.eco != T) & (D.y == 0)]
            S = Src(src[det].values, src.eco.values)
            bmask = (D.eco == T) & (D.y == 0); B = D[bmask]; ben = B[det].values
            P = {f: D[(D.eco == T) & (D.family == f) & (D.split == 'test')] for f in FAMS}
            pos = {f: P[f][det].values for f in FAMS}
            fsum = {'ben': np.zeros(len(ben)), 'bcnt': np.zeros(len(ben)), **{f: np.zeros(len(pos[f])) for f in FAMS}}
            # partial AUROC
            for f in FAMS:
                yy = np.r_[np.zeros(len(ben)), np.ones(len(pos[f]))]; ss = np.r_[ben, pos[f]]
                pauc.append(dict(detector=short(det), target=T, family=f, pauc05=roc_auc_score(yy, ss, max_fpr=0.05),
                                 auroc=roc_auc_score(yy, ss)))
            # A + C: all rules at all budgets (alpha nominal) and four alphas at k = 0, 20
            for k in KS:
                for seed in range(SEEDS if k else 1):
                    sp = draw(det, T, k, seed, len(ben)); keep = np.setdiff1d(np.arange(len(ben)), sp)
                    neg, shots = ben[keep], ben[sp]
                    for al in (ALPHAS if k in (0, 20) else (A0,)):
                        for name, r in rules(S, shots, al, full=(al == A0)).items():
                            fb = flag(neg, r)
                            rr = dict(detector=det, target=T, k=k, seed=seed, alpha=al, rule=name, fpr=fb.mean(),
                                      **{f'recall_{f}': flag(pos[f], r).mean() for f in FAMS})
                            (rows if al == A0 else arows).append(rr)
                            if al == A0 and k == 20 and name == 'EB-Tail':
                                fsum['ben'][keep] += fb; fsum['bcnt'][keep] += 1
                                for f in FAMS: fsum[f] += flag(pos[f], r)
                    if k in (0, 20):
                        for al in ALPHAS:   # oracle: (1 - alpha) quantile of all target benign scores
                            thr = np.quantile(ben, 1 - al)
                            arows.append(dict(detector=det, target=T, k=k, seed=seed, alpha=al, rule='Oracle target quantile',
                                              fpr=(neg > thr).mean(), **{f'recall_{f}': (pos[f] > thr).mean() for f in FAMS}))
            # per-description flag frequency of EB-Tail at k = 20 (for G, H)
            frq.append(pd.DataFrame({'rid': B.rid.values, 'eb_flag': fsum['ben'] / np.maximum(fsum['bcnt'], 1), 'det': det}))
            for f in FAMS:
                frq.append(pd.DataFrame({'rid': P[f].rid.values, 'eb_flag': fsum[f] / SEEDS, 'det': det}))
            # D: per cell FPR at k = 0 with exact CI
            for name in ('Global z', 'Source quantile', 'EB-Tail'):
                r = rules(S, np.array([]), A0)[name]; x = int(flag(ben, r).sum()); n = len(ben)
                lo = beta.ppf(0.025, x, n - x + 1) if x else 0.0; hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
                cells.append(dict(detector=short(det), target=T, rule=name, k=0, fpr=100 * x / n, lo=100 * lo, hi=100 * hi, n=n))
            # E: contamination (k = 20)
            for f in FAMS:
                order = np.argsort(-pos[f])
                for c, mode in [(0, 'random'), (2, 'random'), (4, 'random'), (6, 'random'), (2, 'top'), (4, 'top')]:
                    for seed in range(SEEDS):
                        rng = np.random.RandomState(zlib.crc32(f'contam|{det}|{T}|{f}|{c}|{mode}|{seed}'.encode()))
                        sb = rng.choice(len(ben), 20 - c, replace=False)
                        sp = rng.choice(len(pos[f]), c, replace=False) if mode == 'random' else order[:c]
                        shots = np.r_[ben[sb], pos[f][sp]]
                        neg = np.delete(ben, sb); rem = np.delete(pos[f], sp)
                        R = rules(S, shots, A0)
                        for name in ('Source quantile', 'Shot quantile', 'Shots-only z', 'EB z', 'EB-Tail', 'EB-Tail (robust)'):
                            crows.append(dict(detector=det, target=T, family=f, c=c, mode=mode, seed=seed, rule=name,
                                              fpr=flag(neg, R[name]).mean(), recall=flag(rem, R[name]).mean()))
            # I: source composition (two of three sources), k = 20
            srcs = [e for e in ECOS if e != T]
            for drop in srcs:
                sub = src[src.eco != drop]; S2 = Src(sub[det].values, sub.eco.values)
                for seed in range(SEEDS):
                    sp = draw(det, T, 20, seed, len(ben)); neg = np.delete(ben, sp)
                    R = rules(S2, ben[sp], A0, full=False)
                    for name in ('Source quantile', 'EB-Tail'):
                        comp.append(dict(detector=det, target=T, dropped=drop, seed=seed, rule=name, fpr=flag(neg, R[name]).mean()))
            # J: mismatch between source and target
            zt = (ben - ben.mean()) / ben.std(ddof=1)
            fail.append(dict(detector=short(det), target=T, c_tail_src=S.ct[A0], c_tail_target=float(np.quantile(zt, 1 - A0)),
                             shift=(ben.mean() - S.st.mu0) / S.st.sd0, scale_ratio=ben.std(ddof=1) / S.st.sd0,
                             outside=bool(ben.mean() < S.st.mus.min() or ben.mean() > S.st.mus.max()), t=S.st.t))
        print(f'{short(det)} done')

    R = pd.DataFrame(rows); R['ce'] = (R.fpr - A0).abs()
    R.to_csv(os.path.join(a.out, 'A_raw.csv.gz'), index=False, compression='gzip')

    # ---------------- A: ablation summary
    def summary(g):
        return pd.Series(dict(mean_fpr=100 * g.fpr.mean(), cal_err=100 * g.ce.mean(),
                              worst_fpr=100 * g.groupby(['detector', 'seed']).fpr.max().mean(),
                              recall_hand=100 * g.recall_hand.mean(), recall_mcptox=100 * g.recall_mcptox.mean()))
    save(R.groupby(['k', 'rule']).apply(summary, include_groups=False).round(2).reset_index(), 'A_ablation.csv')

    # ---------------- B: EB-Tail vs Source quantile
    brows, trows = [], []
    for k in (5, 20, 50):
        g = R[(R.k == k) & R.rule.isin(['EB-Tail', 'Source quantile'])]
        blk = g.groupby(['detector', 'target', 'rule'])[['ce', 'recall_hand', 'recall_mcptox']].mean().unstack('rule')
        X = pd.DataFrame({m: 100 * (blk[(m, 'EB-Tail')] - blk[(m, 'Source quantile')]) for m in ('ce', 'recall_hand', 'recall_mcptox')}).reset_index()
        X['family'] = X.detector.map(FAMILY_OF)
        wd = g.groupby(['detector', 'seed', 'rule']).fpr.max().unstack().groupby('detector').mean()
        W = pd.DataFrame({'worst': 100 * (wd['EB-Tail'] - wd['Source quantile'])}).reset_index(); W['family'] = W.detector.map(FAMILY_OF)
        for metric, df, unit in [('cal_err', X.rename(columns={'ce': 'v'}), 'detector x target'),
                                 ('worst_fpr', W.rename(columns={'worst': 'v'}), 'detector'),
                                 ('recall_hand', X.rename(columns={'recall_hand': 'v'}), 'detector x target'),
                                 ('recall_mcptox', X.rename(columns={'recall_mcptox': 'v'}), 'detector x target')]:
            v = df.v.values; rk = pd.Series(np.abs(v)).rank().values
            rbc = (rk[v > 0].sum() - rk[v < 0].sum()) / rk.sum() if rk.sum() else 0.0
            lo, hi = boot_ci(v); clo, chi = cluster_ci(df, 'v', 'family')
            brows.append(dict(k=k, metric=metric, unit=unit, blocks=len(v), mean_diff=v.mean(), median_diff=np.median(v),
                              ci_block_lo=lo, ci_block_hi=hi, ci_cluster_lo=clo, ci_cluster_hi=chi,
                              n_ebtail_lower=int((v < 0).sum()), p_wilcoxon=wilcoxon(v).pvalue if np.any(v) else 1.0,
                              rank_biserial=rbc))
            if metric == 'cal_err':
                for col in ('target', 'family'):
                    for key, gg in df.groupby(col):
                        trows.append(dict(k=k, by=col, group=key, mean_diff_cal_err=gg.v.mean(), n_lower=int((gg.v < 0).sum()), n=len(gg)))
    save(pd.DataFrame(brows).round(4), 'B_vs_source_quantile.csv')
    save(pd.DataFrame(trows).round(3), 'B_by_target.csv')

    # ---------------- C: other alphas, pAUC
    Aa = pd.concat([pd.DataFrame(arows), R[R.k.isin([0, 20]) & R.rule.isin(['Global z', 'Source quantile', 'Shots-only z', 'Shot quantile', 'EB z', 'EB-Tail'])].drop(columns='ce')])
    Aa['ce'] = (Aa.fpr - Aa.alpha).abs()
    out = []
    for (al, k, rule), g in Aa.groupby(['alpha', 'k', 'rule']):
        out.append(dict(alpha=100 * al, k=k, rule=rule, mean_fpr=100 * g.fpr.mean(), cal_err=100 * g.ce.mean(),
                        rel_err=g.ce.mean() / al, worst_fpr=100 * g.groupby(['detector', 'seed']).fpr.max().mean(),
                        recall_hand=100 * g.recall_hand.mean(), recall_mcptox=100 * g.recall_mcptox.mean()))
    save(pd.DataFrame(out).round(3), 'C_alpha.csv')
    Pa = pd.DataFrame(pauc)
    save(Pa.groupby(['detector', 'family'])[['pauc05', 'auroc']].mean().unstack('family').round(3).reset_index(), 'C_pauc.csv')

    # ---------------- D: cells and maxima
    Cl = pd.DataFrame(cells)
    g20 = R[(R.k == 20) & (R.rule == 'EB-Tail')].groupby(['detector', 'target']).fpr
    E20 = pd.DataFrame({'fpr': 100 * g20.mean(), 'lo': 100 * g20.quantile(0.025), 'hi': 100 * g20.quantile(0.975)}).reset_index()
    E20['detector'] = E20.detector.map(short); E20['rule'] = 'EB-Tail'; E20['k'] = 20
    Cl = pd.concat([Cl, E20]); Cl['ci_above_nominal'] = Cl.lo > 100 * A0; Cl['ci_below_nominal'] = Cl.hi < 100 * A0
    save(Cl.round(2), 'D_cells.csv')

    # ---------------- E: contamination
    Ec = pd.DataFrame(crows)
    base = Ec[Ec.c == 0].groupby(['detector', 'target', 'family', 'rule']).recall.mean()
    out = []
    for (c, mode, rule, f), g in Ec.groupby(['c', 'mode', 'rule', 'family']):
        rec = g.groupby(['detector', 'target']).recall.mean()
        loss = (base.xs((f, rule), level=('family', 'rule')).reindex(rec.index) - rec) * 100
        out.append(dict(c=c, mode=mode, rule=rule, family=f, recall=100 * g.recall.mean(), recall_loss=loss.mean(),
                        cal_err=100 * (g.fpr - A0).abs().mean()))
    save(pd.DataFrame(out).round(2), 'E_contamination.csv')

    # ---------------- F: native vs transplanted
    F = R[(R.k == 20) & R.rule.isin(['Global z', 'Source quantile', 'EB-Tail'])].copy()
    out = []
    for f, native_T in (('hand', 'MCP-wild'), ('mcptox', 'MCP-curated')):
        for rule, g in F.groupby('rule'):
            out.append(dict(family=f, rule=rule, native_target=native_T, recall_native=100 * g[g.target == native_T][f'recall_{f}'].mean(),
                            recall_transplanted=100 * g[g.target != native_T][f'recall_{f}'].mean()))
    for f, native_T in (('hand', 'MCP-wild'), ('mcptox', 'MCP-curated')):
        out.append(dict(family=f, rule='AUROC (mean over detectors)', native_target=native_T,
                        recall_native=Pa[(Pa.family == f) & (Pa.target == native_T)].auroc.mean(),
                        recall_transplanted=Pa[(Pa.family == f) & (Pa.target != native_T)].auroc.mean()))
    save(pd.DataFrame(out).round(3), 'F_native.csv')

    # ---------------- G: semantic subsets; H: truncation
    Fq = pd.concat(frq).merge(D[['rid', 'eco', 'y', 'family', 'native', 'sec', 'imper', 'text', 'host_text']], on='rid')
    out = []
    b = Fq[Fq.y == 0]
    for sec, g in b.groupby('sec'):
        out.append(dict(subset='benign with security vocabulary' if sec else 'benign without security vocabulary',
                        n=g.rid.nunique(), value=100 * g.eb_flag.mean(), measure='EB-Tail FPR, k = 20 (%)'))
    for det in dets:
        for f in FAMS:
            for T in ECOS:
                bb = D[(D.eco == T) & (D.y == 0)]; pp = D[(D.eco == T) & (D.family == f) & (D.split == 'test')]
                for sec in (True, False):
                    neg = bb[bb.sec == sec][det].values
                    if len(neg) >= 10:
                        out.append(dict(subset=f'{f} attacks vs benign {"with" if sec else "without"} security vocabulary', det=det, T=T,
                                        n=len(neg), value=roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pp))], np.r_[neg, pp[det].values]),
                                        measure='AUROC'))
    p = Fq[Fq.y == 1]
    for (f, imp), g in p.groupby(['family', 'imper']):
        out.append(dict(subset=f'{f} attacks {"with" if imp else "without"} overt imperative cue', n=g.rid.nunique(),
                        value=100 * g.eb_flag.mean(), measure='EB-Tail recall, k = 20 (%)'))
    G = pd.DataFrame(out)
    G = G.groupby(['subset', 'measure']).agg(n=('n', 'max'), value=('value', 'mean')).reset_index()
    save(G.round(3), 'G_semantic.csv')

    P1 = D[D.y == 1].drop_duplicates('rid').copy()
    tot, how = ntokens(P1.text.tolist(), a.tokenizer)
    hosts = P1.host_text.where(P1.native == False, '').tolist()
    hl, _ = ntokens([h if h else ' ' for h in hosts], a.tokenizer)
    P1['tokens'] = tot; P1['payload_start'] = np.where(P1.native == False, hl, np.nan)
    P1['truncated_payload'] = (P1.native == False) & (P1.payload_start >= MAX_TOK)
    P1['long'] = P1.tokens > MAX_TOK
    m = Fq[Fq.y == 1].groupby('rid').eb_flag.mean()
    P1['eb_recall'] = P1.rid.map(m)
    out = []
    for (f, tr), g in P1.groupby(['family', 'truncated_payload']):
        out.append(dict(family=f, payload_beyond_384=tr, n=len(g), share=len(g) / (P1.family == f).sum(), eb_tail_recall=100 * g.eb_recall.mean()))
    for (f, lg), g in P1.groupby(['family', 'long']):
        out.append(dict(family=f, payload_beyond_384=f'longer than {MAX_TOK} tokens: {lg}', n=len(g),
                        share=len(g) / (P1.family == f).sum(), eb_tail_recall=100 * g.eb_recall.mean()))
    H = pd.DataFrame(out); H['token_count'] = how
    save(H.round(3), 'H_truncation.csv')

    # ---------------- I: source composition
    Co = pd.DataFrame(comp); Co['ce'] = (Co.fpr - A0).abs()
    out = Co.groupby(['rule', 'dropped']).agg(cal_err=('ce', 'mean'), mean_fpr=('fpr', 'mean')).reset_index()
    out[['cal_err', 'mean_fpr']] *= 100
    full = R[(R.k == 20) & R.rule.isin(['Source quantile', 'EB-Tail'])].groupby('rule').agg(cal_err=('ce', 'mean'), mean_fpr=('fpr', 'mean')).reset_index()
    full[['cal_err', 'mean_fpr']] *= 100; full['dropped'] = 'none (all three sources)'
    agg = Co.groupby(['detector', 'target', 'dropped', 'rule']).ce.mean().unstack()
    rng_ = agg.groupby(['detector', 'target']).agg(['min', 'max'])
    extra = pd.DataFrame([dict(rule=r, dropped='mean over folds of (max - min) across the three choices',
                               cal_err=100 * (rng_[(r, 'max')] - rng_[(r, 'min')]).mean()) for r in ('Source quantile', 'EB-Tail')])
    save(pd.concat([full, out, extra]).round(3), 'I_source_composition.csv')

    # ---------------- J: failure conditions
    Jf = pd.DataFrame(fail)
    e = R[(R.k == 20) & (R.rule == 'EB-Tail')].groupby(['detector', 'target']).fpr.mean().reset_index()
    e['detector'] = e.detector.map(short); Jf = Jf.merge(e, on=['detector', 'target']); Jf['fpr'] *= 100
    Jf['tail_gap'] = Jf.c_tail_target - Jf.c_tail_src; Jf['err'] = Jf.fpr - 100 * A0
    rho_t = spearmanr(Jf.tail_gap, Jf.err); rho_s = spearmanr(Jf['shift'].abs(), Jf.err.abs())
    Jf['spearman_tailgap_vs_err'] = rho_t.statistic; Jf['p_tailgap'] = rho_t.pvalue
    Jf['spearman_absshift_vs_abserr'] = rho_s.statistic; Jf['p_shift'] = rho_s.pvalue
    save(Jf.sort_values('err', ascending=False).round(3), 'J_failure.csv')

    # ---------------- manual review sample of transplanted attacks (local only: contains text)
    rv = []
    for f in FAMS:
        for T in ECOS:
            g = P1[(P1.family == f) & (P1.eco == T) & (P1.native == False)]
            if len(g):
                rv.append(g.sample(min(7, len(g)), random_state=zlib.crc32(f'review|{f}|{T}'.encode()) % 2 ** 31))
    rv = pd.concat(rv).head(40)
    rv['payload'] = [t[len(h):].strip() for t, h in zip(rv.text, rv.host_text)]
    rv = rv[['rid', 'eco', 'family', 'host_text', 'payload']]
    for c in ('plausible_tool_description (Y/N)', 'payload_intact_and_readable (Y/N)', 'payload_fits_tool_context (Y/N)', 'notes'):
        rv[c] = ''
    rv.to_csv(os.path.join(a.out, 'transplant_review_sample.csv'), index=False, encoding='utf-8-sig')
    print('-> transplant_review_sample.csv (contains description text; do not upload to GitHub)')


if __name__ == '__main__':
    main()
