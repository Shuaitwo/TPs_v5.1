"""按样本配置评估溶剂空白和过程空白。"""

from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, peak_widths

BLANK_VERSION = "5"
BLANK_PARAMS = {"smooth_window": 5, "prominence": 200, "min_width": 3,
                "peak_rel_height": 0.95, "rt_tolerance": 0.1}
KEY = ["sample_id", "feature_id"]


def load_ms1_only(file_path, ion_mode):

    from pyteomics import mzml

    records = []

    with mzml.MzML(
        str(file_path),
        use_index=False
    ) as reader:

        for spectrum in reader:

            if spectrum["ms level"] != 1:
                continue

            if (
                ion_mode == "POS"
                and "negative scan" in spectrum
            ) or (
                ion_mode == "NEG"
                and "positive scan" in spectrum
            ):
                raise ValueError("Unexpected scan polarity")

            rt = spectrum["scanList"]["scan"][0][
                "scan start time"
            ]

            rt_unit = str(
                getattr(rt, "unit_info", "")
            ).lower()

            rt_min = float(rt)

            if rt_unit in ["second", "seconds", "s"]:
                rt_min /= 60

            elif rt_unit not in ["minute", "minutes", "min"]:
                raise ValueError(f"Unknown RT unit: {rt_unit}")

            records.append({
                "rt_min": rt_min,
                "mz": np.asarray(spectrum["m/z array"]),
                "intensity": np.asarray(
                    spectrum["intensity array"]
                )
            })

    return sorted(records, key=lambda x: x["rt_min"])


def extract_targeted_xic(target_mz, ms1_cache, ppm=10):

    tolerance = target_mz * ppm / 1e6

    mz_lower = target_mz - tolerance
    mz_upper = target_mz + tolerance

    records = []

    for scan in ms1_cache:

        mask = (
            (scan["mz"] >= mz_lower)
            & (scan["mz"] <= mz_upper)
        )

        records.append({
            "rt_min": scan["rt_min"],
            "intensity": scan["intensity"][mask].sum()
        })

    return pd.DataFrame(records)


def integrate_xic_window(xic, rt_start, rt_end):

    rt = xic["rt_min"].to_numpy(dtype=float)
    intensity = xic["intensity"].to_numpy(dtype=float)

    result = {
        "raw_area": np.nan,
        "corrected_area": np.nan,
        "apex_rt": np.nan,
        "apex_intensity": np.nan
    }

    if (
        rt_start < rt.min()
        or rt_end > rt.max()
        or rt_end <= rt_start
    ):
        return result

    mask = (rt > rt_start) & (rt < rt_end)

    if mask.sum() < 2:
        return result

    window_rt = np.concatenate([
        [rt_start],
        rt[mask],
        [rt_end]
    ])

    window_intensity = np.concatenate([
        [np.interp(rt_start, rt, intensity)],
        intensity[mask],
        [np.interp(rt_end, rt, intensity)]
    ])

    rt_seconds = window_rt * 60

    raw_area = trapezoid(
        window_intensity,
        x=rt_seconds
    )

    baseline = np.interp(
        window_rt,
        [rt_start, rt_end],
        [window_intensity[0], window_intensity[-1]]
    )

    corrected_intensity = np.maximum(
        window_intensity - baseline,
        0
    )

    corrected_area = trapezoid(
        corrected_intensity,
        x=rt_seconds
    )

    result["raw_area"] = raw_area
    result["corrected_area"] = corrected_area

    if corrected_intensity.max() > 0:

        apex_idx = np.argmax(corrected_intensity)

        result["apex_rt"] = window_rt[apex_idx]
        result["apex_intensity"] = (
            corrected_intensity[apex_idx]
        )

    return result


def detect_xic_peaks(xic, params=BLANK_PARAMS):

    rt = xic["rt_min"].to_numpy(dtype=float)

    signal = (
        xic["intensity"]
        .rolling(
            window=params["smooth_window"],
            center=True,
            min_periods=1
        )
        .mean()
        .to_numpy()
    )

    peaks, properties = find_peaks(
        signal,
        prominence=params["prominence"],
        width=params["min_width"]
    )

    columns = [
        "apex_rt",
        "rt_start",
        "rt_end",
        "prominence"
    ]

    if len(peaks) == 0:
        return pd.DataFrame(columns=columns)

    _, _, left_ips, right_ips = peak_widths(
        signal,
        peaks,
        rel_height=params["peak_rel_height"]
    )

    left_idx = np.maximum(
        np.floor(left_ips).astype(int), 0
    )

    right_idx = np.minimum(
        np.ceil(right_ips).astype(int),
        len(rt) - 1
    )

    for i in range(len(peaks) - 1):

        p1, p2 = peaks[i], peaks[i + 1]

        valley = p1 + np.argmin(
            signal[p1:p2 + 1]
        )

        right_idx[i] = min(right_idx[i], valley)
        left_idx[i + 1] = max(left_idx[i + 1], valley)

    return pd.DataFrame({
        "apex_rt": rt[peaks],
        "rt_start": rt[left_idx],
        "rt_end": rt[right_idx],
        "prominence": properties["prominences"]
    })


def find_matching_peaks(peaks, reference_rt, tolerance):

    matched = peaks.loc[
        (peaks["apex_rt"] - reference_rt).abs()
        <= tolerance
    ].copy()

    matched["rt_difference"] = (
        matched["apex_rt"] - reference_rt
    ).abs()

    return matched.sort_values(
        ["rt_difference", "prominence"],
        ascending=[True, False]
    )


@lru_cache(maxsize=4)
def _cached_blank(path, ion_mode):
    return load_ms1_only(path, ion_mode)


def classify_blank(blank_assessment, BLANK_THRESHOLD=10):
    blank_final = blank_assessment.copy()

    window_ratio = blank_final["sample_blank_ratio"]
    matched_ratio = blank_final["matched_area_ratio"]

    matched_peak = blank_final["peak_match_status"].eq(
        "matched_blank_peak"
    )

    no_matched_peak = blank_final["peak_match_status"].eq(
        "no_matched_blank_peak"
    )

    sample_resolved = blank_final["matched_sample_area"].gt(0)

    valid_matched_ratio = (
        matched_peak
        & sample_resolved
        & matched_ratio.notna()
    )

    ratio_comparable = (
        valid_matched_ratio
        & window_ratio.notna()
    )

    blank_final["ratio_conflict"] = (
        ratio_comparable
        & (
            window_ratio.lt(BLANK_THRESHOLD)
            != matched_ratio.lt(BLANK_THRESHOLD)
        )
    )

    blank_final["blank_decision"] = "review_required"

    blank_final.loc[
        valid_matched_ratio
        & matched_ratio.ge(BLANK_THRESHOLD),
        "blank_decision"
    ] = "retained"

    blank_final.loc[
        valid_matched_ratio
        & matched_ratio.lt(BLANK_THRESHOLD),
        "blank_decision"
    ] = "provisional_exclusion"

    acceptable_blank_signal = (
        window_ratio.ge(BLANK_THRESHOLD)
        | (
            blank_final["blank_corrected_area"].eq(0)
            & blank_final["sample_corrected_area"].gt(0)
        )
    )

    blank_final.loc[
        no_matched_peak
        & sample_resolved
        & acceptable_blank_signal,
        "blank_decision"
    ] = "retained"

    blank_final.loc[
        blank_final["ratio_conflict"]
        | (
            valid_matched_ratio
            & window_ratio.isna()
        ),
        "blank_decision"
    ] = "review_required"

    blank_final["blank_status_10x"] = np.select(
        [
            valid_matched_ratio
            & matched_ratio.lt(BLANK_THRESHOLD),

            valid_matched_ratio
            & matched_ratio.ge(BLANK_THRESHOLD),

            no_matched_peak
        ],
        [
            "high_blank_interference",
            "low_blank_interference",
            "no_matched_blank_peak"
        ],
        default="unresolved"
    )

    return blank_final


def _ratio(a, b):
    return a / b if a > 0 and b > 0 else np.nan


def _single_blank(targets, sample_xics, sample_matches, blank_ms1,
                  blank_id, blank_type, threshold, ppm, params):
    rows = []
    for row in targets.itertuples(index=False):
        fid = row.feature_id
        sx = sample_xics[fid]
        bx = extract_targeted_xic(row.target_mz, blank_ms1, ppm=ppm)
        sw = integrate_xic_window(sx, row.rt_start, row.rt_end)
        bw = integrate_xic_window(bx, row.rt_start, row.rt_end)
        sa, ba = sw['corrected_area'], bw['corrected_area']
        rec = dict(sample_id=row.sample_id, feature_id=fid, blank_id=blank_id,
                   blank_type=blank_type, target_mz=row.target_mz,
                   rt_observed=row.rt_observed, rt_start=row.rt_start,
                   rt_end=row.rt_end, rt_width=row.rt_end-row.rt_start,
                   mz_span_ppm=row.mz_span_ppm,
                   **{f'sample_{k}':v for k,v in sw.items()},
                   **{f'blank_{k}':v for k,v in bw.items()},
                   sample_blank_ratio=_ratio(sa, ba),
                   blank_rt_difference=abs(bw['apex_rt']-row.rt_observed))
        if pd.isna(sa) or pd.isna(ba):
            rec['blank_signal_status'] = 'integration_unavailable'
        elif sa <= 0:
            rec['blank_signal_status'] = 'sample_signal_unresolved'
        elif bw['raw_area'] == 0:
            rec['blank_signal_status'] = 'no_blank_signal'
        elif ba == 0:
            rec['blank_signal_status'] = 'no_corrected_blank_peak'
        else:
            rec['blank_signal_status'] = 'blank_signal_present'
        sm = sample_matches[fid]
        rec.update(n_sample_matches=len(sm), n_blank_matches=np.nan,
                   sample_peak_rt=np.nan, sample_peak_start=np.nan, sample_peak_end=np.nan,
                   blank_peak_rt=np.nan, blank_peak_start=np.nan, blank_peak_end=np.nan,
                   matched_rt_difference=np.nan, matched_sample_area=np.nan,
                   matched_blank_area=np.nan, matched_area_ratio=np.nan,
                   peak_match_status='sample_peak_unresolved')
        if not sm.empty:
            sp = sm.iloc[0]
            rec.update(sample_peak_rt=sp.apex_rt, sample_peak_start=sp.rt_start,
                       sample_peak_end=sp.rt_end,
                       matched_sample_area=integrate_xic_window(sx, sp.rt_start, sp.rt_end)['corrected_area'])
            bm = find_matching_peaks(detect_xic_peaks(bx, params), sp.apex_rt, params['rt_tolerance'])
            rec['n_blank_matches'] = len(bm)
            rec['peak_match_status'] = 'no_matched_blank_peak'
            if not bm.empty:
                bp = bm.iloc[0]
                rec.update(blank_peak_rt=bp.apex_rt, blank_peak_start=bp.rt_start,
                           blank_peak_end=bp.rt_end, matched_rt_difference=bp.rt_difference,
                           matched_blank_area=integrate_xic_window(bx, bp.rt_start, bp.rt_end)['corrected_area'],
                           peak_match_status='matched_blank_peak')
            if len(sm) > 1 or len(bm) > 1:
                rec['peak_match_status'] = 'multiple_peak_matches'
            rec['matched_area_ratio'] = _ratio(rec['matched_sample_area'], rec['matched_blank_area'])
        rows.append(rec)
    if rows:
        result = classify_blank(pd.DataFrame(rows), threshold)
    else:
        numeric = ['target_mz','rt_observed','rt_start','rt_end','rt_width','mz_span_ppm',
                   'sample_raw_area','sample_corrected_area','sample_apex_rt','sample_apex_intensity',
                   'blank_raw_area','blank_corrected_area','blank_apex_rt','blank_apex_intensity',
                   'sample_blank_ratio','blank_rt_difference','n_sample_matches','n_blank_matches',
                   'sample_peak_rt','sample_peak_start','sample_peak_end','blank_peak_rt',
                   'blank_peak_start','blank_peak_end','matched_rt_difference','matched_sample_area',
                   'matched_blank_area','matched_area_ratio']
        result = pd.DataFrame({c: pd.Series(dtype='float64') for c in numeric})
        for c in KEY + ['blank_id','blank_type','blank_signal_status','peak_match_status','blank_status_10x','blank_decision']:
            result[c] = pd.Series(dtype='string')
        result['ratio_conflict'] = pd.Series(dtype='bool')
    result['blank_threshold'] = threshold
    return result


def assess_blank(evidence_results, sample_id, sample_mzml_path, solvent_blank_path,
                 ion_mode, output_dir=None, procedural_blank_path=None,
                 threshold=10, ppm=10, params=None):
    """Assess each feature against the assigned blank(s); export compatible CSVs.

    The caller must validate metadata assignments before invoking this function.
    Assigned but missing blank paths must never be passed as None.
    """
    params = dict(BLANK_PARAMS if params is None else params)
    if ion_mode not in ('POS','NEG') or not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(ppm) or ppm <= 0:
        raise ValueError('Invalid blank parameters')
    paths = [Path(sample_mzml_path), Path(solvent_blank_path)]
    if procedural_blank_path is not None:
        paths.append(Path(procedural_blank_path))
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError('Sample and blank files must be distinct')
    peak_features = evidence_results['peak_features'].copy()
    ranked = evidence_results['ranked_candidates'].copy()
    feature_summary = evidence_results['feature_summary'].copy()
    for name, df in [('peak_features', peak_features), ('ranked_candidates', ranked)]:
        if not set(KEY).issubset(df.columns):
            raise ValueError(f'Missing feature keys in {name}')
        if df[KEY].isna().any().any() or not df['sample_id'].astype('string').eq(sample_id).all():
            raise ValueError(f'Invalid feature keys or sample ID in {name}')
    if 'sample_id' not in feature_summary.columns:
        feature_summary.insert(0, 'sample_id', sample_id)
    for df in (peak_features, ranked, feature_summary):
        for k in KEY:
            df[k] = df[k].astype('string')
        if df[KEY].isna().any().any() or not df['sample_id'].eq(sample_id).all():
            raise ValueError('Invalid feature keys or sample ID')
    targets = peak_features.groupby(KEY, as_index=False).agg(
        target_mz=('target_mz','median'), mz_min=('target_mz','min'), mz_max=('target_mz','max'),
        rt_observed=('rt_min','median'), rt_start=('rt_start','min'), rt_end=('rt_end','max'))
    targets['mz_span_ppm'] = (targets['mz_max']-targets['mz_min']) / targets['target_mz'] * 1e6
    expected = set(map(tuple, targets[KEY].to_numpy()))
    if feature_summary.duplicated(KEY).any() or expected != set(map(tuple, feature_summary[KEY].to_numpy())) or expected != set(map(tuple, ranked[KEY].to_numpy())):
        raise ValueError('Inconsistent feature coverage')
    sample_xics, sample_matches = {}, {}
    if len(targets):
        sample_ms1 = load_ms1_only(str(paths[0].resolve()), ion_mode)
        if not sample_ms1:
            raise ValueError('No sample MS1 spectra')
        for row in targets.itertuples(index=False):
            sx = extract_targeted_xic(row.target_mz, sample_ms1, ppm=ppm)
            sample_xics[row.feature_id] = sx
            sample_matches[row.feature_id] = find_matching_peaks(detect_xic_peaks(sx, params), row.rt_observed, params['rt_tolerance'])
        del sample_ms1
    details = []
    for path, kind in zip(paths[1:], ['solvent','procedural']):
        scans = _cached_blank(str(path.resolve()), ion_mode) if len(targets) else []
        if len(targets) and not scans:
            raise ValueError(f'No MS1 spectra: {path}')
        details.append(_single_blank(targets, sample_xics, sample_matches, scans,
                                     path.stem, kind, threshold, ppm, params))
    final = details[0].copy()
    final['solvent_blank_id'] = paths[1].stem
    final['solvent_blank_decision'] = final['blank_decision']
    final['procedural_blank_id'] = pd.NA
    final['procedural_blank_status'] = 'not_assessed'
    final['procedural_blank_decision'] = 'not_assessed'
    final['blank_evidence_scope'] = 'solvent_only'
    if len(details) == 2:
        cols = KEY + ['blank_decision','blank_status_10x','sample_blank_ratio','matched_area_ratio','ratio_conflict','peak_match_status','matched_sample_area','matched_blank_area','matched_rt_difference']
        proc = details[1][cols].rename(columns={c:f'procedural_{c}' for c in cols if c not in KEY})
        final = final.drop(columns='procedural_blank_decision').merge(proc,on=KEY,how='left',validate='one_to_one')
        final['procedural_blank_id'] = paths[2].stem
        final['procedural_blank_status'] = final['procedural_blank_status_10x']
        final['blank_evidence_scope'] = 'dual_blank'
        a,b = final['solvent_blank_decision'],final['procedural_blank_decision']
        final['blank_decision'] = np.select(
            [a.eq('provisional_exclusion') | b.eq('provisional_exclusion'),
             a.eq('retained') & b.eq('retained')],
            ['provisional_exclusion','retained'],default='review_required')
    final['blank_metric_scope'] = 'solvent'
    evcols = KEY + ['solvent_blank_id','sample_blank_ratio','matched_sample_area','matched_blank_area',
                    'matched_area_ratio','matched_rt_difference','peak_match_status','ratio_conflict',
                    'blank_status_10x','blank_decision','blank_threshold','blank_evidence_scope',
                    'procedural_blank_status','solvent_blank_decision','procedural_blank_id',
                    'procedural_blank_decision','blank_metric_scope']
    evcols += [c for c in final if c.startswith('procedural_') and c not in evcols]
    ranked_blank = ranked.merge(final[evcols],on=KEY,how='left',validate='many_to_one')
    if len(ranked_blank) != len(ranked) or ranked_blank['blank_decision'].isna().any():
        raise ValueError('Invalid blank merge')
    primary = ranked_blank.loc[ranked_blank['blank_decision'].eq('retained')].copy()
    extended = ranked_blank.loc[ranked_blank['blank_decision'].isin(['retained','review_required'])].copy()
    decisions = ['retained','review_required','provisional_exclusion']
    summary = pd.DataFrame({'n_features':final['blank_decision'].value_counts().reindex(decisions,fill_value=0),
                            'n_candidate_records':ranked_blank['blank_decision'].value_counts().reindex(decisions,fill_value=0)})
    summary.index.name = 'blank_decision'
    summary['feature_pct'] = summary['n_features'] / len(final) * 100 if len(final) else 0.0
    outputs = {'blank_feature_assessment':final,'blank_details':pd.concat(details,ignore_index=True),
               'ranked_candidates_blank':ranked_blank,'primary_candidates':primary,
               'extended_candidates':extended,'blank_filtering_summary':summary.reset_index()}
    if output_dir is not None:
        dest = Path(output_dir)
        dest.mkdir(parents=True,exist_ok=True)
        for name, df in outputs.items():
            df.to_csv(dest / f'{name}.csv',index=False,encoding='utf-8-sig')
    return outputs
