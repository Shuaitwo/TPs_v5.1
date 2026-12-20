"""按共用 MS/MS 扫描归并色谱峰，汇总结构证据。"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

EVIDENCE_VERSION = "5"


def assess_evidence(screening_dir, output_dir=None):
    """Read one screening result, assess and group evidence, optionally export CSVs."""
    screening_dir = Path(screening_dir)
    tables = {name: pd.read_csv(screening_dir / f"{name}.csv")
              for name in ("summary", "peaks", "ms2", "fragments", "errors")}
    summary, peaks, ms2, fragments = (tables[k].copy() for k in
                                      ("summary", "peaks", "ms2", "fragments"))
    if summary.empty or summary["sample_id"].isna().any() or summary["sample_id"].nunique() != 1:
        raise ValueError("Expected one nonempty sample summary")
    if not tables["errors"].empty or summary["n_metfrag_failed"].fillna(0).gt(0).any():
        raise ValueError("Resolve screening errors before evidence assessment")
    assert pd.to_numeric(ms2.precursor_error_ppm).abs().le(10).all()
    candidate_key = ["sample_id", "candidate_id"]
    peak_key = candidate_key + ["peak_id"]
    ms2_key = peak_key + ["ms2_scan_id"]
    scan_key = ["sample_id", "ms2_scan_id"]
    for df in (summary, peaks, ms2, fragments):
        for key in ("sample_id", "ms2_scan_id", "InChIKey"):
            if key in df:
                df[key] = df[key].astype("string")
        for key in ("candidate_id", "peak_id"):
            if key in df:
                df[key] = pd.to_numeric(df[key], errors="raise").astype("Int64")
    for parent, child, keys in ((summary, peaks, candidate_key),
                                (peaks, ms2, peak_key), (ms2, fragments, ms2_key)):
        if parent.duplicated(keys).any() or parent[keys].isna().any().any() or child[keys].isna().any().any():
            raise ValueError(f"Invalid relational keys: {keys}")
        if not child[keys].merge(parent[keys], on=keys, how="left", indicator=True)["_merge"].eq("both").all():
            raise ValueError(f"Orphan records: {keys}")
    if not ms2["metfrag_status"].eq("Completed").all() or not ms2["n_clean_fragments"].gt(0).all():
        raise ValueError("Expected only usable MS2 records from screening V2")
    if len(peaks) != len(ms2[peak_key].drop_duplicates()):
        raise ValueError("Peaks without usable MS2")
    if summary["n_retained_peaks"].sum() != len(peaks) or summary["n_retained_ms2"].sum() != len(ms2):
        raise ValueError("Summary and detail counts differ")
    peaks_eval = peaks.copy()
    ms2_eval = ms2.copy()
    fragments_eval = fragments.copy()
    for df, cols in ((peaks_eval, ["mass_error_ppm", "closest_error_ppm", "observed_M1", "theory_M1", "observed_M2", "theory_M2", "rt_min", "rt_start", "rt_end", "target_mz"]),
                     (ms2_eval, ["fragmenter_score", "fragments_within_20ppm", "fragment_intensity_pct", "matched_fragments"]),
                     (fragments_eval, ["fragment_error_ppm"])):
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    fragment_stats = (
        fragments_eval
        .assign(
            abs_fragment_error_ppm=lambda df:
            df["fragment_error_ppm"].abs()
        )
        .groupby(ms2_key, as_index=False)
        .agg(
            median_fragment_error_ppm=(
                "abs_fragment_error_ppm", "median"
            )
        )
    )

    MS1_ACCEPTABLE_PPM = 5
    MS1_MARGINAL_PPM = 10

    ms1_assessment = peaks_eval.copy()

    def classify_mass_error(errors):

        return pd.cut(
            errors.abs(),
            bins=[0, MS1_ACCEPTABLE_PPM,
                  MS1_MARGINAL_PPM, np.inf],
            labels=[
                "Acceptable",
                "Marginal",
                "Unacceptable"
            ],
            right=False
        )

    ms1_assessment["apex_mass_flag"] = classify_mass_error(
        ms1_assessment["mass_error_ppm"]
    )

    ms1_assessment["closest_mass_flag"] = classify_mass_error(
        ms1_assessment["closest_error_ppm"]
    )

    for isotope in ["M1", "M2"]:

        ms1_assessment[f"diff_{isotope}_pp"] = (
            ms1_assessment[f"observed_{isotope}"]
            - ms1_assessment[f"theory_{isotope}"]
        ).abs()

    ms2_assessment = ms2_eval.merge(
        fragment_stats,
        on=ms2_key,
        how="left",
        validate="one_to_one"
    )

    ms2_core_metrics = [
        "fragments_within_20ppm",
        "median_fragment_error_ppm",
        "fragment_intensity_pct",
        "fragmenter_score"
    ]

    ms2_assessment["ms2_evidence"] = np.select(
        [
            ms2_assessment["metfrag_status"] == "No product signals",

            ms2_assessment["metfrag_status"] != "Completed",

            ms2_assessment["matched_fragments"] == 0,

            ms2_assessment["fragments_within_20ppm"] == 0,

            ms2_assessment["fragments_within_20ppm"] > 0
        ],
        [
            "No product signals",
            "Not evaluated",
            "No matched fragments",
            "No fragments within 20 ppm",
            "Fragments within 20 ppm"
        ],
        default="Unknown"
    )

    if ms2_assessment.empty:
        peak_codes = scan_codes = np.array([], dtype=int)
        peak_labels = scan_labels = []
    else:
        peak_codes, peak_labels = pd.factorize(
            pd.MultiIndex.from_frame(ms2_assessment[peak_key])
        )
        scan_codes, scan_labels = pd.factorize(
            pd.MultiIndex.from_frame(ms2_assessment[scan_key])
        )

    n_peaks = len(peak_labels)
    n_scans = len(scan_labels)

    graph = coo_matrix(
        (
            np.ones(len(ms2_assessment)),
            (peak_codes, n_peaks + scan_codes)
        ),
        shape=(n_peaks + n_scans, n_peaks + n_scans)
    ).tocsr()

    n_features, labels = connected_components(graph, directed=False) if len(ms2_assessment) else (0, np.array([], dtype=int))

    ms2_features = ms2_assessment.copy()

    ms2_features["feature_id"] = pd.Series([f"F{i + 1:04d}" for i in labels[peak_codes]], index=ms2_features.index, dtype="string")

    feature_map = ms2_features[
        peak_key + ["feature_id"]
    ].drop_duplicates()

    peak_features = ms1_assessment.merge(
        feature_map,
        on=peak_key,
        how="inner",
        validate="one_to_one"
    )

    feature_summary = (
        peak_features
        .groupby("feature_id")
        .agg(
            n_candidate_peaks=("peak_id", "size"),
            n_candidates=("candidate_id", "nunique"),
            n_structures=("InChIKey", "nunique"),
            n_formulas=("formula", "nunique"),
            rt_min=("rt_min", "min"),
            rt_max=("rt_min", "max"),
            latest_start=("rt_start", "max"),
            earliest_end=("rt_end", "min")
        )
    )

    feature_summary["n_ms2_scans"] = (
        ms2_features
        .groupby("feature_id")["ms2_scan_id"]
        .nunique()
    )

    feature_summary["rt_span"] = (
        feature_summary["rt_max"]
        - feature_summary["rt_min"]
    )

    feature_summary["rt_overlap"] = (
        feature_summary["latest_start"]
        <= feature_summary["earliest_end"]
    )

    structure_key = ["sample_id", "feature_id", "InChIKey"]

    assert peak_features[structure_key].notna().all().all(), \
        "Missing structural identifiers."

    def combine_unique(values):
        return "; ".join(sorted(set(values.dropna().astype(str))))

    structure_candidates = (
        peak_features
        .groupby(structure_key, as_index=False)
        .agg(
            candidate_names=("name", combine_unique),
            possible_parents=("parent", combine_unique),
            candidate_ids=("candidate_id", combine_unique),
            formula=("formula", combine_unique),
            target_mz=("target_mz", "median"),
            rt_min=("rt_min", "median"),
            n_candidates=("candidate_id", "nunique"),
            n_candidate_peaks=("peak_id", "size")
        )
    )

    structure_scan_counts = (
        ms2_features
        .groupby(structure_key, as_index=False)
        .agg(
            n_ms2_scans=("ms2_scan_id", "nunique")
        )
    )

    structure_candidates = structure_candidates.merge(
        structure_scan_counts,
        on=structure_key,
        how="left",
        validate="one_to_one"
    )

    feature_key = ["sample_id", "feature_id"]
    feature_scan_key = feature_key + ["ms2_scan_id"]
    structure_scan_key = structure_key + ["ms2_scan_id"]

    ranking_metrics = [
        "fragmenter_score",
        "fragments_within_20ppm",
        "fragment_intensity_pct",
        "median_fragment_error_ppm"
    ]

    ranking_data = ms2_features.loc[
        ms2_features["metfrag_status"].eq("Completed")
        & np.isfinite(ms2_features["fragmenter_score"])
    ].copy()

    duplicate_check = (
        ranking_data
        .groupby(structure_scan_key)[ranking_metrics]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
        .rename("conflicting_evidence")
        .reset_index()
    )

    ranking_data = ranking_data.merge(
        duplicate_check,
        on=structure_scan_key,
        validate="many_to_one"
    )

    # 同一结构与扫描的重复评价冲突时不参与排序。
    structure_ms2 = (
        ranking_data.loc[
            ~ranking_data["conflicting_evidence"]
        ]
        .drop_duplicates(structure_scan_key)
        .copy()
    )

    structure_ms2["scan_rank"] = (
        structure_ms2
        .groupby(feature_scan_key)["fragmenter_score"]
        .rank(ascending=False, method="average")
    )

    structure_ms2["n_structures_evaluated"] = (
        structure_ms2
        .groupby(feature_scan_key)["InChIKey"]
        .transform("nunique")
    )

    structure_counts = (
        structure_candidates
        .groupby(feature_key)
        .size()
        .reset_index(name="n_total_structures")
    )

    structure_ms2 = structure_ms2.merge(
        structure_counts,
        on=feature_key,
        validate="many_to_one"
    )

    structure_ms2["shared_spectrum"] = (
        structure_ms2["n_structures_evaluated"]
        == structure_ms2["n_total_structures"]
    )

    ranking_summary = (
        structure_ms2.loc[structure_ms2["shared_spectrum"]]
        .groupby(structure_key, as_index=False)
        .agg(
            mean_ms2_rank=("scan_rank", "mean"),
            n_ranked_scans=("ms2_scan_id", "nunique"),
            median_fragmenter_score=("fragmenter_score", "median"),
            median_matched_fragments=("fragments_within_20ppm", "median"),
            median_intensity_pct=("fragment_intensity_pct", "median"),
            median_fragment_error=("median_fragment_error_ppm", "median")
        )
    )

    ranked_candidates = structure_candidates.merge(
        ranking_summary,
        on=structure_key,
        how="left",
        validate="one_to_one"
    )

    ranked_candidates["ms2_rank"] = (
        ranked_candidates
        .groupby(feature_key)["mean_ms2_rank"]
        .rank(ascending=True, method="min")
        .astype("Int64")
    )

    ranked_candidates = ranked_candidates.sort_values(
        ["feature_id", "ms2_rank"]
    ).reset_index(drop=True)

    evidence_tables = {
        "ms1_assessment": ms1_assessment,
        "ms2_assessment": ms2_assessment,
        "feature_summary": feature_summary.reset_index(),
        "peak_features": peak_features,
        "ms2_features": ms2_features,
        "structure_candidates": structure_candidates,
        "structure_ms2": structure_ms2,
        "ranked_candidates": ranked_candidates,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        existing = [name for name in evidence_tables if (output_dir / f"{name}.csv").exists()]
        if existing:
            raise FileExistsError(f"Existing evidence outputs: {existing}")
        for name, df in evidence_tables.items():
            df.to_csv(output_dir / f"{name}.csv", index=False)
    return evidence_tables
