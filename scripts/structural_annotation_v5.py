"""整合精确质量、理论碎片、实验谱库及文献诊断离子。"""

from pathlib import Path
import zipfile
import re
import pickle
import pandas as pd
import numpy as np

ANNOTATION_VERSION = "5.0"
feature_key = ["sample_id", "feature_id"]
structure_key = feature_key + ["InChIKey"]


def get_massbank_field(record, field):

    for line in record.splitlines():

        if line.startswith(field):
            return line[len(field):].strip()

    return None


def parse_massbank_peaks(record):

    peaks = []
    reading_peaks = False

    for line in record.splitlines():

        if line.startswith("PK$PEAK:"):
            reading_peaks = True
            continue

        if reading_peaks:

            if line.strip() == "//":
                break

            fields = line.split()

            if len(fields) >= 2:
                try:
                    peaks.append([
                        float(fields[0]),
                        float(fields[1])
                    ])
                except ValueError:
                    continue

    if not peaks:
        return np.array([]), np.array([])

    peaks = np.asarray(peaks)

    return peaks[:, 0], peaks[:, 1]


def spectral_cosine(
    exp_mz, exp_int,
    ref_mz, ref_int,
    precursor_mz,
    ppm=20
):

    exp_mask = (
        np.isfinite(exp_mz)
        & np.isfinite(exp_int)
        & (exp_mz > 0)
        & (exp_int > 0)
        & (exp_mz < precursor_mz - 0.5)
    )

    ref_mask = (
        np.isfinite(ref_mz)
        & np.isfinite(ref_int)
        & (ref_mz > 0)
        & (ref_int > 0)
        & (ref_mz < precursor_mz - 0.5)
    )

    exp_mz, exp_int = exp_mz[exp_mask], exp_int[exp_mask]
    ref_mz, ref_int = ref_mz[ref_mask], ref_int[ref_mask]

    if len(exp_mz) == 0 or len(ref_mz) == 0:
        return np.nan, 0

    exp_int = exp_int / np.linalg.norm(exp_int)
    ref_int = ref_int / np.linalg.norm(ref_int)

    errors = (
        np.abs(exp_mz[:, None] - ref_mz[None, :])
        / ref_mz[None, :]
        * 1e6
    )

    exp_idx, ref_idx = np.where(errors <= ppm)

    if len(exp_idx) == 0:
        return 0.0, 0

    products = exp_int[exp_idx] * ref_int[ref_idx]

    # 按强度乘积降序进行一对一匹配。
    order = np.argsort(-products)

    used_exp = set()
    used_ref = set()

    score = 0.0
    matched_peaks = 0

    for k in order:

        i, j = exp_idx[k], ref_idx[k]

        if i in used_exp or j in used_ref:
            continue

        score += products[k]

        used_exp.add(i)
        used_ref.add(j)

        matched_peaks += 1

    return min(float(score), 1.0), matched_peaks


def build_massbank_index(massbank_path, suspect_inchikeys):
    """Scan the archive once for both ion modes and all relevant structures."""
    MASSBANK_PATH = Path(massbank_path)
    candidate_connectivity = {str(k).strip().upper().split("-")[0] for k in suspect_inchikeys if pd.notna(k)}
    if not candidate_connectivity:
        raise ValueError("No suspect InChIKeys supplied")
    if MASSBANK_PATH.suffix.lower() == ".pkl":
        with MASSBANK_PATH.open("rb") as f:
            cache = pickle.load(f)
        refs = pd.DataFrame(cache["spectra"]).copy()
        required = {"accession", "source", "reference_name", "reference_InChIKey",
                    "connectivity_key", "precursor_mz", "precursor_type",
                    "instrument_type", "collision_energy", "ion_mode", "peaks"}
        if missing := required - set(refs.columns):
            raise ValueError(f"Integrated library missing columns: {sorted(missing)}")
        refs["ion_mode"] = refs["ion_mode"].astype(str).str.strip().str.upper().map(
            {"POS":"POSITIVE", "NEG":"NEGATIVE", "POSITIVE":"POSITIVE",
             "NEGATIVE":"NEGATIVE", "+":"POSITIVE", "-":"NEGATIVE"})
        refs["reference_InChIKey"] = refs["reference_InChIKey"].astype(str).str.strip().str.upper()
        refs["connectivity_key"] = refs["connectivity_key"].astype(str).str.strip().str.upper()
        refs["precursor_mz"] = pd.to_numeric(refs["precursor_mz"], errors="coerce")
        print("Integrated library spectra:", len(refs))
        refs = refs.loc[refs["connectivity_key"].isin(candidate_connectivity)].copy()
        refs = refs.reset_index(drop=True)
        refs["archive_path"] = [f"cache:{i}" for i in range(len(refs))]
        refs["peaks"] = refs["peaks"].map(lambda v: np.asarray(v, dtype=float))
        for row in refs.itertuples(index=False):
            if row.peaks.ndim != 2 or row.peaks.shape[1] != 2 or len(row.peaks) == 0:
                raise ValueError(f"Invalid peak array: {row.accession}")
        refs["fragment_mz"] = refs["peaks"].map(lambda v: v[:, 0])
        refs["fragment_intensity"] = refs["peaks"].map(lambda v: v[:, 1])
        return refs.drop(columns="peaks")
    reference_records = []

    inchikey_pattern = re.compile(
        r"^CH\$LINK:\s+INCHIKEY\s+"
        r"([A-Z]{14}-[A-Z]{10}-[A-Z])",
        re.MULTILINE
    )

    with zipfile.ZipFile(MASSBANK_PATH) as archive:

        record_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".txt")
        ]

        for file_name in record_files:

            record = archive.read(file_name).decode(
                "utf-8",
                errors="replace"
            )

            key_match = inchikey_pattern.search(record)

            if key_match is None:
                continue

            reference_key = key_match.group(1)
            connectivity = reference_key.split("-")[0]

            if connectivity not in candidate_connectivity:
                continue

            ms_type = get_massbank_field(
                record,
                "AC$MASS_SPECTROMETRY: MS_TYPE "
            )

            if ms_type != "MS2":
                continue

            polarity = get_massbank_field(
                record,
                "AC$MASS_SPECTROMETRY: ION_MODE "
            )

            if polarity not in {"POSITIVE", "NEGATIVE"}:
                continue

            reference_records.append({
                "source": "MassBank",
                "accession": get_massbank_field(
                    record, "ACCESSION:"
                ),
                "reference_name": get_massbank_field(
                    record, "CH$NAME:"
                ),
                "reference_InChIKey": reference_key,
                "connectivity_key": connectivity,
                "precursor_mz": get_massbank_field(
                    record,
                    "MS$FOCUSED_ION: PRECURSOR_M/Z "
                ),
                "precursor_type": (
                    get_massbank_field(
                        record,
                        "MS$FOCUSED_ION: PRECURSOR_TYPE "
                    )
                    or get_massbank_field(
                        record,
                        "MS$FOCUSED_ION: ION_TYPE "
                    )
                ),
                "instrument_type": get_massbank_field(
                    record, "AC$INSTRUMENT_TYPE:"
                ),
                "collision_energy": get_massbank_field(
                    record,
                    "AC$MASS_SPECTROMETRY: COLLISION_ENERGY "
                ),
                "ion_mode": polarity,
                "archive_path": file_name
            })

    reference_columns = [
        "accession",
        "source",
        "reference_name",
        "reference_InChIKey",
        "connectivity_key",
        "precursor_mz",
        "precursor_type",
        "instrument_type",
        "collision_energy",
        "ion_mode",
        "archive_path"
    ]

    massbank_references = pd.DataFrame(
        reference_records,
        columns=reference_columns
    )

    massbank_references["precursor_mz"] = pd.to_numeric(
        massbank_references["precursor_mz"],
        errors="coerce"
    )

    massbank_references = massbank_references.drop_duplicates(
        ["accession", "ion_mode"]
    ).reset_index(drop=True)

    print("\nRetrieved reference spectra:", len(massbank_references))

    print(
        "Unique reference structures:",
        massbank_references["reference_InChIKey"].nunique()
    )

    return massbank_references


def build_parent_mapping(parent_path):
    """Use the explicitly selected, current parent workbook."""
    from rdkit import Chem
    from rdkit.Chem import inchi
    parent_db = pd.read_excel(parent_path)
    def smiles_to_inchikey(smiles):

        if pd.isna(smiles):
            return None

        mol = Chem.MolFromSmiles(str(smiles))

        if mol is None:
            return None

        return inchi.MolToInchiKey(mol)

    smiles_col = next(
        col for col in parent_db.columns
        if str(col).strip().lower() == "smiles"
    )

    parent_db["InChIKey"] = (
        parent_db[smiles_col].apply(smiles_to_inchikey)
    )

    assert parent_db["InChIKey"].notna().all()

    parent_mapping = (
        parent_db
        .groupby("InChIKey")["Name"]
        .agg(lambda x: "; ".join(sorted(set(x.astype(str)))))
    )

    return parent_mapping


def annotate_sample(evidence_results, blank_results, sample_id, sample_mzml_path, ion_mode, massbank_path, massbank_index, parent_mapping, output_dir=None):
    """Integrate evidence and return feature-level annotations plus auditable intermediate tables."""
    MODE = str(ion_mode).upper()
    if MODE not in ("POS", "NEG"):
        raise ValueError(f"Invalid ion mode: {MODE}")
    MASSBANK_PATH = Path(massbank_path)
    SAMPLE_MZML = Path(sample_mzml_path)
    for p in (MASSBANK_PATH, SAMPLE_MZML):
        if not p.is_file():
            raise FileNotFoundError(p)
    if SAMPLE_MZML.stem != sample_id:
        raise ValueError("Sample ID and mzML filename do not match")
    peak_features = evidence_results["peak_features"].copy()
    ms2_features = evidence_results["ms2_features"].copy()
    structure_ms2 = evidence_results["structure_ms2"].copy()
    ranked_candidates_blank = blank_results["ranked_candidates_blank"].copy()
    primary_candidates = blank_results["primary_candidates"].copy()
    extended_candidates = blank_results["extended_candidates"].copy()
    for df in (peak_features, ms2_features, structure_ms2, ranked_candidates_blank, primary_candidates, extended_candidates):
        for k in structure_key:
            df[k] = df[k].astype("string")
        if df[structure_key].isna().any().any() or not df["sample_id"].eq(sample_id).all():
            raise ValueError("Invalid sample or structure keys")
    for df in (ranked_candidates_blank, primary_candidates, extended_candidates):
        if df.duplicated(structure_key).any():
            raise ValueError("Duplicate feature-structure records")
    for df, cols in [(peak_features, ["mass_error_ppm", "closest_error_ppm", "ratio_5ppm", "signal_10ppm_pct", "diff_M1_pp", "diff_M2_pp", "error_M1_pct", "error_M2_pct"]), (structure_ms2, ["fragments_within_20ppm", "fragmenter_score", "fragment_intensity_pct", "median_fragment_error_ppm"])]:
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    PRECURSOR_PPM = 5
    FRAGMENT_PPM = 20
    EXPECTED_ADDUCT = {"POS": "[M+H]+", "NEG": "[M-H]-"}[MODE]
    massbank_references = massbank_index.loc[massbank_index["ion_mode"].eq({"POS":"POSITIVE", "NEG":"NEGATIVE"}[MODE])].copy()

    ms1_data = peak_features.copy()

    ms1_data["abs_mass_error_ppm"] = (
        ms1_data["mass_error_ppm"].abs()
    )

    ms1_data["abs_closest_error_ppm"] = (
        ms1_data["closest_error_ppm"].abs()
    )

    ms1_summary = (
        ms1_data
        .groupby(structure_key, as_index=False)
        .agg(
            median_mass_error_ppm=("abs_mass_error_ppm", "median"),
            median_closest_error_ppm=("abs_closest_error_ppm", "median"),
            median_ratio_5ppm=("ratio_5ppm", "median"),
            median_signal_10ppm_pct=("signal_10ppm_pct", "median"),
            median_M1_diff_pp=("diff_M1_pp", "median"),
            median_M2_diff_pp=("diff_M2_pp", "median"),
            median_M1_error_pct=("error_M1_pct", "median"),
            median_M2_error_pct=("error_M2_pct", "median")
        )
    )

    ms2_data = structure_ms2.copy()

    ms2_data["has_matched_fragments"] = (
        ms2_data["fragments_within_20ppm"].gt(0)
    )

    ms2_absolute_summary = (
        ms2_data
        .groupby(structure_key, as_index=False)
        .agg(
            n_valid_ms2=("ms2_scan_id", "nunique"),
            n_matched_ms2=("has_matched_fragments", "sum"),
            all_ms2_median_score=("fragmenter_score", "median"),
            all_ms2_median_fragments=("fragments_within_20ppm", "median"),
            all_ms2_median_intensity=("fragment_intensity_pct", "median"),
            all_ms2_median_error=("median_fragment_error_ppm", "median")
        )
    )

    integrated_candidates = (
        ranked_candidates_blank
        .merge(
            ms1_summary,
            on=structure_key,
            how="left",
            validate="one_to_one"
        )
        .merge(
            ms2_absolute_summary,
            on=structure_key,
            how="left",
            validate="one_to_one"
        )
    )

    count_columns = ["n_valid_ms2", "n_matched_ms2"]

    integrated_candidates[count_columns] = (
        integrated_candidates[count_columns]
        .fillna(0)
        .astype(int)
    )

    integrated_primary = integrated_candidates.loc[
        integrated_candidates["blank_decision"].eq("retained")
    ].copy()

    integrated_extended = integrated_candidates.loc[
        integrated_candidates["blank_decision"].isin(
            ["retained", "review_required"]
        )
    ].copy()

    assert len(integrated_candidates) == len(ranked_candidates_blank)
    assert len(integrated_primary) == len(primary_candidates)
    assert len(integrated_extended) == len(extended_candidates)

    assert not integrated_candidates.duplicated(structure_key).any()

    assert (
        integrated_candidates["n_matched_ms2"]
        <= integrated_candidates["n_valid_ms2"]
    ).all()

    annotation_candidates = integrated_primary.copy()

    feature_records = []

    for keys, group in annotation_candidates.groupby(feature_key):

        n_structures = len(group)
        n_ranked = group["ms2_rank"].notna().sum()

        top = group.loc[group["ms2_rank"].eq(1)]
        n_top = len(top)

        if n_structures == 1:
            competition_status = "single_candidate"

        elif n_ranked < n_structures or n_top == 0:
            competition_status = "unresolved"

        elif n_top == 1:
            competition_status = "unique_top"

        else:
            competition_status = "tied_top"

        feature_records.append({
            "sample_id": keys[0],
            "feature_id": keys[1],
            "target_mz": group["target_mz"].median(),
            "rt_min": group["rt_min"].median(),
            "n_structures": n_structures,
            "n_ranked_structures": n_ranked,
            "n_top_structures": n_top,
            "competition_status": competition_status
        })

    competition_summary = pd.DataFrame(feature_records, columns=feature_key + ["target_mz", "rt_min", "n_structures", "n_ranked_structures", "n_top_structures", "competition_status"])

    annotation_candidates = annotation_candidates.merge(
        competition_summary[
            feature_key + [
                "n_structures",
                "n_ranked_structures",
                "n_top_structures",
                "competition_status"
            ]
        ],
        on=feature_key,
        how="left",
        validate="many_to_one"
    )

    # 排序不作为排除条件。
    assert len(annotation_candidates) == len(integrated_primary)
    absolute_evidence = annotation_candidates.copy()

    absolute_evidence["ms2_evidence_status"] = np.select(
        [
            absolute_evidence["n_valid_ms2"].eq(0).to_numpy(dtype=bool, na_value=False),
            absolute_evidence["n_matched_ms2"].eq(0).to_numpy(dtype=bool, na_value=False),
            absolute_evidence["n_matched_ms2"].lt(
                absolute_evidence["n_valid_ms2"]
            ).to_numpy(dtype=bool, na_value=False)
        ],
        [
            "no_valid_ms2",
            "no_matched_fragments",
            "partially_matched_scans"
        ],
        default="all_scans_matched"
    )

    MS1_TOLERANCE_PPM = 5
    MIN_MATCHED_FRAGMENTS = 3

    annotations = absolute_evidence.copy()

    mass_supported = (
        annotations["median_mass_error_ppm"]
        .le(MS1_TOLERANCE_PPM)
    )

    fragment_supported = (
        annotations["n_valid_ms2"].gt(0)
        & annotations["all_ms2_median_fragments"].ge(
            MIN_MATCHED_FRAGMENTS
        )
    )
    annotations["identification_level"] = pd.Series(
        pd.NA,
        index=annotations.index,
        dtype="string"
    )

    annotations.loc[
        mass_supported,
        "identification_level"
    ] = "5"

    annotations.loc[
        mass_supported & fragment_supported,
        "identification_level"
    ] = "3"

    annotations["identification_note"] = np.select(
        [
            (mass_supported & fragment_supported
            & annotations["competition_status"].eq("tied_top")).to_numpy(dtype=bool, na_value=False),

            (mass_supported & fragment_supported).to_numpy(dtype=bool, na_value=False),

            mass_supported.to_numpy(dtype=bool, na_value=False)
        ],
        [
            "Tentative candidates; unresolved structural ambiguity",

            "Tentative structure; spectral review pending",

            "Accurate mass only; formula not unequivocally assigned"
        ],
        default="Precursor mass accuracy requires review"
    )

    library_hits = integrated_primary[
        structure_key + ["candidate_names", "target_mz"]
    ].copy()

    library_hits["connectivity_key"] = (
        library_hits["InChIKey"].str.split("-").str[0]
    )

    library_hits = library_hits.merge(
        massbank_references,
        on="connectivity_key",
        how="inner"
    )

    library_hits["exact_inchikey_match"] = (
        library_hits["InChIKey"]
        == library_hits["reference_InChIKey"]
    )

    library_hits["precursor_difference_ppm"] = (
        (
            library_hits["precursor_mz"]
            - library_hits["target_mz"]
        ).abs()
        / library_hits["target_mz"]
        * 1e6
    )

    compatible_hits = library_hits.loc[
        library_hits["precursor_type"]
        .fillna("")
        .str.replace(" ", "", regex=False)
        .eq(EXPECTED_ADDUCT)
        & library_hits["precursor_difference_ppm"].le(
            PRECURSOR_PPM
        )
    ].copy()

    print("Compatible reference pairs:", len(compatible_hits))

    scan_links = ms2_features[
        structure_key + [
            "ms2_scan_id",
            "collision_energy"
        ]
    ].drop_duplicates(
        structure_key + ["ms2_scan_id"]
    )

    matching_pairs = compatible_hits.merge(
        scan_links.rename(columns={
            "collision_energy": "experimental_ce"
        }),
        on=structure_key,
        how="inner"
    )

    required_scans = set(matching_pairs["ms2_scan_id"])

    print("Experimental MS2 scans required:", len(required_scans))

    experimental_spectra = {}

    if required_scans:
        from pyteomics import mzml
        with mzml.PreIndexedMzML(str(SAMPLE_MZML)) as reader:
            for scan in sorted(required_scans):
                spectrum = reader[scan]

                scan_id = spectrum["id"]

                if (
                    spectrum["ms level"] == 2
                    and scan_id in required_scans
                ):
                    experimental_spectra[scan_id] = (
                        np.asarray(spectrum["m/z array"]),
                        np.asarray(spectrum["intensity array"])
                    )

                if len(experimental_spectra) == len(required_scans):
                    break

    assert set(experimental_spectra) == required_scans, (
        "Some experimental scan IDs could not be retrieved."
    )

    print("Experimental spectra retrieved:", len(experimental_spectra))

    reference_spectra = {}

    if {"fragment_mz", "fragment_intensity"}.issubset(massbank_references.columns):
        for row in massbank_references.loc[
            massbank_references["archive_path"].isin(matching_pairs["archive_path"])
        ].itertuples(index=False):
            reference_spectra[row.archive_path] = (row.fragment_mz, row.fragment_intensity)
    else:
        with zipfile.ZipFile(MASSBANK_PATH) as archive:
            for path in matching_pairs["archive_path"].unique():
                record = archive.read(path).decode("utf-8", errors="replace")
                reference_spectra[path] = parse_massbank_peaks(record)

    print("Reference spectra loaded:", len(reference_spectra))

    match_results = []

    for row in matching_pairs.itertuples(index=False):

        exp_mz, exp_int = experimental_spectra[row.ms2_scan_id]
        ref_mz, ref_int = reference_spectra[row.archive_path]

        score, matched_peaks = spectral_cosine(
            exp_mz,
            exp_int,
            ref_mz,
            ref_int,
            precursor_mz=row.target_mz,
            ppm=FRAGMENT_PPM
        )

        match_results.append({
            "sample_id": row.sample_id,
            "feature_id": row.feature_id,
            "InChIKey": row.InChIKey,
            "candidate_names": row.candidate_names,
            "reference_name": row.reference_name,
            "reference_InChIKey": row.reference_InChIKey,
            "exact_inchikey_match": row.exact_inchikey_match,
            "library_accession": row.accession,
            "library_source": row.source,
            "library_similarity": score,
            "library_matched_peaks": matched_peaks,
            "ms2_scan_id": row.ms2_scan_id,
            "experimental_ce": row.experimental_ce,
            "reference_ce": row.collision_energy,
            "instrument_type": row.instrument_type,
            "precursor_difference_ppm": row.precursor_difference_ppm
        })

    match_columns = structure_key + [
        "candidate_names",
        "reference_name",
        "reference_InChIKey",
        "exact_inchikey_match",
        "library_accession",
        "library_source",
        "library_similarity",
        "library_matched_peaks",
        "ms2_scan_id",
        "experimental_ce",
        "reference_ce",
        "instrument_type",
        "precursor_difference_ppm"
    ]

    library_matches = pd.DataFrame(
        match_results,
        columns=match_columns
    )

    best_library_matches = (
        library_matches
        .loc[lambda df: df["library_similarity"].ge(0.7) & df["library_matched_peaks"].ge(2)]
        .sort_values(
            ["library_similarity", "library_matched_peaks"],
            ascending=[False, False]
        )
        .drop_duplicates(structure_key)
        .reset_index(drop=True)
    )

    integrated_primary["parent_standard_name"] = integrated_primary["InChIKey"].map(parent_mapping)
    annotations["parent_standard_name"] = annotations["InChIKey"].map(parent_mapping)
    parent_overlap = integrated_primary.loc[integrated_primary["parent_standard_name"].notna()].copy()

    is_leading = (
        annotations["competition_status"].isin(["single_candidate", "unresolved"])
        | annotations["ms2_rank"].eq(1)
    )

    final_pool = integrated_primary.merge(
        annotations[
            structure_key + [
                "identification_level",
                "identification_note"
            ]
        ].assign(is_leading=is_leading),
        on=structure_key,
        how="left",
        validate="one_to_one"
    )

    library_columns = [
        "library_accession",
        "library_source",
        "library_similarity",
        "library_matched_peaks",
        "exact_inchikey_match"
    ]

    final_pool = final_pool.merge(
        best_library_matches[structure_key + library_columns],
        on=structure_key,
        how="left",
        validate="one_to_one"
    )

    exact_supported = (
        final_pool["median_mass_error_ppm"].le(MS1_TOLERANCE_PPM)
        & final_pool["library_similarity"].ge(0.7)
        & final_pool["library_matched_peaks"].ge(2)
        & final_pool["exact_inchikey_match"].eq(True)
    ).fillna(False)
    final_pool.loc[exact_supported, "identification_level"] = "2"
    final_pool.loc[exact_supported, "identification_note"] = "Qualifying exact experimental library match"

    manual_confirmations = {}

    final_pool["manually_reviewed"] = False

    for (feature_id, inchikey), (level, note) in (
        manual_confirmations.items()
    ):

        mask = (
            final_pool["feature_id"].eq(feature_id)
            & final_pool["InChIKey"].eq(inchikey)
        )

        assert mask.sum() == 1
        assert level in ["1", "2", "2b", "3", "4", "5"]

        final_pool.loc[mask, "identification_level"] = level
        final_pool.loc[mask, "identification_note"] = note
        final_pool.loc[mask, "manually_reviewed"] = True

    for idx, row in final_pool.iterrows():

        notes = []

        if pd.notna(row["identification_note"]):
            notes.append(str(row["identification_note"]))

        if pd.notna(row["parent_standard_name"]):
            notes.append(
                f"Reference standard available: "
                f"{row['parent_standard_name']}"
            )

        final_pool.loc[idx, "identification_note"] = (
            "; ".join(notes)
        )

    selection_pool = final_pool.copy()

    level_order = {
        "1": 1,
        "2": 2,
        "2b": 2,
        "3": 3,
        "4": 4,
        "5": 5
    }

    selection_pool["level_order"] = (
        selection_pool["identification_level"]
        .map(level_order)
        .fillna(99)
    )

    final_records = []

    for _, group in selection_pool.groupby(feature_key):

        best = group.loc[
            group["level_order"].eq(group["level_order"].min())
        ]

        record = best.iloc[0].to_dict()

        if len(best) > 1:

            record["candidate_names"] = " | ".join(
                best["candidate_names"].astype(str).unique()
            )

            record["possible_parents"] = " | ".join(
                best["possible_parents"].dropna().astype(str).unique()
            )

            record["identification_note"] = (
                "Unresolved structural ambiguity; "
                "candidate InChIKeys: "
                + " | ".join(best["InChIKey"].astype(str))
            )

            if pd.notna(record["identification_level"]) and record["identification_level"] in ("2", "2b"):
                record["identification_level"] = "3"
            record["InChIKey"] = pd.NA

            if best["formula"].nunique() != 1:
                record["formula"] = pd.NA

            for col in library_columns + [
                "parent_standard_name",
                "median_mass_error_ppm",
                "all_ms2_median_fragments",
                "all_ms2_median_score"
            ]:
                record[col] = pd.NA

        standard_names = final_pool.loc[
            final_pool["feature_id"].eq(record["feature_id"]),
            "parent_standard_name"
        ].dropna().unique()

        if len(standard_names) > 0:
            record["identification_note"] += (
                "; Standard candidate(s) for this feature: "
                + " | ".join(standard_names)
            )

        final_records.append(record)

    final_columns = [
        "sample_id",
        "feature_id",
        "candidate_names",
        "possible_parents",
        "InChIKey",
        "formula",
        "target_mz",
        "rt_min",
        "median_mass_error_ppm",
        "all_ms2_median_fragments",
        "all_ms2_median_score",
        "ms2_rank",
        "parent_standard_name",
        "library_accession",
        "library_source",
        "library_similarity",
        "library_matched_peaks",
        "identification_level",
        "identification_note"
    ]

    final_annotations = (
        pd.DataFrame(final_records).reindex(columns=final_columns)
        .sort_values(["identification_level", "feature_id"])
        .reset_index(drop=True)
    )

    assert not final_annotations.duplicated(feature_key).any()

    assert len(final_annotations) == (
        integrated_primary[feature_key]
        .drop_duplicates().shape[0]
    )

    outputs = {
        "integrated_candidates": integrated_candidates,
        "competition_summary": competition_summary,
        "preliminary_annotations": annotations,
        "best_library_matches": best_library_matches,
        "parent_overlap": parent_overlap,
        "final_candidate_pool": final_pool,
        "final_annotations": final_annotations,
    }
    if output_dir is not None:
        dest = Path(output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        if any((dest / f"{k}.csv").exists() for k in outputs):
            raise FileExistsError(f"Existing annotation output in {dest}")
        for name, df in outputs.items():
            df.to_csv(dest / f"{name}.csv", index=False, encoding="utf-8-sig")
    return outputs

from pathlib import Path as _V5Path
import numpy as _v5np
import pandas as _v5pd

ANNOTATION_VERSION = "5.0"
_annotate_sample_b = annotate_sample

S9_LEVEL_RANK = {"1": 1, "2": 2, "2b": 2, "3": 3,
                 "4": 4, "5": 4, "4-5": 4, "4–5": 4,
                 "unassigned": 5}
S9_KEYS = ["sample_id", "feature_id", "InChIKey"]
S9_COLUMNS = S9_KEYS + [
    "S9_name", "S9_source_row", "S9_source_level", "S9_fragments",
    "S9_n_matched", "S9_match_ratio", "S9_scan_id",
    "S9_precursor_error_ppm", "S9_candidate_count", "S9_proposed_level",
    "S9_old_level", "S9_final_level", "S9_upgraded"
]


def _s9_rank(level):
    if _v5pd.isna(level):
        return 5
    return S9_LEVEL_RANK.get(str(level).strip().lower(), 5)


def _s9_reference_rows(path):
    ref = _v5pd.read_csv(path)
    mask = (ref["qc_status"].eq("pass") & ref["ion_mode"].eq("POS")
            & ref["adduct"].eq("[M+H]+")
            & _v5pd.to_numeric(ref["source_level"], errors="coerce").isin([1, 2]))
    lookup = {}
    for row in ref.loc[mask].itertuples(index=False):
        try:
            fr = tuple(sorted(set(round(float(x.strip()), 5)
                                  for x in str(row.fragment_mz).split(";"))))
            precursor = float(row.calculated_precursor_mz)
        except (ValueError, TypeError):
            continue
        if (len(fr) < 2 or len(fr) != int(row.n_fragments)
                or not all(_v5np.isfinite(fr)) or min(fr) <= 0
                or not _v5np.isfinite(precursor) or precursor <= 0):
            continue
        lookup.setdefault(str(row.inchikey), []).append((row, fr, precursor))
    return lookup


def _s9_ppm(observed, target):
    return abs(float(observed) - float(target)) / float(target) * 1e6


def _s9_full_match(exp_mz, fragments):
    """One observed peak may match at most one reference fragment."""
    ref = _v5np.asarray(fragments, dtype=float)
    exp = _v5np.asarray(exp_mz, dtype=float)
    if not len(exp) or not len(ref):
        return False
    errors = _v5np.abs(exp[:, None] - ref[None, :]) / ref[None, :] * 1e6
    ei, ri = _v5np.where(errors <= 20)
    order = _v5np.argsort(errors[ei, ri], kind="stable")
    used_exp, used_ref = set(), set()
    for k in order:
        i, j = int(ei[k]), int(ri[k])
        if i not in used_exp and j not in used_ref:
            used_exp.add(i)
            used_ref.add(j)
    return len(used_ref) == len(ref)


def _s9_scan_arrays(mzml_path, scan_ids):
    from pyteomics import mzml
    scans = {}
    remaining = set(scan_ids)
    if not remaining:
        return scans
    with mzml.PreIndexedMzML(str(mzml_path)) as reader:
        for scan_id in sorted(remaining):
            scan = reader[scan_id]
            sid = str(scan.get("id", ""))
            if sid not in remaining:
                continue
            remaining.remove(sid)
            if scan.get("ms level") == 2:
                values = [float(i["selected ion m/z"])
                          for p in scan.get("precursorList", {}).get("precursor", [])
                          for i in p.get("selectedIonList", {}).get("selectedIon", [])
                          if "selected ion m/z" in i]
                if len(values) == 1 and _v5np.isfinite(values[0]):
                    m = _v5np.asarray(scan["m/z array"], dtype=float)
                    inten = _v5np.asarray(scan["intensity array"], dtype=float)
                    valid = (_v5np.isfinite(m) & _v5np.isfinite(inten)
                             & (m > 0) & (inten > 0))
                    scans[sid] = (values[0], m[valid])
            if not remaining:
                break
    if remaining:
        raise ValueError(f"S9: {len(remaining)} linked MS2 scans not found in mzML")
    return scans


def _apply_s9(result, evidence_results, blank_results, sample_mzml_path,
              ion_mode, s9_path):
    pool = result["final_candidate_pool"].copy()
    final = result["final_annotations"].copy()
    if pool.duplicated(S9_KEYS).any():
        raise ValueError("V5 expects one row per sample/feature/structure in candidate pool")
    if final.duplicated(S9_KEYS[:2]).any():
        raise ValueError("V5 expects one final row per sample/feature")
    if str(ion_mode).upper() not in {"POS", "POSITIVE", "ESI+", "+"}:
        result["s9_matches"] = _v5pd.DataFrame(columns=S9_COLUMNS)
        return result

    lookup = _s9_reference_rows(s9_path)
    # S9 升级要求空白后仅一个候选结构。
    retained = blank_results["primary_candidates"].copy()
    candidate_counts = retained.groupby(S9_KEYS[:2])["InChIKey"].nunique()
    pool_keys = pool[S9_KEYS].copy()
    for df in (pool_keys, retained):
        for k in S9_KEYS:
            df[k] = df[k].astype("string")
    mass_ok = _v5pd.to_numeric(pool["median_mass_error_ppm"], errors="coerce").abs().le(5)
    candidate_rows = pool.loc[mass_ok & pool["InChIKey"].isin(lookup),
                              S9_KEYS + ["target_mz"]].copy()
    for k in S9_KEYS:
        candidate_rows[k] = candidate_rows[k].astype("string")
    links = evidence_results["ms2_features"][S9_KEYS + ["ms2_scan_id"]].copy()
    for k in S9_KEYS + ["ms2_scan_id"]:
        links[k] = links[k].astype("string")
    links = links.dropna(subset=S9_KEYS + ["ms2_scan_id"]).drop_duplicates()
    work = candidate_rows.merge(links, on=S9_KEYS, how="inner")
    scans = _s9_scan_arrays(sample_mzml_path, work["ms2_scan_id"].unique())
    hits = []
    for row in work.itertuples(index=False):
        target = float(row.target_mz)
        if not _v5np.isfinite(target) or target <= 0:
            continue
        actual = scans.get(str(row.ms2_scan_id))
        if actual is None:
            continue
        precursor, exp_mz = actual
        p_error = _s9_ppm(precursor, target)
        if p_error > 10:
            continue
        exp_mz = exp_mz[exp_mz < target - 0.5]
        for ref, fragments, ref_precursor in lookup[str(row.InChIKey)]:
            if _s9_ppm(target, ref_precursor) > 5:
                continue
            if not _s9_full_match(exp_mz, fragments):
                continue
            n = int(candidate_counts.get((row.sample_id, row.feature_id), 0))
            proposed = "2" if n == 1 else None
            hits.append(dict(sample_id=row.sample_id, feature_id=row.feature_id,
                InChIKey=row.InChIKey, S9_name=ref.compound_name,
                S9_source_row=int(ref.source_row), S9_source_level=int(ref.source_level),
                S9_fragments="; ".join(f"{x:.5f}" for x in fragments),
                S9_n_matched=len(fragments), S9_match_ratio=1.0,
                S9_scan_id=str(row.ms2_scan_id), S9_precursor_error_ppm=p_error,
                S9_candidate_count=n, S9_proposed_level=proposed))
    audit = _v5pd.DataFrame(hits)
    if audit.empty:
        result["s9_matches"] = _v5pd.DataFrame(columns=S9_COLUMNS)
        return result
    audit["_rank"] = audit["S9_proposed_level"].map(_s9_rank)
    audit = (audit.sort_values(["_rank", "S9_n_matched", "S9_precursor_error_ppm"],
                               ascending=[True, False, True])
                   .drop_duplicates(S9_KEYS).drop(columns="_rank").reset_index(drop=True))
    for c in ("S9_name", "S9_n_matched", "S9_match_ratio", "S9_fragments", "S9_scan_id"):
        if c not in pool:
            pool[c] = _v5pd.NA
        if c not in final:
            final[c] = _v5pd.NA
    audit["S9_old_level"] = _v5pd.NA
    audit["S9_final_level"] = _v5pd.NA
    audit["S9_upgraded"] = False
    for i, hit in audit.iterrows():
        pm = _v5np.ones(len(pool), dtype=bool)
        fm = _v5np.ones(len(final), dtype=bool)
        for k in S9_KEYS:
            pm &= pool[k].astype("string").eq(str(hit[k])).fillna(False).to_numpy(dtype=bool)
            fm &= final[k].astype("string").eq(str(hit[k])).fillna(False).to_numpy(dtype=bool)
        if pm.sum() != 1:
            raise ValueError("S9 candidate key missing or duplicated")
        old = pool.loc[pm, "identification_level"].iloc[0]
        audit.loc[i, "S9_old_level"] = old
        new = hit["S9_proposed_level"]
        for c in ("S9_name", "S9_n_matched", "S9_match_ratio", "S9_fragments", "S9_scan_id"):
            pool.loc[pm, c] = hit[c]
            if fm.sum() == 1:
                final.loc[fm, c] = hit[c]
        if new is not None and _s9_rank(new) < _s9_rank(old):
            feature_mask = (final["sample_id"].astype("string").eq(str(hit.sample_id))
                            & final["feature_id"].astype("string").eq(str(hit.feature_id))).fillna(False)
            if feature_mask.sum() != 1:
                raise ValueError("S9 feature key missing or duplicated")
            final_old = final.loc[feature_mask, "identification_level"].iloc[0]
            previous_key = final.loc[feature_mask, "InChIKey"].iloc[0]
            if _v5pd.notna(previous_key) and str(previous_key) != str(hit.InChIKey):
                raise ValueError("S9 unique candidate conflicts with final structure")
            if _s9_rank(new) < _s9_rank(final_old):
                for table, mask in ((pool, pm), (final, feature_mask)):
                    table.loc[mask, "identification_level"] = new
                    if "level" in table:
                        table.loc[mask, "level"] = new
                    table.loc[mask, "InChIKey"] = hit.InChIKey
                    table.loc[mask, "identification_note"] = (
                        f"Huang et al. (2026), Table S9; {hit.S9_n_matched} experimental "
                        f"fragments, 100% reference coverage; "
                        + ("complete S9 reference pattern" if new == "2" else "tentative structure"))
                    for c in ("S9_name", "S9_n_matched", "S9_match_ratio", "S9_fragments", "S9_scan_id"):
                        table.loc[mask, c] = hit[c]
                audit.loc[i, "S9_upgraded"] = True
        audit.loc[i, "S9_final_level"] = pool.loc[pm, "identification_level"].iloc[0]
    result["final_candidate_pool"] = pool
    result["final_annotations"] = final
    result["s9_matches"] = audit.reindex(columns=S9_COLUMNS)
    return result


def annotate_sample(evidence_results, blank_results, sample_id, sample_mzml_path,
                    ion_mode, library_path, massbank_index, parent_mapping,
                    output_dir=None, *, s9_path=None):
    """按结构整合实验谱与 S9 诊断离子。"""
    result = _annotate_sample_b(evidence_results, blank_results, sample_id,
                               sample_mzml_path, ion_mode, library_path,
                               massbank_index, parent_mapping, output_dir=None)
    if str(ion_mode).upper() in {"POS", "POSITIVE", "ESI+", "+"}:
        if s9_path is None:
            raise ValueError("Provide s9_path pointing to huang2026_S9_reference_fragments.csv")
    result = _apply_s9(result, evidence_results, blank_results,
                       sample_mzml_path, ion_mode, s9_path)
    if output_dir is not None:
        out = _V5Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = [out / f"{key}.csv" for key, table in result.items()
                 if isinstance(table, _v5pd.DataFrame)]
        if any(p.exists() for p in paths):
            raise FileExistsError("V5 output already exists; choose a new directory")
        for key, table in result.items():
            if isinstance(table, _v5pd.DataFrame):
                table.to_csv(out / f"{key}.csv", index=False)
    return result
