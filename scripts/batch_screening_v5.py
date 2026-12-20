"""色谱峰提取、前体关联与 MetFrag 碎片匹配。"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from pyteomics import mzml
from scipy.signal import find_peaks
BASE_PARAMS = {
    "ion_mode": "POS",
    "adduct": "[M+H]+",

    "xic_width": 0.04,

    "smooth_window": 5,
    "prominence": 200,
    "min_width": 3,

    "ppm_tol": 5,
    "ppm_marginal": 10,

    "isotope_tol": 0.01,

    "precursor_tol": 0.4,
    "ms2_precursor_ppm": 10,

    "precursor_exclusion": 0.4,
    "min_fragment_intensity_pct": 1.0,

    "metfrag_abs_tol": 0.001,
    "metfrag_rel_tol": 20,
    "metfrag_tree_depth": 2,
}
BASE_PARAMS["peak_rel_height"] = 0.95
PARAMS = BASE_PARAMS.copy()


def load_mzml_data(mzml_path):

    ms1_cache = []
    ms2_cache = []

    with mzml.MzML(str(mzml_path), use_index=False) as reader:

        for spectrum in reader:

            ms_level = spectrum["ms level"]

            if ms_level not in (1, 2):
                continue

            scan = spectrum["scanList"]["scan"][0]
            rt = scan["scan start time"]

            rt_unit = str(
                getattr(rt, "unit_info", "minute")
            ).lower()

            rt_min = float(rt)

            if rt_unit in ("second", "seconds", "s"):
                rt_min /= 60
            elif rt_unit not in ("minute", "minutes", "min"):
                raise ValueError(f"Unknown RT unit: {rt_unit}")

            if "positive scan" in spectrum:
                polarity = "POS"
            elif "negative scan" in spectrum:
                polarity = "NEG"
            else:
                polarity = None

            record = {
                "scan_id": spectrum["id"],
                "rt_min": rt_min,
                "polarity": polarity,
                "mz": np.asarray(spectrum["m/z array"]),
                "intensity": np.asarray(
                    spectrum["intensity array"]
                )
            }

            if ms_level == 1:

                ms1_cache.append(record)

            elif ms_level == 2:

                precursor_list = spectrum.get(
                    "precursorList", {}
                ).get("precursor", [])

                precursor = (
                    precursor_list[0]
                    if precursor_list else {}
                )

                selected_ions = precursor.get(
                    "selectedIonList", {}
                ).get("selectedIon", [])

                selected_ion = (
                    selected_ions[0]
                    if selected_ions else {}
                )

                isolation = precursor.get(
                    "isolationWindow", {}
                )

                activation = precursor.get(
                    "activation", {}
                )

                record.update({
                    "precursor_mz": selected_ion.get(
                        "selected ion m/z", np.nan
                    ),
                    "collision_energy": activation.get(
                        "collision energy", np.nan
                    ),
                    "isolation_target": isolation.get(
                        "isolation window target m/z", np.nan
                    ),
                    "isolation_lower": isolation.get(
                        "isolation window lower offset", np.nan
                    ),
                    "isolation_upper": isolation.get(
                        "isolation window upper offset", np.nan
                    ),
                    "parent_scan": precursor.get(
                        "spectrumRef"
                    )
                })

                ms2_cache.append(record)

    ms1_cache.sort(key=lambda x: x["rt_min"])
    ms2_cache.sort(key=lambda x: x["rt_min"])

    return ms1_cache, ms2_cache


def extract_eic(target_mz, ms1_cache, params=PARAMS):

    half_width = params["xic_width"] / 2

    mz_lower = target_mz - half_width
    mz_upper = target_mz + half_width

    rt_list = []
    intensity_list = []

    for scan in ms1_cache:

        mz_array = scan["mz"]
        intensity_array = scan["intensity"]

        mask = (
            (mz_array >= mz_lower)
            & (mz_array <= mz_upper)
        )

        intensity = intensity_array[mask].sum()

        rt_list.append(scan["rt_min"])
        intensity_list.append(intensity)

    eic = pd.DataFrame({
        "rt_min": rt_list,
        "intensity": intensity_list
    })

    return eic

from scipy.signal import peak_widths
from scipy.integrate import trapezoid

PARAMS["peak_rel_height"] = 0.95


def detect_peaks(eic, params=PARAMS):

    eic = eic.copy()

    eic["smoothed"] = (
        eic["intensity"]
        .rolling(
            window=params["smooth_window"],
            center=True,
            min_periods=1
        )
        .mean()
    )

    signal = eic["smoothed"].to_numpy()
    raw_signal = eic["intensity"].to_numpy()
    rt = eic["rt_min"].to_numpy()

    columns = [
        "peak_id", "peak_index",
        "rt_min", "rt_start", "rt_end",
        "left_idx", "right_idx",
        "raw_intensity", "smoothed_intensity",
        "prominence", "width_scans",
        "raw_area", "corrected_area"
    ]

    peaks, properties = find_peaks(
        signal,
        prominence=params["prominence"],
        width=params["min_width"]
    )

    if len(peaks) == 0:
        return pd.DataFrame(columns=columns)

    _, _, left_ips, right_ips = peak_widths(
        signal,
        peaks,
        rel_height=params["peak_rel_height"]
    )

    left_indices = np.maximum(
        np.floor(left_ips).astype(int), 0
    )

    right_indices = np.minimum(
        np.ceil(right_ips).astype(int),
        len(signal) - 1
    )

    for i in range(len(peaks) - 1):

        p1 = peaks[i]
        p2 = peaks[i + 1]

        valley = p1 + np.argmin(
            signal[p1:p2 + 1]
        )

        right_indices[i] = min(
            right_indices[i], valley
        )

        left_indices[i + 1] = max(
            left_indices[i + 1], valley
        )

    records = []

    for i, peak in enumerate(peaks):

        left = left_indices[i]
        right = right_indices[i]

        peak_rt = rt[left:right + 1]
        peak_signal = raw_signal[left:right + 1]

        rt_seconds = peak_rt * 60

        raw_area = trapezoid(
            peak_signal,
            x=rt_seconds
        )

        baseline = np.interp(
            rt_seconds,
            [rt_seconds[0], rt_seconds[-1]],
            [peak_signal[0], peak_signal[-1]]
        )

        corrected_signal = np.maximum(
            peak_signal - baseline, 0
        )

        corrected_area = trapezoid(
            corrected_signal,
            x=rt_seconds
        )

        records.append({
            "peak_id": i + 1,
            "peak_index": peak,
            "rt_min": rt[peak],
            "rt_start": rt[left],
            "rt_end": rt[right],
            "left_idx": left,
            "right_idx": right,
            "raw_intensity": raw_signal[peak],
            "smoothed_intensity": signal[peak],
            "prominence": properties["prominences"][i],
            "width_scans": properties["widths"][i],
            "raw_area": raw_area,
            "corrected_area": corrected_area
        })

    return pd.DataFrame(records, columns=columns)


def evaluate_ms1(target_mz, peaks, ms1_cache, params=PARAMS):

    half_width = params["xic_width"] / 2
    mz_lower = target_mz - half_width
    mz_upper = target_mz + half_width

    ppm_tol = params["ppm_tol"]
    ppm_marginal = params["ppm_marginal"]

    scan_records = []

    for scan in ms1_cache:

        mz_array = scan["mz"]
        intensity_array = scan["intensity"]

        errors = (mz_array - target_mz) / target_mz * 1e6

        mask_xic = (
            (mz_array >= mz_lower)
            & (mz_array <= mz_upper)
        )

        mask_5ppm = mask_xic & (np.abs(errors) < ppm_tol)
        mask_10ppm = mask_xic & (np.abs(errors) < ppm_marginal)

        observed_mz = np.nan
        mass_error_ppm = np.nan
        closest_mz = np.nan
        closest_error_ppm = np.nan

        if mask_xic.any():

            matched_mz = mz_array[mask_xic]
            matched_intensity = intensity_array[mask_xic]
            matched_errors = errors[mask_xic]

            strongest_idx = np.argmax(matched_intensity)

            observed_mz = matched_mz[strongest_idx]
            mass_error_ppm = matched_errors[strongest_idx]

            closest_idx = np.argmin(np.abs(matched_errors))

            closest_mz = matched_mz[closest_idx]
            closest_error_ppm = matched_errors[closest_idx]

        scan_records.append({
            "scan_id": scan["scan_id"],
            "rt_min": scan["rt_min"],
            "intensity": intensity_array[mask_xic].sum(),
            "observed_mz": observed_mz,
            "mass_error_ppm": mass_error_ppm,
            "closest_mz": closest_mz,
            "closest_error_ppm": closest_error_ppm,
            "matched_ions": mask_xic.sum(),
            "match_5ppm": mask_5ppm.any(),
            "match_10ppm": mask_10ppm.any(),
            "intensity_5ppm": intensity_array[mask_5ppm].sum(),
            "intensity_10ppm": intensity_array[mask_10ppm].sum()
        })

    ms1_scan_data = pd.DataFrame(scan_records)

    peak_records = []

    for peak in peaks.itertuples(index=False):

        apex = ms1_scan_data.iloc[peak.peak_index]

        segment = ms1_scan_data.iloc[
            peak.left_idx:peak.right_idx + 1
        ]

        n_scans = len(segment)
        n_matched = (segment["matched_ions"] > 0).sum()

        n_5ppm = segment["match_5ppm"].sum()
        n_10ppm = segment["match_10ppm"].sum()

        rt = segment["rt_min"].to_numpy() * 60

        area_xic = trapezoid(
            segment["intensity"], x=rt
        )

        area_10ppm = trapezoid(
            segment["intensity_10ppm"], x=rt
        )

        signal_ratio = (
            area_10ppm / area_xic * 100
            if area_xic > 0 else np.nan
        )

        peak_records.append({

            "peak_id": peak.peak_id,

            "matched_ions": apex["matched_ions"],
            "observed_mz": apex["observed_mz"],
            "mass_error_ppm": apex["mass_error_ppm"],
            "closest_mz": apex["closest_mz"],
            "closest_error_ppm": apex["closest_error_ppm"],

            "n_scans": n_scans,
            "n_matched": n_matched,
            "median_mz": segment["closest_mz"].median(),
            "median_error_ppm":
                segment["closest_error_ppm"].median(),

            "n_5ppm": n_5ppm,
            "n_10ppm": n_10ppm,
            "ratio_5ppm": n_5ppm / n_scans * 100,
            "ratio_10ppm": n_10ppm / n_scans * 100,

            "signal_10ppm_pct": signal_ratio
        })

    columns = [
        "peak_id",
        "matched_ions",
        "observed_mz",
        "mass_error_ppm",
        "closest_mz",
        "closest_error_ppm",
        "n_scans",
        "n_matched",
        "median_mz",
        "median_error_ppm",
        "n_5ppm",
        "n_10ppm",
        "ratio_5ppm",
        "ratio_10ppm",
        "signal_10ppm_pct"
    ]

    ms1_results = pd.DataFrame(
        peak_records, columns=columns
    )

    return ms1_results, ms1_scan_data

from pyteomics import mass
from functools import lru_cache


@lru_cache(maxsize=4096)
def calculate_theoretical_isotopes(formula, ion_mode):

    composition = mass.Composition(formula=formula)

    if ion_mode == "NEG":
        composition["H"] -= 1

    if ion_mode not in ("POS", "NEG"):
        raise ValueError("Invalid ion mode")

    prob = np.array([1.0, 0.0, 0.0])
    moment = np.zeros(3)

    for element, count in composition.items():

        isotopes = mass.nist_mass[element]

        natural = [
            (k, m, a)
            for k, (m, a) in isotopes.items()
            if k > 0 and a > 0
        ]

        ref_k, ref_mass, _ = max(
            natural, key=lambda x: x[2]
        )

        atom_prob = np.zeros(3)
        atom_moment = np.zeros(3)

        for k, m, abundance in natural:

            shift = k - ref_k

            if shift < 0:
                raise ValueError(
                    f"Unsupported isotope pattern: {element}"
                )

            if shift <= 2:

                atom_prob[shift] += abundance

                atom_moment[shift] += (
                    abundance * (m - ref_mass)
                )

        for _ in range(int(count)):

            moment = (
                np.convolve(moment, atom_prob)
                + np.convolve(prob, atom_moment)
            )[:3]

            prob = np.convolve(prob, atom_prob)[:3]

    mass_shifts = np.divide(
        moment,
        prob,
        out=np.full(3, np.nan),
        where=prob > 0
    )

    return pd.DataFrame({
        "isotope": ["M", "M+1", "M+2"],
        "mass_shift": mass_shifts,
        "relative_intensity": prob / prob[0] * 100
    })


def evaluate_isotopes(
    formula,
    target_mz,
    peaks,
    ms1_results,
    ms1_scan_data,
    ms1_cache,
    params=PARAMS
):

    theory = calculate_theoretical_isotopes(
        formula,
        params["ion_mode"]
    )

    shift_1 = theory.loc[1, "mass_shift"]
    shift_2 = theory.loc[2, "mass_shift"]

    theory_m1 = theory.loc[1, "relative_intensity"]
    theory_m2 = theory.loc[2, "relative_intensity"]

    tolerance = params["isotope_tol"]
    ppm_marginal = params["ppm_marginal"]

    valid_peak_ids = set(
        ms1_results.loc[
            ms1_results["n_10ppm"] > 0,
            "peak_id"
        ]
    )

    scan_to_peaks = {}

    for peak in peaks.itertuples(index=False):

        if peak.peak_id not in valid_peak_ids:
            continue

        segment = ms1_scan_data.iloc[
            peak.left_idx:peak.right_idx + 1
        ]

        valid_indices = segment.index[
            segment["match_10ppm"]
        ]

        for idx in valid_indices:

            scan_to_peaks.setdefault(
                idx, []
            ).append(peak.peak_id)

    isotope_records = []

    for idx, peak_ids in scan_to_peaks.items():

        scan = ms1_cache[idx]

        mz_array = scan["mz"]
        intensity_array = scan["intensity"]

        errors = np.abs(
            (mz_array - target_mz) / target_mz * 1e6
        )

        matched = np.where(
            errors < ppm_marginal
        )[0]

        if len(matched) == 0:
            continue

        best = matched[
            np.argmin(errors[matched])
        ]

        observed_m = mz_array[best]
        intensity_m = intensity_array[best]

        if intensity_m <= 0:
            continue

        mask_1 = (
            np.abs(mz_array - observed_m - shift_1)
            <= tolerance
        )

        mask_2 = (
            np.abs(mz_array - observed_m - shift_2)
            <= tolerance
        )

        intensity_m1 = intensity_array[mask_1].sum()
        intensity_m2 = intensity_array[mask_2].sum()

        for peak_id in peak_ids:

            isotope_records.append({
                "peak_id": peak_id,
                "M": intensity_m,
                "M1": intensity_m1,
                "M2": intensity_m2
            })

    isotope_scan_data = pd.DataFrame(
        isotope_records,
        columns=["peak_id", "M", "M1", "M2"]
    )

    records = []

    for peak_id, group in isotope_scan_data.groupby("peak_id"):

        total_m = group["M"].sum()
        total_m1 = group["M1"].sum()
        total_m2 = group["M2"].sum()

        n_m1 = (group["M1"] > 0).sum()
        n_m2 = (group["M2"] > 0).sum()

        observed_m1 = (
            total_m1 / total_m * 100
            if n_m1 > 0 else np.nan
        )

        observed_m2 = (
            total_m2 / total_m * 100
            if n_m2 > 0 else np.nan
        )

        error_m1 = (
            abs(observed_m1 - theory_m1) / theory_m1 * 100
            if theory_m1 > 0 else np.nan
        )

        error_m2 = (
            abs(observed_m2 - theory_m2) / theory_m2 * 100
            if theory_m2 > 0 else np.nan
        )

        records.append({
            "peak_id": peak_id,
            "n_isotope_scans": len(group),
            "n_M1": n_m1,
            "n_M2": n_m2,
            "theory_M1": theory_m1,
            "observed_M1": observed_m1,
            "error_M1_pct": error_m1,
            "theory_M2": theory_m2,
            "observed_M2": observed_m2,
            "error_M2_pct": error_m2
        })

    columns = [
        "peak_id",
        "n_isotope_scans",
        "n_M1",
        "n_M2",
        "theory_M1",
        "observed_M1",
        "error_M1_pct",
        "theory_M2",
        "observed_M2",
        "error_M2_pct"
    ]

    return pd.DataFrame(records, columns=columns)


def retrieve_ms2(
    target_mz,
    peaks,
    ms1_results,
    ms2_cache,
    params=PARAMS
):

    candidates = peaks.loc[
        peaks["peak_id"].isin(
            ms1_results.loc[
                ms1_results["n_10ppm"] > 0,
                "peak_id"
            ]
        )
    ]

    records = []
    spectra = {}

    for scan in ms2_cache:

        selected_mz = scan["precursor_mz"]
        isolation_mz = scan["isolation_target"]

        if np.isfinite(selected_mz):
            precursor_mz = selected_mz
            mz_source = "selected ion"

        elif np.isfinite(isolation_mz):
            precursor_mz = isolation_mz
            mz_source = "isolation target"

        else:
            continue

        mass_diff = precursor_mz - target_mz

        if abs(mass_diff) > params["precursor_tol"]:
            continue

        rt = scan["rt_min"]

        matched_peaks = candidates.loc[
            (candidates["rt_start"] <= rt)
            & (candidates["rt_end"] >= rt)
        ]

        if matched_peaks.empty:
            continue

        scan_id = scan["scan_id"]

        spectra[scan_id] = pd.DataFrame({
            "fragment_mz": scan["mz"],
            "intensity": scan["intensity"]
        })

        for peak in matched_peaks.itertuples(index=False):

            records.append({
                "peak_id": peak.peak_id,
                "ms2_scan_id": scan_id,
                "ms2_rt": rt,
                "precursor_mz": precursor_mz,
                "mz_source": mz_source,
                "precursor_error_ppm":
                    mass_diff / target_mz * 1e6,
                "isolation_mz": isolation_mz,
                "isolation_lower":
                    isolation_mz - scan["isolation_lower"],
                "isolation_upper":
                    isolation_mz + scan["isolation_upper"],
                "collision_energy": scan["collision_energy"],
                "parent_scan": scan["parent_scan"],
                "n_fragments": len(scan["mz"]),
                "tic": scan["intensity"].sum()
            })

    columns = [
        "peak_id", "ms2_scan_id", "ms2_rt",
        "precursor_mz", "mz_source",
        "precursor_error_ppm", "isolation_mz",
        "isolation_lower", "isolation_upper",
        "collision_energy", "parent_scan",
        "n_fragments", "tic"
    ]

    ms2_results = pd.DataFrame(
        records, columns=columns
    )

    # 前体质量窗口包括边界。
    ms2_valid = ms2_results.loc[
        ms2_results["precursor_error_ppm"].abs()
        <= params["ms2_precursor_ppm"]
    ].copy()

    return ms2_results, ms2_valid, spectra


def preprocess_ms2(spectrum, target_mz, params=PARAMS):

    fragments = spectrum.loc[
        spectrum["intensity"] > 0
    ].copy()

    fragments["relative_intensity"] = (
        fragments["intensity"]
        / fragments["intensity"].max() * 100
    )

    exclusion = params["precursor_exclusion"]

    fragments["is_precursor_region"] = (
        (fragments["fragment_mz"] - target_mz).abs()
        <= exclusion
    )

    fragments = fragments.sort_values(
        "intensity", ascending=False
    ).reset_index(drop=True)

    product_reference = fragments.loc[
        fragments["fragment_mz"] < target_mz - exclusion
    ].copy()

    precursor_region = fragments.loc[
        fragments["is_precursor_region"]
    ]

    residual_mz = np.nan
    residual_error_ppm = np.nan
    residual_intensity_pct = np.nan

    if not precursor_region.empty:

        residual = precursor_region.loc[
            precursor_region["intensity"].idxmax()
        ]

        residual_mz = float(residual["fragment_mz"])

        residual_error_ppm = (
            (residual_mz - target_mz)
            / target_mz * 1e6
        )

        residual_intensity_pct = (
            residual["intensity"]
            / fragments["intensity"].sum() * 100
        )

    product_reference["relative_intensity"] = (
        product_reference["intensity"]
        / product_reference["intensity"].max() * 100
    )

    fragments_clean = product_reference.loc[
        product_reference["relative_intensity"]
        >= params["min_fragment_intensity_pct"]
    ].sort_values(
        "intensity", ascending=False
    ).reset_index(drop=True)

    summary = {
        "n_original_signals": len(fragments),
        "n_product_signals": len(product_reference),
        "n_clean_fragments": len(fragments_clean),
        "residual_mz": residual_mz,
        "residual_error_ppm": residual_error_ppm,
        "residual_intensity_pct": residual_intensity_pct
    }

    return fragments_clean, product_reference, summary
import subprocess
import tempfile
import re

metfrag_jar = None
java_path = None
metfrag_root = None


def configure_metfrag(jar_path, java_executable=None):
    global metfrag_jar, java_path
    metfrag_jar = Path(jar_path).expanduser().resolve()
    if not metfrag_jar.is_file():
        raise FileNotFoundError(metfrag_jar)
    if java_executable is None:
        java_home = subprocess.check_output(
            ["/usr/libexec/java_home", "-v", "25"], text=True
        ).strip()
        java_executable = Path(java_home) / "bin" / "java"
    java_path = Path(java_executable).expanduser().resolve()
    if not java_path.is_file():
        raise FileNotFoundError(java_path)


def run_metfrag(compound, fragments_clean, params=PARAMS):

    if fragments_clean.empty:
        raise ValueError("No valid product-ion signals.")

    if metfrag_root is None:
        raise RuntimeError("Set metfrag_root before running MetFrag.")

    run_dir = Path(tempfile.mkdtemp(
        prefix="screening_",
        dir=metfrag_root
    ))

    candidate_path = run_dir / "candidates.csv"
    peaklist_path = run_dir / "peaklist.txt"
    parameter_path = run_dir / "parameters.txt"

    inchikey = compound["InChIKey"]
    key_parts = inchikey.split("-")

    candidates = pd.DataFrame([{
        "Identifier": "1",
        "Name": compound["name"],
        "SMILES": compound["SMILES"],
        "InChI": compound["InChI"],
        "InChIKey": inchikey,
        "InChIKey1": key_parts[0],
        "InChIKey2": key_parts[1],
        "InChIKey3": key_parts[2],
        "MolecularFormula": compound["formula"],
        "MonoisotopicMass": compound["neutralMass"]
    }])

    candidates.to_csv(
        candidate_path, index=False
    )

    fragments_clean[
        ["fragment_mz", "intensity"]
    ].sort_values("fragment_mz").to_csv(
        peaklist_path,
        sep=" ",
        header=False,
        index=False,
        float_format="%.8f"
    )

    is_positive = params["ion_mode"] == "POS"

    metfrag_params = {
        "PeakListPath": peaklist_path,
        "MetFragDatabaseType": "LocalCSV",
        "LocalDatabasePath": candidate_path,
        "NeutralPrecursorMass": compound["neutralMass"],
        "DatabaseSearchRelativeMassDeviation": 10,
        "PrecursorIonMode": 1 if is_positive else -1,
        "IsPositiveIonMode": str(is_positive).lower(),
        "FragmentPeakMatchAbsoluteMassDeviation":
            params["metfrag_abs_tol"],
        "FragmentPeakMatchRelativeMassDeviation":
            params["metfrag_rel_tol"],
        "MaximumTreeDepth":
            params["metfrag_tree_depth"],
        "UseSmiles": "true",
        "MetFragScoreTypes": "FragmenterScore",
        "MetFragScoreWeights": 1.0,
        "MetFragCandidateWriter": "CSV",
        "SampleName": "metfrag_result",
        "ResultsPath": run_dir,
        "NumberThreads": 1
    }

    parameter_path.write_text(
        "\n".join(
            f"{key} = {value}"
            for key, value in metfrag_params.items()
        ),
        encoding="utf-8"
    )

    command = [
        str(java_path),
        "-Xmx2g",
        "-jar",
        str(metfrag_jar),
        str(parameter_path)
    ]

    start = time.perf_counter()

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180
        )

    except subprocess.TimeoutExpired as exc:

        (run_dir / "metfrag.log").write_text(
            str(exc), encoding="utf-8"
        )

        raise RuntimeError(
            f"MetFrag timeout: {run_dir}"
        ) from exc

    elapsed = time.perf_counter() - start

    (run_dir / "metfrag.log").write_text(
        result.stdout + "\n" + result.stderr,
        encoding="utf-8"
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"MetFrag execution failed: {run_dir}"
        )

    result_path = run_dir / "metfrag_result.csv"

    if not result_path.exists():
        raise RuntimeError(
            f"MetFrag output missing: {run_dir}"
        )

    metfrag_results = pd.read_csv(result_path)

    if len(metfrag_results) != 1:
        raise RuntimeError(
            f"Unexpected candidate count: {run_dir}"
        )

    return metfrag_results, run_dir, elapsed


def parse_metfrag_formula(annotation):

    if not isinstance(annotation, str):
        return None, np.nan

    match = re.fullmatch(
        r"\[([A-Za-z0-9]+)((?:[+-]\d*H)*)\]"
        r"((?:[+-]\d*H)*)([+-])",
        annotation.strip()
    )

    if match is None:
        return None, np.nan

    base, inner_h, outer_h, charge_sign = match.groups()

    composition = mass.Composition(formula=base)

    for sign, number in re.findall(
        r"([+-])(\d*)H",
        inner_h + outer_h
    ):

        count = int(number) if number else 1

        composition["H"] += (
            count if sign == "+" else -count
        )

    if any(n < 0 for n in composition.values()):
        return None, np.nan

    ion_formula = "".join(
        element + (str(n) if n > 1 else "")
        for element, n in sorted(composition.items())
        if n > 0
    )

    charge = 1 if charge_sign == "+" else -1

    theoretical_mz = (
        mass.calculate_mass(composition=composition)
        - charge * 0.000548579909
    )

    return ion_formula + charge_sign, theoretical_mz


def evaluate_fragment_matches(
    metfrag_results,
    fragments_clean,
    product_reference
):

    mf_row = metfrag_results.iloc[0]

    matched_records = []

    for item in str(mf_row["ExplPeaks"]).split(";"):

        if "_" not in item:
            continue

        mz, intensity = item.split("_", 1)

        matched_records.append({
            "fragment_mz": float(mz),
            "metfrag_intensity": float(intensity)
        })

    matched_fragments = pd.DataFrame(
        matched_records,
        columns=["fragment_mz", "metfrag_intensity"]
    )

    formula_records = []

    for item in str(
        mf_row["FormulasOfExplPeaks"]
    ).split(";"):

        if ":" not in item:
            continue

        mz, formula = item.split(":", 1)

        formula_records.append({
            "fragment_mz": float(mz),
            "fragment_formula": formula
        })

    fragment_formulas = pd.DataFrame(
        formula_records,
        columns=["fragment_mz", "fragment_formula"]
    )

    matched_fragments = matched_fragments.merge(
        fragment_formulas,
        on="fragment_mz",
        how="left"
    ).sort_values(
        "fragment_mz"
    ).reset_index(drop=True)

    parsed = [
        parse_metfrag_formula(f)
        for f in matched_fragments["fragment_formula"]
    ]

    matched_fragments["ion_formula"] = [
        x[0] for x in parsed
    ]

    matched_fragments["theoretical_fragment_mz"] = [
        x[1] for x in parsed
    ]

    matched_fragments["fragment_error_ppm"] = (
        (
            matched_fragments["fragment_mz"]
            - matched_fragments["theoretical_fragment_mz"]
        )
        / matched_fragments["theoretical_fragment_mz"]
        * 1e6
    )

    annotation = fragments_clean.copy()
    annotation["matched"] = False

    for mz in matched_fragments["fragment_mz"]:

        differences = (
            annotation["fragment_mz"] - mz
        ).abs()

        idx = differences.idxmin()

        if differences.loc[idx] < 1e-5:
            annotation.loc[idx, "matched"] = True

    n_total = len(annotation)
    n_matched = int(annotation["matched"].sum())

    total_intensity = annotation["intensity"].sum()

    matched_intensity = annotation.loc[
        annotation["matched"],
        "intensity"
    ].sum()

    original_product_intensity = (
        product_reference["intensity"].sum()
    )

    peak_match_pct = (
        n_matched / n_total * 100
        if n_total > 0 else np.nan
    )

    intensity_match_pct = (
        matched_intensity / total_intensity * 100
        if total_intensity > 0 else np.nan
    )

    original_product_match_pct = (
        matched_intensity
        / original_product_intensity * 100
        if original_product_intensity > 0 else np.nan
    )

    summary = {
        "matched_fragments": n_matched,
        "fragments_within_20ppm": int(
            (
                matched_fragments["fragment_error_ppm"]
                .abs() <= 20
            ).sum()
        ),
        "peak_match_pct": peak_match_pct,
        "fragment_intensity_pct": intensity_match_pct,
        "original_product_match_pct":
            original_product_match_pct,
        "fragmenter_score": mf_row["FragmenterScore"]
    }

    return summary, matched_fragments


def evaluate_ms2(
    compound,
    target_mz,
    peaks,
    ms1_results,
    ms2_cache,
    params=PARAMS
):

    ms2_results, ms2_valid, spectra = retrieve_ms2(
        target_mz,
        peaks,
        ms1_results,
        ms2_cache,
        params
    )

    summary_records = []
    fragment_records = []

    # 同一结构的共享扫描只计算一次。
    evaluated = {}

    for row in ms2_valid.itertuples(index=False):

        scan_id = row.ms2_scan_id

        if scan_id not in evaluated:

            summary = {}
            matched = pd.DataFrame()

            try:

                clean, reference, prep_summary = (
                    preprocess_ms2(
                        spectra[scan_id],
                        target_mz,
                        params
                    )
                )

                summary.update(prep_summary)

                if clean.empty:

                    summary["metfrag_status"] = (
                        "No product signals"
                    )

                else:

                    mf_results, run_dir, elapsed = (
                        run_metfrag(
                            compound,
                            clean,
                            params
                        )
                    )

                    summary.update({
                        "metfrag_status": "Completed",
                        "metfrag_time": elapsed,
                        "metfrag_dir": str(run_dir)
                    })

                    match_summary, matched = (
                        evaluate_fragment_matches(
                            mf_results,
                            clean,
                            reference
                        )
                    )

                    summary.update(match_summary)

            except Exception as exc:

                summary.update({
                    "metfrag_status": "Error",
                    "error_message": str(exc)
                })

            evaluated[scan_id] = (summary, matched)

        summary, matched = evaluated[scan_id]

        summary_records.append({
            **row._asdict(),
            **summary
        })

        if not matched.empty:

            detail = matched.copy()

            detail.insert(0, "ms2_scan_id", scan_id)
            detail.insert(0, "peak_id", row.peak_id)

            fragment_records.append(detail)

    ms2_evaluation = pd.DataFrame(summary_records)

    fragment_details = (
        pd.concat(fragment_records, ignore_index=True)
        if fragment_records
        else pd.DataFrame()
    )

    return (
        ms2_results,
        ms2_valid,
        ms2_evaluation,
        fragment_details
    )


def screen_compound(
    compound,
    ms1_cache,
    ms2_cache,
    params=PARAMS,
    sample_id=None
):

    start_time = time.perf_counter()

    target_mz = float(compound["target_mz"])

    metadata = {
        "sample_id": sample_id,
        "name": compound["name"],
        "parent": compound["parent"],
        "InChIKey": compound["InChIKey"],
        "formula": compound["formula"],
        "target_mz": target_mz
    }

    eic = extract_eic(
        target_mz,
        ms1_cache,
        params
    )

    peaks = detect_peaks(
        eic,
        params
    )

    ms1_results, ms1_scan_data = evaluate_ms1(
        target_mz,
        peaks,
        ms1_cache,
        params
    )

    (
        ms2_all,
        ms2_valid,
        ms2_evaluation,
        fragment_details
    ) = evaluate_ms2(
        compound,
        target_mz,
        peaks,
        ms1_results,
        ms2_cache,
        params
    )

    if ms2_evaluation.empty:
        retained_ms2 = ms2_evaluation.copy()
        retained_ids = set()
    else:
        clean_counts = pd.to_numeric(
            ms2_evaluation.get("n_clean_fragments",
                pd.Series(0, index=ms2_evaluation.index)),
            errors="coerce"
        ).fillna(0)
        retained_ms2 = ms2_evaluation.loc[
            (clean_counts > 0)
            & ms2_evaluation["metfrag_status"].eq("Completed")
        ].copy()
        retained_ids = set(retained_ms2["peak_id"])

    if not retained_ids:
        peak_results = pd.DataFrame()
    else:
        retained_peaks = peaks.loc[peaks["peak_id"].isin(retained_ids)].copy()
        retained_ms1 = ms1_results.loc[
            ms1_results["peak_id"].isin(retained_ids)
        ].copy()

        isotope_results = evaluate_isotopes(
            compound["formula"], target_mz, retained_peaks,
            retained_ms1, ms1_scan_data, ms1_cache, params
        )

        peak_results = (
            retained_peaks.merge(retained_ms1, on="peak_id", how="left")
            .merge(isotope_results, on="peak_id", how="left")
        ).reset_index(drop=True)

    if not fragment_details.empty:
        fragment_details = fragment_details.merge(
            retained_ms2[["peak_id", "ms2_scan_id"]].drop_duplicates(),
            on=["peak_id", "ms2_scan_id"], how="inner",
            validate="many_to_one"
        )

    ms2_counts = (
        ms2_all.groupby("peak_id")["ms2_scan_id"]
        .nunique()
    )

    valid_counts = (
        ms2_valid.groupby("peak_id")["ms2_scan_id"]
        .nunique()
    )

    if not peak_results.empty:
        peak_results["n_ms2"] = (
            peak_results["peak_id"].map(ms2_counts).fillna(0).astype(int)
        )
        peak_results["n_valid_ms2"] = (
            peak_results["peak_id"].map(valid_counts).fillna(0).astype(int)
        )

    completed = pd.DataFrame()
    failed = pd.DataFrame()
    no_products = pd.DataFrame()

    if not ms2_evaluation.empty:

        completed = ms2_evaluation.loc[
            ms2_evaluation["metfrag_status"] == "Completed"
        ]

        failed = ms2_evaluation.loc[
            ms2_evaluation["metfrag_status"] == "Error"
        ]

        no_products = ms2_evaluation.loc[
            ms2_evaluation["metfrag_status"]
            == "No product signals"
        ]

    def count_spectra(df):
        if df.empty:
            return 0
        return df["ms2_scan_id"].nunique()

    n_completed = count_spectra(completed)
    n_failed = count_spectra(failed)
    n_no_products = count_spectra(no_products)

    n_peaks = len(peaks)

    n_ms1_5ppm = int(
        (ms1_results["n_5ppm"] > 0).sum()
    )

    n_ms1_10ppm = int(
        (ms1_results["n_10ppm"] > 0).sum()
    )

    n_ms2 = count_spectra(ms2_all)
    n_valid_ms2 = count_spectra(ms2_valid)

    if n_ms1_10ppm == 0:
        status = "No candidate"

    elif n_failed > 0:
        status = "MetFrag error"

    elif n_valid_ms2 == 0:
        status = "No valid MS2"

    elif retained_ms2.empty:
        status = "No usable product signals"

    else:
        status = "MS2 evaluated"

    summary = {
        **metadata,
        "n_candidate_peaks": n_peaks,
        "n_peaks_5ppm": n_ms1_5ppm,
        "n_peaks_10ppm": n_ms1_10ppm,
        "n_ms2": n_ms2,
        "n_valid_ms2": n_valid_ms2,
        "n_metfrag_completed": n_completed,
        "n_retained_peaks": len(peak_results),
        "n_retained_ms2": count_spectra(retained_ms2),
        "n_metfrag_failed": n_failed,
        "n_no_product_spectra": n_no_products,
        "screening_status": status,
        "processing_time_s":
            time.perf_counter() - start_time
    }

    def add_metadata(df):

        df = df.copy()

        for key, value in reversed(
            list(metadata.items())
        ):
            df.insert(0, key, value)

        return df

    return {
        "summary": summary,
        "peaks": add_metadata(peak_results),
        "ms2": add_metadata(retained_ms2),
        "fragments": add_metadata(fragment_details)
    }
import hashlib
import json
import pickle

from tqdm.auto import tqdm

BATCH_SIZE = 100
SCREENING_VERSION = "5.0"

META = "sample_id name parent InChIKey formula target_mz".split()
TABLE_COLUMNS = {
    "summary": META + "n_candidate_peaks n_peaks_5ppm n_peaks_10ppm n_ms2 n_valid_ms2 n_metfrag_completed n_metfrag_failed n_no_product_spectra n_retained_peaks n_retained_ms2 screening_status processing_time_s".split(),
    "peaks": META + "peak_id peak_index rt_min rt_start rt_end left_idx right_idx raw_intensity smoothed_intensity prominence width_scans raw_area corrected_area matched_ions observed_mz mass_error_ppm closest_mz closest_error_ppm n_scans n_matched median_mz median_error_ppm n_5ppm n_10ppm ratio_5ppm ratio_10ppm signal_10ppm_pct n_isotope_scans n_M1 n_M2 theory_M1 observed_M1 error_M1_pct theory_M2 observed_M2 error_M2_pct n_ms2 n_valid_ms2".split(),
    "ms2": META + "peak_id ms2_scan_id ms2_rt precursor_mz mz_source precursor_error_ppm isolation_mz isolation_lower isolation_upper collision_energy parent_scan n_fragments tic n_original_signals n_product_signals n_clean_fragments residual_mz residual_error_ppm residual_intensity_pct metfrag_status metfrag_time metfrag_dir matched_fragments fragments_within_20ppm peak_match_pct fragment_intensity_pct original_product_match_pct fragmenter_score error_message".split(),
    "fragments": META + "peak_id ms2_scan_id fragment_mz metfrag_intensity fragment_formula ion_formula theoretical_fragment_mz fragment_error_ppm".split(),
}


def screen_batch(compounds, output_dir, mzml_path, ms1_cache, ms2_cache,
                 params, loaded_mzml, batch_size=BATCH_SIZE):
    global metfrag_root

    if batch_size < 1 or len(compounds) == 0:
        raise ValueError("Invalid batch size or empty database.")

    source = (str(mzml_path.resolve()), mzml_path.stat().st_size,
              mzml_path.stat().st_mtime_ns)
    if source != loaded_mzml:
        raise RuntimeError("Reload the mzML cache (Cell 6) first.")

    start_time = time.perf_counter()
    compounds = compounds.reset_index(drop=True)
    sample_id = mzml_path.stem
    output_dir = Path(output_dir).resolve()
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metfrag_root = output_dir / "metfrag_runs"
    metfrag_root.mkdir(parents=True, exist_ok=True)

    config = {
        "version": SCREENING_VERSION,
        "sample_id": sample_id,
        "mzml_source": list(source),
        "n_compounds": len(compounds),
        "batch_size": batch_size,
        "params": params.copy(),
        "database_hash": hashlib.sha256(
            pd.util.hash_pandas_object(compounds, index=False)
            .to_numpy().tobytes()
        ).hexdigest(),
        "metfrag_jar_sha256": hashlib.sha256(metfrag_jar.read_bytes()).hexdigest(),
    }
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Run configuration changed. Use a new output directory.")
    else:
        if list(checkpoint_dir.glob("batch_*.pkl")):
            raise RuntimeError("Checkpoints exist without run configuration.")
        tmp = config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2), encoding="utf-8")
        tmp.replace(config_path)

    def completed(record):
        return record.get("result") is not None and record.get("error") is None

    records = {}
    for path in sorted(checkpoint_dir.glob("batch_*.pkl")):
        with path.open("rb") as f:
            records.update(pickle.load(f))
    if any(not isinstance(i, int) or not 0 <= i < len(compounds) for i in records):
        raise ValueError("Invalid checkpoint indices.")

    n_previous = sum(completed(r) for r in records.values())
    print(f"Previously completed: {n_previous}/{len(compounds)}")

    with tqdm(total=len(compounds), initial=n_previous,
              desc=sample_id, unit="compound") as progress:
        for start in range(0, len(compounds), batch_size):
            end = min(start + batch_size, len(compounds))
            batch_records = {}
            changed = False
            for i in range(start, end):
                previous = records.get(i, {})
                if completed(previous):
                    batch_records[i] = previous
                    continue

                try:
                    result = screen_compound(
                        compounds.iloc[i], ms1_cache, ms2_cache,
                        params, sample_id=sample_id
                    )
                    if "metfrag_dir" in result["ms2"].columns:
                        result["ms2"]["metfrag_dir"] = result["ms2"]["metfrag_dir"].map(
                            lambda p: Path(p).resolve().relative_to(output_dir).as_posix()
                            if pd.notna(p) else p
                        )
                    n_failed = result["summary"]["n_metfrag_failed"]
                    record = {"result": result,
                              "error": f"MetFrag failed: {n_failed} spectra" if n_failed else None}
                except Exception as exc:
                    record = {"result": previous.get("result"), "error": repr(exc)}

                records[i] = batch_records[i] = record
                changed = True
                progress.update(1)

            if changed:
                path = checkpoint_dir / f"batch_{start:05d}.pkl"
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    pickle.dump(batch_records, f, protocol=pickle.HIGHEST_PROTOCOL)
                tmp.replace(path)

    tables = {key: [] for key in TABLE_COLUMNS}
    errors = []
    for i, record in sorted(records.items()):
        result = record["result"]
        if result is not None:
            tables["summary"].append(pd.DataFrame([{
                "candidate_id": i, **result["summary"]
            }]))
            for key in ("peaks", "ms2", "fragments"):
                df = result[key].copy()
                if not df.empty:
                    df.insert(0, "candidate_id", i)
                    tables[key].append(df)
        if record["error"] is not None:
            errors.append({"candidate_id": i, "name": compounds.iloc[i]["name"],
                           "InChIKey": compounds.iloc[i]["InChIKey"], "error": record["error"]})

    outputs = {}
    for key, frames in tables.items():
        columns = ["candidate_id"] + TABLE_COLUMNS[key]
        if frames:
            df = pd.concat(frames, ignore_index=True)
            outputs[key] = df.reindex(columns=columns + [c for c in df if c not in columns])
        else:
            outputs[key] = pd.DataFrame(columns=columns)
    outputs["errors"] = pd.DataFrame(errors, columns=["candidate_id", "name", "InChIKey", "error"])

    for key, df in outputs.items():
        path = output_dir / f"{key}.csv"
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(path)

    n_completed = sum(completed(r) for r in records.values())
    print(f"Completed without errors: {n_completed}/{len(compounds)}")
    print(f"Errors: {len(errors)}")
    print(f"Elapsed: {time.perf_counter() - start_time:.2f} s")
    print(f"Output: {output_dir}")
    return outputs


def prepare_compounds(suspects, ion_mode):
    """Use the same database and row order for both ion modes."""
    if ion_mode not in {"POS", "NEG"}:
        raise ValueError(f"Invalid ion mode: {ion_mode}")
    compounds = suspects.copy()
    proton_mass = 1.007276466621
    compounds["mz_pos"] = compounds["neutralMass"] + proton_mass
    compounds["mz_neg"] = compounds["neutralMass"] - proton_mass
    compounds["target_mz"] = compounds[
        "mz_pos" if ion_mode == "POS" else "mz_neg"
    ]
    return compounds


def screen_sample(mzml_path, suspects, ion_mode, output_dir,
                  batch_size=BATCH_SIZE):
    """Sequential sample-level entry point; no parallel execution."""
    if metfrag_jar is None or java_path is None:
        raise RuntimeError("Call configure_metfrag() first.")
    mzml_path = Path(mzml_path).resolve()
    params = BASE_PARAMS.copy()
    params.update(ion_mode=ion_mode,
                  adduct="[M+H]+" if ion_mode == "POS" else "[M-H]-")
    compounds = prepare_compounds(suspects, ion_mode)
    loaded_mzml = (str(mzml_path), mzml_path.stat().st_size,
                   mzml_path.stat().st_mtime_ns)
    ms1_cache, ms2_cache = load_mzml_data(mzml_path)
    if not ms1_cache:
        raise ValueError("No MS1 scans found.")
    polarities = {x["polarity"] for x in ms1_cache + ms2_cache
                  if x["polarity"] is not None}
    if polarities != {ion_mode}:
        raise ValueError(f"Unexpected or missing polarity: {polarities}")
    print(f"{mzml_path.stem} | {ion_mode} | MS1: {len(ms1_cache)} | MS2: {len(ms2_cache)}")
    return screen_batch(compounds, output_dir, mzml_path,
                        ms1_cache, ms2_cache, params, loaded_mzml,
                        batch_size=batch_size)
