"""V5.1 同峰去重、跨样本归组与复核。"""
import itertools
from functools import lru_cache
import numpy as np
import pandas as pd
from pyteomics import mzml
import structural_annotation_v5 as V

K = PEAK = ["sample_id", "feature_id"]
S = K + ["InChIKey"]
KEY = "InChIKey"
GROUP = [KEY, "rt_group"]
SCORE = ["all_ms2_median_score", "all_ms2_median_intensity"]


def select_peaks(candidates):
    """同峰依次比较碎片得分与解释强度，仍并列的结构不进入主表。"""
    best = candidates.copy()
    for metric in SCORE:
        maximum = best.groupby(PEAK)[metric].transform("max")
        best = best[best[metric].eq(maximum) | maximum.isna()]
    if len(best.drop_duplicates(PEAK)) != len(candidates.drop_duplicates(PEAK)):
        raise ValueError("同峰排序造成峰丢失")
    tied = best.duplicated(PEAK, keep=False)
    return best[~tied].reset_index(drop=True), best[tied].copy()


def apply_peak_decisions(selected, pool, peaks, decisions):
    """人工改级仅作用于指定采集、峰和结构。"""
    edits = decisions.rename(columns={"采集": "sample_id", "峰编号": "feature_id"})
    if edits.duplicated(PEAK).any() or not edits["决定"].isin(["Level 2", "排除"]).all():
        raise ValueError("人工决定重复或无效")
    rows = edits.merge(pool, on=S, how="left", validate="1:1")
    if not rows.level.eq(3).all() or rows.parent_standard_name.notna().any():
        raise ValueError("人工决定与原始候选证据不符")
    excluded = rows[rows["决定"].eq("排除")]
    if len(excluded.merge(selected, on=S)) != len(excluded):
        raise ValueError("排除项未在去重结果中找到")
    retained = selected[~selected.set_index(PEAK).index.isin(rows.set_index(PEAK).index)].copy()
    retained["original_level"] = retained.level
    extra = rows[rows["决定"].eq("Level 2")].copy()
    measurements = peaks.groupby(S, as_index=False).agg(
        mz=("observed_mz", "first"), area=("corrected_area", "first"),
        n_area=("corrected_area", "nunique"),
    )
    extra = extra.merge(measurements, on=S, how="left", validate="1:1")
    extra["original_level"] = extra.level
    extra["level"] = 2
    extra["evidence"] = "Manual"
    return pd.concat([retained, extra], ignore_index=True)


def combine(run, parts):
    mapping, meta, parents = run.aliases, run.meta, run.parents
    pool, peaks, links = [pd.concat([p[k] for p in parts], ignore_index=True)
                          for k in ("pool", "peaks", "links")]
    links = links[S + ["ms2_scan_id", "ms2_rt", "collision_energy", "precursor_error_ppm"]].drop_duplicates()
    assert links.precursor_error_ppm.abs().le(10).all()
    assert not pool.duplicated(S).any()
    assert pool.blank_decision.eq('retained').all()
    assert not pool.identification_level.eq('2a').any()
    aliases = mapping.dropna(subset=['新结构键']).groupby('新结构键')
    join = lambda x: '; '.join(dict.fromkeys(x.dropna().astype(str)))
    pool['candidate_names'] = pool.InChIKey.map(aliases['原名称'].agg(join))
    pool['possible_parents'] = pool.InChIKey.map(aliases.parent.agg(join))
    pool['sample'] = pool.sample_id.map(meta['sample'])
    pool['mode'] = pool.sample_id.map(meta.ion_mode)
    pool['level'] = pd.to_numeric(pool.identification_level, errors='coerce')
    pool['best'] = pool.groupby(K)['level'].transform('min')
    top = pool[pool.level.le(3) & pool.level.eq(pool.best)].copy()
    assert top.median_mass_error_ppm.le(5).all()
    assert top.loc[top.level.eq(3), 'all_ms2_median_fragments'].ge(3).all()
    broad = run.broad
    top['overlap'] = top.parent_standard_name.notna() | top.level.eq(3) & top.InChIKey.isin(broad)
    top['parent_group'] = top.groupby(K).overlap.transform('any')
    top['choices'] = top.groupby(K).InChIKey.transform('size')
    tp = top[~top.parent_group].copy()
    assert tp.parent_standard_name.isna().all()
    assert not tp.InChIKey.isin(set(parents.keys())).any()
    peak_data = peaks.groupby(S, as_index=False).agg(
        mz=('observed_mz', 'first'), area=('corrected_area', 'first'),
        n_area=('corrected_area', 'nunique'),
    )
    tp = tp.merge(peak_data, on=S, validate='1:1')
    tp = tp.sort_values(
        K + ['all_ms2_median_score', 'InChIKey'],
        ascending=[True, True, False, True], ignore_index=True,
    )
    conflict = tp.groupby(K).area.transform('nunique').gt(1) | tp.groupby(K).n_area.transform('max').gt(1)
    tp['peak_area'] = tp.area.mask(tp.duplicated(K) | conflict)
    tp['area_note'] = np.select([conflict, tp.choices.gt(1)], ['积分不一致，待核', '同峰共用，不能逐候选求和'], default='')
    tp['evidence'] = np.where(tp.level.eq(3), 'MetFrag', np.where(tp.identification_note.str.contains('Huang', na=False), 'S9', 'Library'))
    assert not tp.loc[tp.peak_area.notna()].duplicated(K).any()
    assert len(tp) == len(top[~top.parent_group])
    assert not tp.drop_duplicates(K).duplicated(['sample_id', 'mz', 'rt_min']).any()

    return tp, top, pool, links, peaks


def repeat_info(tp, links, raw):
    """按结构、极性与首峰 RT 分组，比较同碰撞能量的跨样本谱对。"""
    lk = links.merge(tp[S + ['rt_min']].reset_index(), on=S, validate='m:1')
    lk['dt'] = (lk.ms2_rt - lk.rt_min).abs()
    lk = lk.sort_values(['dt', 'ms2_scan_id']).drop_duplicates(['index', 'ms2_scan_id'])
    scans = {i: list(zip(g.dt, g.collision_energy, g.sample_id, g.ms2_scan_id)) for i, g in lk.groupby('index')}
    assert len(scans) == len(tp)
    group = 0
    tp['group'] = 0
    # 以组内首峰为锚点，避免相邻峰连续扩展 RT 范围。
    for _, g in tp.groupby(['InChIKey', 'mode']):
        anchor = None
        for i, rt in g.rt_min.sort_values().items():
            if anchor is None or rt - anchor > 0.1:
                anchor = rt
                group += 1
            tp.at[i, 'group'] = group
    tp['n_samples'] = tp.groupby('group')['sample'].transform('nunique')
    tp['MS2_consistency'] = 'NA'
    specs = {}
    for sid, g in lk[lk['index'].isin(tp.index[tp.n_samples.gt(1)])].groupby('sample_id'):
        with mzml.PreIndexedMzML(str(raw / (sid + ".mzML"))) as reader:
            for scan in g.ms2_scan_id.unique():
                z = reader[scan]
                specs[sid, scan] = z["m/z array"], z["intensity array"]

    @lru_cache(None)
    def pair(a, b, c, d, mass):
        return V.spectral_cosine(*specs[a, b], *specs[c, d], mass, 20)
    for _, g in tp[tp.n_samples.gt(1)].groupby('group'):
        n = ok = 0
        for i, j in itertools.combinations(g.index, 2):
            if tp.at[i, 'sample'] == tp.at[j, 'sample']:
                continue
            pairs = [(u[0] + v[0], u, v) for u in scans[i] for v in scans[j] if u[1] == v[1]]
            for _, u, v in sorted(pairs, key=lambda p: p[0]):
                cos, k = pair(*u[2:], *v[2:], tp.at[i, 'target_mz'])
                if np.isfinite(cos):
                    n += 1
                    ok += int(cos >= 0.7 and k >= 2)
                    break
        if n:
            tp.loc[g.index, 'MS2_consistency'] = f'{ok}/{n}'
    return tp


def summarize(run, parts, peak_decisions, group_decisions):
    tp, top, pool, links, peaks = combine(run, parts)
    selected, ties = select_peaks(tp)
    ranked = repeat_info(selected, links, run.raw)
    ranked["rt_group"] = ranked["mode"] + " " + (
        ranked.groupby("group").rt_min.transform("min").round(4).map("{:.4f}".format)
    )
    level3 = ranked[ranked.level.eq(3)]
    repeated = level3.groupby(GROUP)["sample"].transform("nunique").ge(2)
    base = ranked.loc[ranked.level.eq(2) | ranked.index.isin(level3.index[repeated])]
    edited = base.copy().reset_index(drop=True)
    edited["original_level"] = edited.level
    if peak_decisions is not None:
        edited = apply_peak_decisions(base, pool, peaks, pd.read_csv(peak_decisions))
        edited = repeat_info(edited, links, run.raw)
    added = edited.evidence.eq("Manual")
    edited.loc[added, "rt_group"] = (
        edited.loc[added, "mode"] + " " +
        edited.groupby("group").rt_min.transform("min")[added].map("{:.4f}".format)
    )
    second = edited[edited.level.eq(2)]
    third = edited[edited.level.eq(3)].copy()
    third["n_samples"] = third.groupby(GROUP)["sample"].transform("nunique")
    third = third[third.n_samples.ge(2)]
    overlap = third[third[KEY].isin(second[KEY])]
    third = third[~third[KEY].isin(second[KEY])]
    review_table = third.drop_duplicates(GROUP)[GROUP + ["MS2_consistency", "n_samples", "candidate_names"]].rename(
        columns={KEY: "结构键", "rt_group": "极性与RT", "MS2_consistency": "通过谱对"})
    review_table["判断"] = ""
    retained = third
    if group_decisions is not None:
        review = pd.read_csv(group_decisions, keep_default_na=False, dtype=str).rename(
            columns={"结构键": KEY, "极性与RT": "rt_group"})[GROUP + ["通过谱对", "判断"]]
        if review.duplicated(GROUP).any() or not review["判断"].isin(["保留", "暂缓归属", "排除"]).all():
            raise ValueError("组级决定重复、缺失或未完成")
        checked = third.merge(review, on=GROUP, how="outer", validate="m:1", indicator=True)
        if not checked["_merge"].eq("both").all():
            raise ValueError("人工复核组与重建结果不一致")
        if not checked["通过谱对"].eq(checked.MS2_consistency).all():
            raise ValueError("跨样本谱对结果不一致")
        retained = checked[checked["判断"].eq("保留")]
    final = pd.concat([second, retained], ignore_index=True)
    if final.duplicated(PEAK).any() or final.duplicated(["sample_id", "mz", "rt_min"]).any():
        raise ValueError("存在重复峰")
    if not final.area.gt(0).all() or not final.n_area.eq(1).all():
        raise ValueError("入选结构的积分面积缺失或不唯一")
    final["name"] = final[KEY].map(run.db.set_index(KEY).name)
    # 区分复核谱对所用的组内样本数与最终纳入的样本数。
    final["final_samples"] = final.groupby(GROUP)["sample"].transform("nunique")
    columns = ["level", "original_level", "name", "sample", "mode", "rt_min", "mz",
               "area", "evidence", "n_samples", "final_samples", "MS2_consistency", "rt_group",
               *S, *SCORE, "candidate_names", "possible_parents"]
    ranked["eligible_before_review"] = ranked.index.isin(base.index)
    return dict(Peaks=final[columns], Review=review_table, Automatic=ranked,
                Ties=ties, Parent=top[top.parent_group], Other_peaks=overlap)


def export(run, peak_decisions=None, group_decisions=None):
    if peak_decisions is None and group_decisions is None and (run.out / "automatic.xlsx").exists():
        print("读取已完成的自动汇总", run.out / "automatic.xlsx")
        return pd.read_excel(run.out / "automatic.xlsx", sheet_name="Summary", index_col=0)
    records = [pd.read_pickle(run.out / "samples" / sid / "graded.pkl") for sid in run.meta.index]
    status = pd.DataFrame([r["status"] for r in records])
    parts = [r for r in records if "pool" in r]
    if parts:
        sheets = summarize(run, parts, peak_decisions, group_decisions)
    elif peak_decisions is not None or group_decisions is not None:
        raise ValueError("无候选可供复核")
    else:
        sheets = {"Peaks": pd.DataFrame(columns=["level", KEY, *K])}
    counts = sheets["Peaks"].groupby("level").agg(structures=(KEY, "nunique"),
                                                peaks=("feature_id", "size")).reindex([2, 3], fill_value=0)
    stem = "reviewed" if group_decisions else ("peak_review" if peak_decisions else "automatic")
    dest = run.out / (stem + ".xlsx")
    if dest.exists():
        raise FileExistsError(f"汇总已存在，请直接查看或先移走旧表 {dest}")
    tmp = dest.with_suffix(".part.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        counts.to_excel(writer, sheet_name="Summary")
        for key, frame in dict(Status=status, **sheets).items():
            frame.to_excel(writer, sheet_name=key, index=False, freeze_panes=(1, 0))
        for label, path in [("Peak_input", peak_decisions), ("Group_input", group_decisions)]:
            if path is not None:
                pd.read_csv(path, keep_default_na=False).to_excel(writer, sheet_name=label, index=False)
    tmp.rename(dest)
    print(dest)
    return counts
