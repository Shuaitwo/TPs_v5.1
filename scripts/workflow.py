"""V5.1 运行入口。输入仅包括 mzML、样本信息、结构库与参考证据。"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd

import batch_screening_v5 as B
import evidence_assessment_v5 as E
import blank_assessment_v5 as L
import structural_annotation_v5 as V


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".part")
    pd.to_pickle(obj, tmp)
    tmp.replace(path)


def check_database(path):
    book = pd.ExcelFile(path)
    db = pd.read_excel(book)
    if db.empty or db.InChIKey.duplicated().any():
        raise ValueError("候选库为空或含重复结构键")
    for r in db.itertuples():
        mol = Chem.MolFromSmiles(r.SMILES)
        if not (mol and Chem.GetFormalCharge(mol) == 0
                and Chem.MolToInchiKey(mol) == Chem.InchiToInchiKey(r.InChI) == r.InChIKey
                and rd.CalcMolFormula(mol) == r.formula
                and abs(rd.CalcExactMolWt(mol) - r.neutralMass) < 1e-6):
            raise ValueError(f"结构或质量不一致：{r.name}")
    for mode, sign in [("POS", 1), ("NEG", -1)]:
        col = "理论 " + mode
        if col in db and not (db[col] - db.neutralMass - sign * 1.007276466621).abs().lt(1e-10).all():
            raise ValueError(f"{col} 与中性质量不一致")
    if "来源映射" in book.sheet_names:
        aliases = pd.read_excel(book, "来源映射")
        if not set(db.InChIKey) <= set(aliases["新结构键"]):
            raise ValueError("来源映射缺少候选结构")
    else:
        aliases = db.rename(columns={"name": "原名称", "InChIKey": "新结构键"})
    return db, aliases


class Run:
    def __init__(self, data, output, jar, mode="full", sample_ids=None, java=None):
        if not __debug__ or mode not in ("full", "resume"):
            raise ValueError("请启用断言并选择 full 或 resume")
        self.root = Path(data).expanduser().resolve()
        self.out = Path(output).expanduser().resolve()
        self.raw = self.root / "raw/mzML_CW"
        jar = Path(jar).expanduser().resolve()
        if self.out == self.root or self.out.is_relative_to(self.root):
            raise ValueError("请将输出目录放在数据目录以外")
        manifest = self.out / "manifest.json"
        if mode == "full" and self.out.exists() and any(self.out.iterdir()):
            raise FileExistsError("输出目录非空，请更换目录或使用 resume")
        if mode == "resume" and not manifest.is_file():
            raise FileNotFoundError("未找到本次运行的 manifest.json，请先用 full 启动")
        meta = self.root / "sample_metadata.xlsx"
        db = self.root / "processed/suspect_TPs_corrected.xlsx"
        parent = self.root / "processed/Parent.xlsx"
        original = self.root / "processed/suspect_TPs.xlsx"
        self.lib = self.root / "reference/spectral_library_v1.pkl"
        self.s9 = self.root / "reference/huang2026_S9_reference_fragments.csv"
        inputs = [meta, db, parent, original, self.lib, self.s9]
        for path in inputs + [jar]:
            if not path.is_file():
                raise FileNotFoundError(path)
        B.configure_metfrag(jar, java or shutil.which("java"))
        info = pd.read_excel(meta, dtype=str).set_index("sample_id", verify_integrity=True)
        info["sample_type"] = info.sample_type.str.strip()
        env = info[info.sample_type.eq("Environmental")]
        if sample_ids is not None:
            if isinstance(sample_ids, str) or len(set(sample_ids)) != len(sample_ids):
                raise ValueError("sample_ids 应为无重复的采集编号列表")
            env = env.loc[list(sample_ids)]
        self.meta = env.sort_index()
        if env.empty or env["sample"].isna().any() or not env.ion_mode.isin(["POS", "NEG"]).all():
            raise ValueError("请检查环境样本、独立样本名称及采集极性")
        files = {}
        for sid, row in self.meta.iterrows():
            if pd.isna(row.solvent_blank_id):
                raise ValueError(f"{sid} 缺少 V5 所需的溶剂空白")
            refs = [(sid, "Environmental"), (row.solvent_blank_id, "Solvent blank")]
            if pd.notna(row.procedural_blank_id):
                refs.append((row.procedural_blank_id, "Procedural blank"))
            for key, kind in refs:
                if (not isinstance(key, str) or Path(key).name != key or key in (".", "..")
                        or key not in info.index or info.at[key, "ion_mode"] != row.ion_mode
                        or info.at[key, "sample_type"] != kind):
                    raise ValueError(f"采集或空白配置不匹配：{key}")
                path = self.raw / (key + ".mzML")
                st = path.stat()
                files[key] = [st.st_size, st.st_mtime_ns]
        self.db, self.aliases = check_database(db)
        self.broad = set(pd.read_excel(original).parent_InChIKey.dropna())
        self.parents = V.build_parent_mapping(parent)
        self.index = V.build_massbank_index(self.lib, self.db.InChIKey)
        config = dict(version="5.1", samples=list(self.meta.index), files=files,
                      inputs={p.name: digest(p) for p in inputs}, metfrag=digest(jar),
                      scripts={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
                      params=B.BASE_PARAMS, root=str(self.root))
        if mode == "resume":
            if json.loads(manifest.read_text()) != config:
                raise ValueError("输入、脚本或参数已变化，请使用新目录运行 full")
        else:
            self.out.mkdir(parents=True, exist_ok=True)
            with manifest.open("x") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"采集 {len(env)}，独立样本 {env['sample'].nunique()}，候选结构 {len(self.db)}")

    def process(self):
        records = []
        for sid, row in self.meta.iterrows():
            folder = self.out / "samples" / sid
            folder.mkdir(parents=True, exist_ok=True)
            cache = folder / "graded.pkl"
            if cache.is_file():
                print(sid, "读取本次运行的检查点")
                result = pd.read_pickle(cache)
            else:
                result = self._acquisition(sid, row, folder)
                save(result, cache)
            records.append(result["status"])
        return pd.DataFrame(records)

    def _acquisition(self, sid, row, folder):
        path = self.raw / (sid + ".mzML")
        tables = B.screen_sample(path, self.db, row.ion_mode, folder)
        if not tables["errors"].empty or len(tables["summary"]) != len(self.db):
            raise RuntimeError(f"{sid} 筛查未完成，请查阅 errors.csv 后续跑")
        status = dict(sample_id=sid, targets=len(self.db), scans=len(tables["ms2"]),
                      features=0, retained=0, structures=0)
        if tables["ms2"].empty:
            return {"status": status}
        ev = E.assess_evidence(folder)
        proc = row.procedural_blank_id
        bl = L.assess_blank(ev, sid, path, self.raw / (row.solvent_blank_id + ".mzML"),
                            row.ion_mode, procedural_blank_path=(
                                self.raw / (proc + ".mzML") if pd.notna(proc) else None))
        status.update(features=len(bl["blank_feature_assessment"]),
                      retained=bl["primary_candidates"].feature_id.nunique())
        bl["blank_feature_assessment"].to_csv(folder / "blank.csv", index=False)
        if not status["retained"]:
            return {"status": status}
        an = V.annotate_sample(ev, bl, sid, path, row.ion_mode, self.lib, self.index,
                               self.parents, s9_path=self.s9)
        pool = an["final_candidate_pool"]
        assert len(pool) == len(bl["primary_candidates"])
        status["structures"] = pool.InChIKey.nunique()
        pool.to_csv(folder / "candidates.csv", index=False)
        an["s9_matches"].to_csv(folder / "s9.csv", index=False)
        an["best_library_matches"].to_csv(folder / "library.csv", index=False)
        return dict(status=status, pool=pool, peaks=ev["peak_features"], links=ev["ms2_features"])
