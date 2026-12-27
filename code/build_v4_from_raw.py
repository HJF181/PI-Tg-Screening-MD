#!/usr/bin/env python3
"""
端到端完整数据清洗与 Morgan 指纹构建流水线（10,066 原始数据 → 3,157 v4 → 3,122 v5 + 17,376 维指纹）
====================================================================================================
本脚本不依赖任何 v1/v2/v3 历史中间文件，仅读取原始 `data/data.csv`（10,066 条），完整封装从原始数据到
v4 冻结主集、展开计数 Morgan 指纹及 v5 物理上限审计主集的全部 8 个功能模块：

  Module 1: 原始数据读取与 RDKit 分子解析（10,066 条，0 解析失败，生成含/去手性规范 SMILES）
  Module 2: 基础结构合规初筛（连接点 * 数量=2、存在环状酰亚胺 -C(=O)-N-C(=O)-、多片段剔除、
            同结构 Tg 冲突识别、伪不对称立体复核挂起）
  Module 3: 环拓扑与酰亚胺环尺寸净化（R1 多片段、R3 环内 N-N 键、R4/R5/R7 严格限定 5/6 元酰亚胺环）
  Module 4: 展开计数 Morgan 指纹去重（R6_FP_DUP_TIEBREAK：同指纹保留较小 PI 编号）
  Module 5: v4 干净实验尺度规则与价态净化（R8 剥离高偏置区块 A、R9 非单价 *、R10 三元苯并环丙烯并环、
            R11 金属盐/离聚体、R12 自由基或非中性形式电荷）
  Module 6: v4 无碰撞展开计数 Morgan 指纹矩阵生成（radius=3, useCounts=True, useChirality=True，
            按文档频率降序编号 FP_00001..FP_17376，输出三元组矩阵、元数据与子结构 SMILES 映射）
  Module 7: 11 项自动化质量审计与 v4 导出 / `--verify-only` 精确一致性核验
  Module 8: v4 → v5 独立物理上限审计（R13_UNPHYSICAL_HIGH_TG_GT_500C：剔除区块 C 中 35 条 Tg > 500.0 ℃
            的疑似开尔文/热分解温度错标点，保留 3,122 条 v5 主集与剔除审计表，低温端 90–128 ℃ 全部保留）

Usage:
    python code/build_v4_from_raw.py --verify-only          # 只读核验 v4 与 v5（不覆盖冻结文件）
    python code/build_v4_from_raw.py [--root <workspace>]   # 完整重建 v4、v5 主集、审计表与 Morgan 指纹
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, __version__ as RDKIT_VERSION
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# 全局化学规则常量
# ==============================================================================
METAL_SYMBOLS = {
    "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Ba", "Al", "Zn",
    "Fe", "Cu", "Co", "Ni", "Ag", "Sn", "Ti", "Zr",
}

# Stage 2 立体化学专项复核中确认的 6 条伪不对称立体挂起记录（Block A 1 条 + Block C 5 条）
PSEUDO_ASYMMETRIC_REVIEW_HOLD_PIS = {4146, 5924, 5939, 5962, 5971, 7908}

# Module 8 (v5) 独立于任何 ML 模型的有机聚酰亚胺物理 Tg 上限（CEJ 2023 PoLyInfo 最大值 490 ℃；Block D 最大值 463.8 ℃）
V5_TG_UPPER_LIMIT_C = 500.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_data_block(pi: int) -> str:
    """按 UniPolymer 原始编号划定来源精度区块。"""
    if pi <= 4215:
        return "A_PI_0001_4215"
    if pi <= 5890:
        return "B_PI_4216_5890"
    if pi <= 8047:
        return "C_PI_5891_8047"
    return "D_PI_8048_10066"


# ==============================================================================
# 化学子结构检测原子函数
# ==============================================================================
def detect_imide_ring_sizes(mol: Chem.Mol) -> list[int]:
    """识别所有严格环状酰亚胺环（中性、无双键/三键的环内 N，所在环至少含 2 个 C=O 羰基），返回去重升序环尺寸。"""
    sizes, seen = [], set()
    ri = mol.GetRingInfo()
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 0:
            continue
        if any(b.GetBondTypeAsDouble() > 1.5 for b in atom.GetBonds()):
            continue
        for ring in ri.AtomRings():
            if atom.GetIdx() not in ring:
                continue
            key = tuple(sorted(ring))
            if key in seen:
                continue
            acyl = 0
            for idx in ring:
                a = mol.GetAtomWithIdx(idx)
                if a.GetSymbol() == "C" and any(
                    b.GetOtherAtom(a).GetSymbol() == "O" and b.GetBondType() == Chem.BondType.DOUBLE
                    for b in a.GetBonds()
                ):
                    acyl += 1
            if acyl >= 2:
                seen.add(key)
                sizes.append(len(ring))
    return sorted(set(sizes))


def has_ring_nn_bond(mol: Chem.Mol) -> bool:
    """R3：检测是否存在环内 N–N 键（偶氮/哒嗪等非规范环系）。"""
    return any(
        b.IsInRing() and b.GetBeginAtom().GetSymbol() == "N" and b.GetEndAtom().GetSymbol() == "N"
        for b in mol.GetBonds()
    )


def has_benzocyclopropene_3ring(mol: Chem.Mol) -> bool:
    """R10：检测含 >=2 个芳香原子的高张力三元环（苯并环丙烯并环，疑似数字化成键畸变）。"""
    ri = mol.GetRingInfo()
    return any(
        len(ring) == 3 and sum(1 for idx in ring if mol.GetAtomWithIdx(idx).GetIsAromatic()) >= 2
        for ring in ri.AtomRings()
    )


def extract_substructure_smiles(mol: Chem.Mol, atom_idx: int, radius: int) -> str:
    """提取指定原子与半径对应的 Morgan 局部子结构环境 SMILES。"""
    if radius == 0:
        return mol.GetAtomWithIdx(atom_idx).GetSmarts()
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
    if not env:
        return mol.GetAtomWithIdx(atom_idx).GetSmarts()
    amap = {}
    sub = Chem.PathToSubmol(mol, env, atomMap=amap)
    if sub is None:
        return ""
    try:
        return Chem.MolToSmiles(sub, canonical=True, rootedAtAtom=amap.get(atom_idx, -1))
    except Exception:
        return Chem.MolToSmiles(sub, canonical=True)


# ==============================================================================
# Module 1: 原始数据读取与 RDKit 分子解析
# ==============================================================================
def module1_ingest_and_parse(in_raw: str) -> list[dict]:
    """读取 10,066 条原始 data.csv，解析每条重复单元 SMILES 并提取全部基础分子拓扑特征。"""
    raw = pd.read_csv(in_raw, encoding="utf-8-sig")
    assert len(raw) == 10066, f"Expected 10,066 raw records, got {len(raw)}"

    records = []
    for idx, row in raw.iterrows():
        pi = int(row["PI number"])
        smi = str(row["SMILES-Repeating unit"]).strip()
        tg = float(row["Tg( deg C)"])
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"RDKit failed to parse PI {pi}"

        stars = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        star_degs = sorted(a.GetDegree() for a in stars)
        ring_sizes = detect_imide_ring_sizes(mol)
        metals = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in METAL_SYMBOLS})

        records.append({
            "Source_Row": idx + 2,
            "PI number": pi,
            "PI name": row.get("PI name", ""),
            "Data_Block": get_data_block(pi),
            "Original_SMILES_Polymer": row.get("SMILES-Polymer", ""),
            "Original_SMILES_Repeating_Unit": smi,
            "Canonical_SMILES_Stereo": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
            "Canonical_SMILES_NoStereo": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False),
            "Tg_C": tg,
            "Star_Count": len(stars),
            "Star_Atom_Degrees": ",".join(map(str, star_degs)),
            "Star_Deg_List": star_degs,
            "Fragment_Count": len(Chem.GetMolFrags(mol)),
            "Imide_Ring_Sizes_List": ring_sizes,
            "Imide_Ring_Sizes_v3": ",".join(map(str, ring_sizes)) if ring_sizes else "NONE",
            "NN_Ring_Flag": has_ring_nn_bond(mol),
            "BCP_3Ring_Flag": has_benzocyclopropene_3ring(mol),
            "Metal_List": metals,
            "Metal_Symbols": ",".join(metals) if metals else "None",
            "Radical_Electrons": sum(1 for a in mol.GetAtoms() if a.GetNumRadicalElectrons() > 0),
            "Net_Formal_Charge": Chem.GetFormalCharge(mol),
            "Excluded_Stage": "",
            "Exclusion_Reasons": [],
            "_mol": mol,
        })
    return records


# ==============================================================================
# Module 2: 基础结构合规初筛（连接点 / 酰亚胺环 / 多片段 / 立体挂起 / Tg 冲突）
# ==============================================================================
def module2_base_structural_screening(records: list[dict]) -> dict[str, int]:
    """执行第一层基础过滤：必须恰好含 2 个聚合连接点 *、存在环状酰亚胺、单片段、非立体挂起、无同结构 Tg 冲突。"""
    dropped = Counter()
    for r in records:
        if r["Star_Count"] != 2:
            r["Exclusion_Reasons"].append("LINKAGE_NOT_2")
        if not r["Imide_Ring_Sizes_List"]:
            r["Exclusion_Reasons"].append("NO_STRICT_IMIDE_MATCH")
        if r["Fragment_Count"] != 1:
            r["Exclusion_Reasons"].append("R1_MULTIFRAGMENT")
        if r["PI number"] in PSEUDO_ASYMMETRIC_REVIEW_HOLD_PIS:
            r["Exclusion_Reasons"].append("STEREO_REVIEW_PSEUDO_ASYMMETRIC")

        if r["Exclusion_Reasons"]:
            r["Excluded_Stage"] = "Module2_BaseScreening"
            dropped[r["Exclusion_Reasons"][0]] += 1

    # 对通过基础筛选的记录检查：完全相同 Canonical SMILES 是否存在 Tg 数值冲突
    by_can = defaultdict(list)
    for r in records:
        if not r["Exclusion_Reasons"]:
            by_can[r["Canonical_SMILES_Stereo"]].append(r)

    for grp in by_can.values():
        if len(grp) > 1:
            tgs = {round(r["Tg_C"], 6) for r in grp}
            grp_sorted = sorted(grp, key=lambda x: x["PI number"])
            if len(tgs) > 1:
                for r in grp_sorted:
                    r["Exclusion_Reasons"].append("DUPLICATE_STRUCTURE_TG_CONFLICT")
                    r["Excluded_Stage"] = "Module2_BaseScreening"
                    dropped["DUPLICATE_STRUCTURE_TG_CONFLICT"] += 1
            else:
                for r in grp_sorted[1:]:
                    r["Exclusion_Reasons"].append("DUPLICATE_CANONICAL_SMILES")
                    r["Excluded_Stage"] = "Module2_BaseScreening"
                    dropped["DUPLICATE_CANONICAL_SMILES"] += 1
    return dict(dropped)


# ==============================================================================
# Module 3: 环拓扑与严格 5/6 元酰亚胺环净化（R3 / R4 / R5 / R7）
# ==============================================================================
def module3_ring_topology_purification(records: list[dict]) -> dict[str, int]:
    """剔除含环内 N–N 键（R3）以及含 4 元（R5）或 >6 元（R4/R7）非规范酰亚胺环的结构。"""
    dropped = Counter()
    for r in records:
        if r["Exclusion_Reasons"]:
            continue
        reasons = []
        if r["NN_Ring_Flag"]:
            reasons.append("R3_NN_RING")
        bad_sizes = [sz for sz in r["Imide_Ring_Sizes_List"] if sz not in (5, 6)]
        if bad_sizes:
            if any(sz < 5 for sz in bad_sizes):
                reasons.append("R5_R7_IMIDE_RING_LT5")
            if any(sz > 6 for sz in bad_sizes):
                reasons.append("R4_R7_IMIDE_RING_GT6")
        if reasons:
            r["Exclusion_Reasons"].extend(reasons)
            r["Excluded_Stage"] = "Module3_RingTopology"
            dropped["|".join(reasons)] += 1
    return dict(dropped)


# ==============================================================================
# Module 4: 展开计数 Morgan 指纹完全重复去重（R6_FP_DUP_TIEBREAK）
# ==============================================================================
def module4_morgan_fingerprint_dedup(records: list[dict]) -> int:
    """在结构规范候选集上计算展开计数 Morgan 指纹，完全一致的指纹组仅保留最小 PI 编号（R6）。"""
    fp_groups = defaultdict(list)
    for r in records:
        if r["Exclusion_Reasons"]:
            continue
        fp = AllChem.GetMorganFingerprint(r["_mol"], radius=3, useCounts=True, useChirality=True)
        nz = fp.GetNonzeroElements()
        r["_fp_dict"] = nz
        fp_groups[tuple(sorted(nz.items()))].append(r)

    n_dropped = 0
    for grp in fp_groups.values():
        if len(grp) > 1:
            grp_sorted = sorted(grp, key=lambda x: x["PI number"])
            for r in grp_sorted[1:]:
                r["Exclusion_Reasons"].append("R6_FP_DUP_TIEBREAK")
                r["Excluded_Stage"] = "Module4_MorganDedup"
                n_dropped += 1
    return n_dropped


# ==============================================================================
# Module 5: v4 干净实验尺度剥离与化学价态净化（R8–R12）
# ==============================================================================
def module5_v4_regime_and_hygiene(records: list[dict]) -> dict[str, int]:
    """
    执行 v4 核心清洗规则（零按 Tg 数值删样）：
      - R8: 剥离系统性偏高 +100~157 ℃ 的异质高偏置区块 A（PI <= 4215）
      - R9: 剔除任一 * 哑原子连接度 != 1（二价桥连/环内 *）
      - R10: 剔除三元苯并环丙烯并环畸变结构
      - R11: 剔除含金属原子的金属盐/离聚体
      - R12: 剔除含未配对自由基电子或净形式电荷 != 0 的价态异常结构
    """
    dropped = Counter()
    for r in records:
        if r["Exclusion_Reasons"]:
            continue
        reasons = []
        if r["Data_Block"] == "A_PI_0001_4215":
            reasons.append("R8_BLOCK_A_HIGH_BIAS_REGIME")
        if any(d != 1 for d in r["Star_Deg_List"]):
            reasons.append("R9_STAR_DEGREE_NOT_1")
        if r["BCP_3Ring_Flag"]:
            reasons.append("R10_BENZOCYCLOPROPENE_3RING")
        if r["Metal_List"]:
            reasons.append("R11_METAL_IONOMER")
        if r["Radical_Electrons"] > 0 or r["Net_Formal_Charge"] != 0:
            reasons.append("R12_RADICAL_OR_NONNEUTRAL_CHARGE")
        if reasons:
            r["Exclusion_Reasons"].extend(reasons)
            r["Excluded_Stage"] = "Module5_V4RegimeAndHygiene"
            for code in reasons:
                dropped[code] += 1
            if "R8_BLOCK_A_HIGH_BIAS_REGIME" in reasons:
                dropped["_NET_BLOCK_A"] += 1
            else:
                dropped["_NET_BLOCK_CD_HYGIENE"] += 1
    return dict(dropped)


# ==============================================================================
# Module 6: v4 无碰撞展开计数 Morgan 指纹矩阵生成（3,157 × 17,376）
# ==============================================================================
def module6_build_morgan_v4(v4_recs: list[dict]) -> tuple[list[int], dict[int, str], int]:
    """按文档频率降序（并列按 Morgan ID 升序）构建 17,376 维词表并统计非零元素。"""
    doc_freq = Counter()
    for r in v4_recs:
        for mid in r["_fp_dict"].keys():
            doc_freq[int(mid)] += 1
    ordered_mids = sorted(doc_freq.keys(), key=lambda m: (-doc_freq[m], m))
    mid_to_fid = {m: f"FP_{i:05d}" for i, m in enumerate(ordered_mids, start=1)}
    nnz = sum(len(r["_fp_dict"]) for r in v4_recs)
    return ordered_mids, mid_to_fid, nnz


# ==============================================================================
# Module 7: 11 项自动化质量审计 + 核验/写出
# ==============================================================================
def module7_audit_and_export(
    root: str,
    records: list[dict],
    v4_recs: list[dict],
    ordered_mids: list[int],
    mid_to_fid: dict[int, str],
    nnz: int,
    verify_only: bool,
) -> int:
    ref_v4 = os.path.join(root, "data", "PI_Tg_Primary_Dataset_v4.csv")
    ref_status = os.path.join(root, "data", "PI_Tg_Stage13_Full_Status.csv")
    ref_fp = os.path.join(root, "fingerprints", "Morgan_Fingerprint_Matrix_v4.csv")
    ref_keys = os.path.join(root, "references", "selected_keys.pickle")

    # 11 项内部质量审计
    n_v4 = len(v4_recs)
    assert len(records) == 10066
    assert n_v4 == 3157, f"Expected 3,157 v4 records, got {n_v4}"
    assert len({r["Canonical_SMILES_Stereo"] for r in v4_recs}) == n_v4, "Stereo duplicate found!"
    assert len({r["Canonical_SMILES_NoStereo"] for r in v4_recs}) == n_v4, "NoStereo duplicate found!"
    assert all(r["Star_Atom_Degrees"] == "1,1" for r in v4_recs), "Non-monovalent * found!"
    assert all(all(sz in (5, 6) for sz in r["Imide_Ring_Sizes_List"]) for r in v4_recs), "Non-5/6 imide found!"
    assert all(r["Radical_Electrons"] == 0 and r["Net_Formal_Charge"] == 0 for r in v4_recs), "Valence/charge error!"
    assert all(not r["Metal_List"] and not r["BCP_3Ring_Flag"] and not r["NN_Ring_Flag"] for r in v4_recs)
    fp_sigs_stereo = {tuple(sorted(r["_fp_dict"].items())) for r in v4_recs}
    fp_sigs_nostereo = {
        tuple(sorted(AllChem.GetMorganFingerprint(r["_mol"], 3, useCounts=True, useChirality=False).GetNonzeroElements().items()))
        for r in v4_recs
    }
    assert len(fp_sigs_stereo) == n_v4 and len(fp_sigs_nostereo) == n_v4, "Fingerprint duplicate found!"

    author_hit_str = "N/A"
    if os.path.exists(ref_keys):
        with open(ref_keys, "rb") as f:
            auth_keys = [int(k) for k in pickle.load(f)]
        hits = sum(1 for k in auth_keys if k in set(ordered_mids))
        assert hits == len(auth_keys), f"Author key mismatch: {hits}/{len(auth_keys)}"
        author_hit_str = f"{hits}/{len(auth_keys)} (100%)"

    tgs = np.array([r["Tg_C"] for r in v4_recs], dtype=np.float64)
    print(f"\n[Module 7] 11-Point Automated Quality Audit: ALL PASS")
    print(f"           v4 Count={n_v4:,} | Tg range={tgs.min():.1f}–{tgs.max():.1f} °C | Mean={tgs.mean():.3f} °C | Median={np.median(tgs):.3f} °C")
    print(f"           Morgan v4=({n_v4}, {len(ordered_mids)}), nnz={nnz:,} | Author 121 keys={author_hit_str}")

    if verify_only:
        ref = pd.read_csv(ref_v4, encoding="utf-8-sig")
        got_pis = [r["PI number"] for r in v4_recs]
        ref_pis = ref["PI number"].astype(int).tolist()
        extra = sorted(set(got_pis) - set(ref_pis))
        missing = sorted(set(ref_pis) - set(got_pis))
        print(f"[VERIFY] PI set exact match: {got_pis == ref_pis} (extra={len(extra)}, missing={len(missing)})")
        assert got_pis == ref_pis
        max_tg_diff = float(np.max(np.abs(tgs - ref["Tg_C"].to_numpy(dtype=np.float64))))
        print(f"[VERIFY] Max Tg diff: {max_tg_diff:.2e}")
        assert max_tg_diff == 0.0
        if os.path.exists(ref_fp):
            fp_ref = pd.read_csv(ref_fp, encoding="utf-8-sig")
            ref_mids = fp_ref.drop_duplicates("Feature_ID").sort_values("Feature_ID")["Morgan_Identifier"].astype(int).tolist()
            assert ordered_mids == ref_mids and nnz == len(fp_ref)
            print(f"[VERIFY] Morgan matrix exact vocab & nnz match: True ({len(ordered_mids)} features, {nnz:,} nnz)")
        print("[VERIFY] 100% EXACT MATCH with frozen v4 dataset and Morgan v4 fingerprint matrix!")
        return 0

    # 完整写出模式（重建 v4 主集、10,066 全量状态守恒表及 4 个 Morgan v4 文件）
    out_data_dir = os.path.join(root, "data")
    out_fp_dir = os.path.join(root, "fingerprints")
    os.makedirs(out_data_dir, exist_ok=True)
    os.makedirs(out_fp_dir, exist_ok=True)

    v4_cols = [
        "Dataset_ID", "PI number", "Source_Row", "PI name", "Data_Block",
        "Original_SMILES_Polymer", "Original_SMILES_Repeating_Unit",
        "Canonical_SMILES_Stereo", "Canonical_SMILES_NoStereo", "Tg_C",
        "Star_Count", "Star_Atom_Degrees", "Fragment_Count", "Imide_Ring_Sizes_v3",
        "Radical_Electrons", "Net_Formal_Charge", "Metal_Symbols",
    ]
    pd.DataFrame([{c: r[c] for c in v4_cols} for r in v4_recs]).to_csv(ref_v4, index=False, encoding="utf-8-sig")

    status_rows = []
    for r in records:
        status_rows.append({
            "PI number": r["PI number"],
            "Source_Row": r["Source_Row"],
            "Data_Block": r["Data_Block"],
            "Tg_C": r["Tg_C"],
            "V4_Status": "V4_PRIMARY" if not r["Exclusion_Reasons"] else f"EXCLUDED_{r['Excluded_Stage']}",
            "V4_Rule": "|".join(r["Exclusion_Reasons"]) if r["Exclusion_Reasons"] else "INCLUDED_V4",
        })
    pd.DataFrame(status_rows).to_csv(ref_status, index=False, encoding="utf-8-sig")

    trip_rows, map_rows, meta_rows = [], [], []
    for r in v4_recs:
        mol = r["_mol"]
        bit_info = {}
        fp = AllChem.GetMorganFingerprint(mol, radius=3, useCounts=True, useChirality=True, bitInfo=bit_info)
        nz = fp.GetNonzeroElements()
        meta_rows.append({
            "Dataset_ID": r["Dataset_ID"],
            "PI number": r["PI number"],
            "Source_Row": r["Source_Row"],
            "Data_Block": r["Data_Block"],
            "Tg_C": r["Tg_C"],
            "Nonzero_Feature_Count": len(nz),
            "Total_Feature_Count_Sum": int(sum(nz.values())),
        })
        for mid, cnt in sorted(nz.items(), key=lambda kv: mid_to_fid[int(kv[0])]):
            fid = mid_to_fid[int(mid)]
            trip_rows.append({
                "Dataset_ID": r["Dataset_ID"],
                "PI number": r["PI number"],
                "Feature_ID": fid,
                "Morgan_Identifier": int(mid),
                "Count": int(cnt),
            })
            occ = bit_info.get(int(mid), ())
            atom_idx, rad = occ[0] if occ else (-1, -1)
            env_smi = extract_substructure_smiles(mol, atom_idx, rad) if atom_idx >= 0 else ""
            map_rows.append({
                "Dataset_ID": r["Dataset_ID"],
                "PI number": r["PI number"],
                "Feature_ID": fid,
                "Morgan_Identifier": int(mid),
                "Radius": int(rad),
                "Count": int(cnt),
                "Environment_SMILES": env_smi,
            })

    pd.DataFrame(trip_rows).to_csv(ref_fp, index=False, encoding="utf-8-sig")
    pd.DataFrame(meta_rows).to_csv(os.path.join(out_fp_dir, "Morgan_Metadata_v4.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(map_rows).to_csv(os.path.join(out_fp_dir, "Morgan_Substructure_Mapping_v4.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_fp_dir, "Morgan_Parameters_v4.json"), "w", encoding="utf-8") as f:
        json.dump({
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "rdkit_version": RDKIT_VERSION,
            "n_samples": len(v4_recs),
            "n_features": len(ordered_mids),
            "nnz": nnz,
            "radius": 3,
            "useCounts": True,
            "useChirality": True,
            "v4_sha256": sha256_file(ref_v4),
            "fp_sha256": sha256_file(ref_fp),
        }, f, ensure_ascii=False, indent=2)
    print("[DONE] Rebuilt v4 dataset, 10,066 status table, and Morgan v4 fingerprints from data.csv.")
    return 0


# ==============================================================================
# Module 8: v4 -> v5 独立物理上限审计（R13: Tg_C <= 500.0 ℃，零低温误删）
# ==============================================================================
def module8_build_v5_physical_ceiling(
    root: str,
    v4_recs: list[dict],
    verify_only: bool,
) -> int:
    """
    从冻结 v4（3,157 条）应用单一、零模型泄漏的物理上限规则 R13 (Tg_C <= 500.0 ℃)：
      - 低温端（90–128 ℃）全部为含硅氧烷或长脂肪链柔性结构，物理合理，0 条剔除；
      - 高温端（Tg > 500.0 ℃）35 条 100% 来自区块 C，含多组开尔文(K)/热分解温度(Td)错标实锤；
      - 输出 v5 主数据集（3,122 条）与 35 条剔除审计表，保持 v4 完全只读不动。
    """
    ref_v5 = os.path.join(root, "data", "PI_Tg_Primary_Dataset_v5.csv")
    ref_audit = os.path.join(root, "data", "PI_Tg_v4_to_v5_Excluded_Audit.csv")

    v5_recs = [r for r in v4_recs if r["Tg_C"] <= V5_TG_UPPER_LIMIT_C]
    v5_excl = [r for r in v4_recs if r["Tg_C"] > V5_TG_UPPER_LIMIT_C]
    assert len(v5_recs) == 3122 and len(v5_excl) == 35, (
        f"Unexpected v5 counts: kept={len(v5_recs)}, excluded={len(v5_excl)}"
    )
    assert all(r["Data_Block"] == "C_PI_5891_8047" for r in v5_excl), "Unexpected non-Block-C R13 exclusion!"

    tgs_v5 = np.array([r["Tg_C"] for r in v5_recs], dtype=np.float64)
    print(
        f"[Module 8] v4 -> v5 Physical Ceiling (R13)   : {len(v4_recs):6,d} -> {len(v5_recs):6,d} "
        f"(excluded {len(v5_excl):,d} Block-C Tg>{V5_TG_UPPER_LIMIT_C:.0f} °C | v5 range={tgs_v5.min():.1f}–{tgs_v5.max():.1f} °C)"
    )

    if verify_only:
        if os.path.exists(ref_v5):
            ref5 = pd.read_csv(ref_v5, encoding="utf-8-sig")
            got5_pis = [r["PI number"] for r in v5_recs]
            ref5_pis = ref5["PI number"].astype(int).tolist()
            assert got5_pis == ref5_pis, "v5 PI set mismatch!"
            max_diff5 = float(np.max(np.abs(tgs_v5 - ref5["Tg_C"].to_numpy(dtype=np.float64))))
            assert max_diff5 == 0.0, f"v5 Tg diff mismatch: {max_diff5}"
            print(f"[VERIFY] v5 exact match: True ({len(v5_recs):,} rows, max Tg diff={max_diff5:.2e})")
        return 0

    v5_cols = [
        "Dataset_ID", "Dataset_ID_v4", "PI number", "Source_Row", "PI name", "Data_Block",
        "Original_SMILES_Polymer", "Original_SMILES_Repeating_Unit",
        "Canonical_SMILES_Stereo", "Canonical_SMILES_NoStereo", "Tg_C",
        "Star_Count", "Star_Atom_Degrees", "Fragment_Count", "Imide_Ring_Sizes_v3",
        "Radical_Electrons", "Net_Formal_Charge", "Metal_Symbols",
    ]
    v5_rows = []
    for i, r in enumerate(v5_recs, start=1):
        row_out = {c: r[c] for c in v5_cols if c not in ("Dataset_ID", "Dataset_ID_v4")}
        row_out["Dataset_ID"] = f"PIV5-{i:05d}"
        row_out["Dataset_ID_v4"] = r["Dataset_ID"]
        v5_rows.append(row_out)
    pd.DataFrame(v5_rows)[v5_cols].to_csv(ref_v5, index=False, encoding="utf-8-sig")

    audit_rows = []
    for r in sorted(v5_excl, key=lambda x: x["Tg_C"], reverse=True):
        audit_rows.append({
            "Dataset_ID_v4": r["Dataset_ID"],
            "PI number": r["PI number"],
            "Source_Row": r["Source_Row"],
            "Data_Block": r["Data_Block"],
            "Tg_C": r["Tg_C"],
            "Tg_minus_273_15_C": round(r["Tg_C"] - 273.15, 2),
            "Exclusion_Rule": "R13_UNPHYSICAL_HIGH_TG_GT_500C",
            "Physical_Rationale": "Above the study-specific 500 C cutoff; units and property identity require review",
            "Canonical_SMILES_Stereo": r["Canonical_SMILES_Stereo"],
        })
    pd.DataFrame(audit_rows).to_csv(ref_audit, index=False, encoding="utf-8-sig")
    print(f"[DONE] Exported v5 dataset ({len(v5_rows):,} rows) and R13 exclusion audit ({len(audit_rows)} rows).")
    return 0


def run_pipeline(root: str, verify_only: bool = False) -> int:
    in_raw = os.path.join(root, "data", "data.csv")
    print("=" * 84)
    print(f"End-to-End 10,066 -> v4 -> v5 Data Cleaning & Morgan Pipeline | RDKit {RDKIT_VERSION}")
    print("=" * 84)

    # Module 1
    records = module1_ingest_and_parse(in_raw)
    rem = len(records)
    print(f"[Module 1] Raw Ingestion & RDKit Parsing     : {rem:6,d} -> {rem:6,d} (0 parse failures)")

    # Module 2
    m2 = module2_base_structural_screening(records)
    rem2 = sum(1 for r in records if not r["Exclusion_Reasons"])
    print(f"[Module 2] Base Structural Screening         : {rem:6,d} -> {rem2:6,d} (dropped {rem - rem2:,d}: {m2})")

    # Module 3
    m3 = module3_ring_topology_purification(records)
    rem3 = sum(1 for r in records if not r["Exclusion_Reasons"])
    print(f"[Module 3] Ring Topology & 5/6 Imide (R3-R7) : {rem2:6,d} -> {rem3:6,d} (dropped {rem2 - rem3:,d}: {m3})")

    # Module 4
    m4 = module4_morgan_fingerprint_dedup(records)
    rem4 = sum(1 for r in records if not r["Exclusion_Reasons"])
    print(f"[Module 4] Morgan Fingerprint Dedup (R6)     : {rem3:6,d} -> {rem4:6,d} (dropped {m4:,d})")

    # Module 5
    m5 = module5_v4_regime_and_hygiene(records)
    rem5 = sum(1 for r in records if not r["Exclusion_Reasons"])
    print(f"[Module 5] v4 Regime & Hygiene (R8-R12)      : {rem4:6,d} -> {rem5:6,d} (Block A={m5.get('_NET_BLOCK_A',0):,d}, C+D Hygiene={m5.get('_NET_BLOCK_CD_HYGIENE',0):,d})")

    # 收集并按 PI 升序编号
    v4_recs = sorted([r for r in records if not r["Exclusion_Reasons"]], key=lambda x: x["PI number"])
    for i, r in enumerate(v4_recs, start=1):
        r["Dataset_ID"] = f"PIV4-{i:05d}"

    # Module 6
    ordered_mids, mid_to_fid, nnz = module6_build_morgan_v4(v4_recs)
    print(f"[Module 6] Unfolded Morgan Count Matrix      : {len(v4_recs):,d} x {len(ordered_mids):,d} (nnz={nnz:,d})")

    # Module 7 (v4 audit & export/verify)
    rc7 = module7_audit_and_export(root, records, v4_recs, ordered_mids, mid_to_fid, nnz, verify_only)
    if rc7 != 0:
        return rc7

    # Module 8 (v4 -> v5 physical ceiling R13 audit & export/verify)
    return module8_build_v5_physical_ceiling(root, v4_recs, verify_only)


def main() -> int:
    parser = argparse.ArgumentParser(description="8-Module Standalone 10,066 -> v4 -> v5 & Morgan v4 Pipeline")
    default_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parser.add_argument("--root", default=default_root, help="Workspace root containing data/data.csv")
    parser.add_argument("--verify-only", action="store_true", help="Verify exact match against frozen v4 and v5 without overwriting")
    args = parser.parse_args()
    return run_pipeline(args.root, verify_only=args.verify_only)


if __name__ == "__main__":
    raise SystemExit(main())
