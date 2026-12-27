#!/usr/bin/env python3
"""Stage 15 — Pure FFNN Optimization (Plan 1 + Plan 2 + Plan 3) with Controlled Ablation.

Strict Scientific Protocol:
1. Pure FFNN ONLY (zero GBDT / GNN / Transformer comparisons).
2. Fold-level preprocessing: all feature selection, scalers, clipping, checkpoint selection, and
   architecture weights are fitted exclusively inside training folds.
3. Exact controlled ablation:
   - Baseline: Stage 14 v4 FFNN (N=3,157; Dev=2,525 / Test=632; Test R2=0.7068, MAE=25.163 C).
   - Ablation A (Plan 2 + Plan 3 on FROZEN v4, identical 2,525 / 632 split): measures
     modeling + feature gain with zero label/row changes.
   - Ablation B (Plan 1 + Plan 2 + Plan 3 on AUDITED v5, N=3,122; inherited Dev=2,502 / Test=620
     mask with R13 Tg_C <= 500.0 C): evaluates the combined protocol after filtering.
4. Bonus zero-cost validation: blind-predicts the 3 novel polyimides from CEJ 2023 Table 2
   (#1, #2, #3) using the final v5 Pure-FFNN ensemble.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger, __version__ as RDKIT_VERSION
from rdkit.Chem import Descriptors, GraphDescriptors, MACCSkeys, MolSurf, rdFingerprintGenerator, rdMolDescriptors
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

RDLogger.DisableLog("rdApp.*")

# Resolve workspace root cleanly for both Windows and Ubuntu
_WS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = _WS_ROOT
IN_V4 = os.path.join(ROOT, "data", "PI_Tg_Primary_Dataset_v4.csv")
IN_V5 = os.path.join(ROOT, "data", "PI_Tg_Primary_Dataset_v5.csv")
IN_FP_V4 = os.path.join(ROOT, "fingerprints", "Morgan_Fingerprint_Matrix_v4.csv")
IN_SPLIT_V4 = os.path.join(ROOT, "models", "v4_ffnn", "v4_ffnn_split_ids.csv")
IN_V4_CFG = os.path.join(ROOT, "models", "v4_ffnn", "v4_ffnn_config.json")
IN_V4_TEST_PRED = os.path.join(ROOT, "models", "v4_ffnn", "v4_ffnn_test_predictions.csv")

OUT_MODELS = os.path.join(ROOT, "models", "v5_ffnn")
OUT_FIGS = os.path.join(ROOT, "Stage15_Enhanced_FFNN", "figures")
os.makedirs(OUT_MODELS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Original CEJ 2023 Table 2 novel polyimides for independent sanity-check blind test
CEJ2023_TABLE2_NOVEL = [
    {
        "id": "CEJ2023_Novel_#1",
        "smiles": "*c1ccc(N2C(=O)c3ccc(S(=O)(=O)c4ccc5c(c4)C(=O)N(*)C5=O)cc3C2=O)cc1",
        "paper_ml_tg_C": 366.7,
        "paper_md_tg_C": 329.72,
    },
    {
        "id": "CEJ2023_Novel_#2",
        "smiles": "*c1ccc(N2C(=O)c3ccc4c5c(ccc(c35)C2=O)C(=O)N(*)C4=O)cc1",
        "paper_ml_tg_C": 383.16,
        "paper_md_tg_C": 409.5,
    },
    {
        "id": "CEJ2023_Novel_#3",
        "smiles": "*c1ccc(N2C(=O)c3ccc4c5ccc6c7c(cnc(c8ncc(c3c48)C2=O)c75)C(=O)N(*)C6=O)cc1",
        "paper_ml_tg_C": 420.03,
        "paper_md_tg_C": 390.24,
    },
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# MODULE 1: Plan 2 — Polymer-Physics 2D Descriptors & Multi-Scale Fingerprints
# ==============================================================================
SMARTS_PATTERNS = {
    "imide_5": Chem.MolFromSmarts("[#7R1]1[#6](=O)[#6][#6][#6](=O)1"),
    "imide_6": Chem.MolFromSmarts("[#7R1]1[#6](=O)[#6][#6][#6][#6](=O)1"),
    "ether_ArOAr": Chem.MolFromSmarts("[c]-[OX2]-[c]"),
    "ether_aliph": Chem.MolFromSmarts("[CX4]-[OX2]-[C,c]"),
    "thioether": Chem.MolFromSmarts("[#6]-[SX2]-[c,#6]"),
    "siloxane": Chem.MolFromSmarts("[Si]-[OX2]-[Si]"),
    "sulfonyl": Chem.MolFromSmarts("[#6]-S(=O)(=O)-[#6]"),
    "ketone_ArCOAr": Chem.MolFromSmarts("c-C(=O)-c"),
    "amide": Chem.MolFromSmarts("[#6]-C(=O)-[NX3H1]-[#6]"),
    "ester": Chem.MolFromSmarts("[#6]-C(=O)-O-[#6]"),
    "cf3": Chem.MolFromSmarts("[CX4](F)(F)F"),
    "hexafluoro_bridge": Chem.MolFromSmarts("C(C(F)(F)F)(C(F)(F)F)"),
    "isopropylidene": Chem.MolFromSmarts("[c]-C([CH3])([CH3])-[c]"),
    "methylene_bridge": Chem.MolFromSmarts("[c]-[CH2]-[c]"),
    "aliph_ch2": Chem.MolFromSmarts("[CH2X4]"),
    "aliph_ch3": Chem.MolFromSmarts("[CH3X4]"),
    "fluoro_arom": Chem.MolFromSmarts("c-F"),
    "cyano": Chem.MolFromSmarts("C#N"),
    "pyridine_n": Chem.MolFromSmarts("[nX2]"),
    "five_het_arom": Chem.MolFromSmarts("[a]1[a][a][a][a]1"),
    "cardo_quat_c": Chem.MolFromSmarts("[CX4;R](c)(c)"),
    "hydroxy_or_nh": Chem.MolFromSmarts("[OX2H,NX3H1,NX3H2]"),
    "biphenyl_link": Chem.MolFromSmarts("c1ccccc1-c2ccccc2"),
}


def cap_stars_with_methyl(mol: Chem.Mol) -> Chem.Mol:
    """Replace polymerization attachment points '*' with methyl carbon for valid 2D physics descriptors."""
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(6)
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(False)
    capped = rw.GetMol()
    try:
        Chem.SanitizeMol(capped)
    except Exception:
        capped = mol
    return capped


def compute_backbone_and_isomer_features(mol: Chem.Mol) -> dict[str, float]:
    """Extract polymer-specific backbone topology, flexibility, and para/meta/ortho benzene ratios."""
    stars = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    n_atoms = mol.GetNumAtoms()
    n_heavy = max(1, sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1))

    # 1. Shortest path between the two '*' attachment points
    backbone_atoms: set[int] = set()
    backbone_path_len = 0.0
    backbone_rot_bonds = 0.0
    backbone_arom_bonds = 0.0
    if len(stars) == 2:
        try:
            path = Chem.GetShortestPath(mol, stars[0], stars[1])
            if len(path) >= 2:
                backbone_path_len = float(len(path) - 1)
                path_set = set(path)
                backbone_atoms.update(path_set)
                # Include all atoms of rings traversed by the shortest path
                ri = mol.GetRingInfo()
                for ring in ri.AtomRings():
                    if len(path_set.intersection(ring)) >= 2:
                        backbone_atoms.update(ring)
                # Count rotatable vs aromatic bonds along the shortest path
                for u, v in zip(path[:-1], path[1:]):
                    b = mol.GetBondBetweenAtoms(u, v)
                    if b is None:
                        continue
                    if b.GetIsAromatic():
                        backbone_arom_bonds += 1.0
                    elif (
                        b.GetBondType() == Chem.BondType.SINGLE
                        and not b.IsInRing()
                        and mol.GetAtomWithIdx(u).GetAtomicNum() > 0
                        and mol.GetAtomWithIdx(v).GetAtomicNum() > 0
                    ):
                        backbone_rot_bonds += 1.0
        except Exception:
            pass

    bb_heavy = sum(1 for idx in backbone_atoms if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1)
    backbone_heavy_frac = bb_heavy / n_heavy
    sidechain_heavy_frac = max(0.0, 1.0 - backbone_heavy_frac)

    # 2. Ring topology: fused rings & para / meta / ortho substitution on 6-membered benzene rings
    ri = mol.GetRingInfo()
    atom_rings = [set(r) for r in ri.AtomRings()]
    n_rings = len(atom_rings)
    fused_ring_count = 0
    for i in range(n_rings):
        for j in range(n_rings):
            if i != j and len(atom_rings[i].intersection(atom_rings[j])) >= 2:
                fused_ring_count += 1
                break

    n_para = 0
    n_meta = 0
    n_ortho = 0
    n_triplus = 0
    n_mono_pendent = 0
    for ring_tuple in ri.AtomRings():
        if len(ring_tuple) != 6:
            continue
        if not all(
            mol.GetAtomWithIdx(i).GetIsAromatic() and mol.GetAtomWithIdx(i).GetAtomicNum() == 6
            for i in ring_tuple
        ):
            continue
        ring_set = set(ring_tuple)
        # Find positions on the benzene ring that have exocyclic heavy/star neighbors
        sub_pos = []
        for pos, aidx in enumerate(ring_tuple):
            atom = mol.GetAtomWithIdx(aidx)
            exo = [nbr.GetIdx() for nbr in atom.GetNeighbors() if nbr.GetIdx() not in ring_set]
            if exo:
                sub_pos.append(pos)
        if len(sub_pos) == 1:
            n_mono_pendent += 1
        elif len(sub_pos) == 2:
            d = abs(sub_pos[0] - sub_pos[1])
            d = min(d, 6 - d)
            if d == 3:
                n_para += 1
            elif d == 2:
                n_meta += 1
            elif d == 1:
                n_ortho += 1
        elif len(sub_pos) >= 3:
            n_triplus += 1

    n_disub = max(1, n_para + n_meta + n_ortho)
    return {
        "n_heavy": float(n_heavy),
        "log_n_heavy": math.log1p(n_heavy),
        "backbone_path_len": backbone_path_len,
        "backbone_path_ratio": backbone_path_len / n_heavy,
        "backbone_heavy_frac": backbone_heavy_frac,
        "sidechain_heavy_frac": sidechain_heavy_frac,
        "backbone_rot_bonds": backbone_rot_bonds,
        "backbone_rot_frac": backbone_rot_bonds / max(1.0, backbone_path_len),
        "backbone_arom_frac": backbone_arom_bonds / max(1.0, backbone_path_len),
        "n_rings": float(n_rings),
        "rings_per_heavy": n_rings / n_heavy,
        "fused_ring_count": float(fused_ring_count),
        "fused_ring_frac": fused_ring_count / max(1, n_rings),
        "n_para_benz": float(n_para),
        "n_meta_benz": float(n_meta),
        "n_ortho_benz": float(n_ortho),
        "n_triplus_benz": float(n_triplus),
        "n_mono_pendent_benz": float(n_mono_pendent),
        "para_frac": n_para / n_disub,
        "meta_frac": n_meta / n_disub,
        "ortho_frac": n_ortho / n_disub,
        "para_per_heavy": n_para / n_heavy,
        "meta_per_heavy": n_meta / n_heavy,
        "pendent_benz_per_heavy": n_mono_pendent / n_heavy,
    }


def compute_single_molecule_physics(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    capped = cap_stars_with_methyl(mol)
    feats = compute_backbone_and_isomer_features(mol)
    n_heavy = feats["n_heavy"]

    # Elemental composition (excluding '*' atomic num 0)
    elem_counts = {z: 0 for z in (6, 7, 8, 9, 14, 15, 16, 17, 35)}
    n_arom_atoms = 0
    n_ring_atoms = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z in elem_counts:
            elem_counts[z] += 1
        if z > 1:
            if a.GetIsAromatic():
                n_arom_atoms += 1
            if a.IsInRing():
                n_ring_atoms += 1

    for sym, z in [("C", 6), ("N", 7), ("O", 8), ("F", 9), ("Si", 14), ("P", 15), ("S", 16), ("Cl", 17), ("Br", 35)]:
        feats[f"frac_{sym}"] = elem_counts[z] / n_heavy
    feats["arom_atom_frac"] = n_arom_atoms / n_heavy
    feats["ring_atom_frac"] = n_ring_atoms / n_heavy
    feats["hetero_atom_frac"] = (n_heavy - elem_counts[6]) / n_heavy

    # Functional group counts (log1p + density)
    for name, patt in SMARTS_PATTERNS.items():
        cnt = len(mol.GetSubstructMatches(patt)) if patt is not None else 0
        feats[f"fg_log_{name}"] = math.log1p(cnt)
        feats[f"fg_den_{name}"] = cnt / n_heavy

    # Global RDKit physicochemical & cohesive-energy descriptors on methyl-capped repeat unit
    mw = float(Descriptors.MolWt(capped))
    rotb = float(rdMolDescriptors.CalcNumRotatableBonds(capped))
    tpsa = float(MolSurf.TPSA(capped))
    lasa = max(1.0, float(MolSurf.LabuteASA(capped)))
    molmr = float(Descriptors.MolMR(capped))
    mollogp = float(Descriptors.MolLogP(capped))
    hbd = float(rdMolDescriptors.CalcNumHBD(capped))
    hba = float(rdMolDescriptors.CalcNumHBA(capped))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(capped))
    n_arom_r = float(rdMolDescriptors.CalcNumAromaticRings(capped))
    n_aliph_r = float(rdMolDescriptors.CalcNumAliphaticRings(capped))
    n_sat_r = float(rdMolDescriptors.CalcNumSaturatedRings(capped))
    n_arom_het = float(rdMolDescriptors.CalcNumAromaticHeterocycles(capped))
    n_aliph_het = float(rdMolDescriptors.CalcNumAliphaticHeterocycles(capped))
    n_spiro = float(rdMolDescriptors.CalcNumSpiroAtoms(capped))
    n_bridge = float(rdMolDescriptors.CalcNumBridgeheadAtoms(capped))
    k1 = float(GraphDescriptors.Kappa1(capped))
    k2 = float(GraphDescriptors.Kappa2(capped))
    k3 = float(GraphDescriptors.Kappa3(capped))
    hk_alpha = float(GraphDescriptors.HallKierAlpha(capped))
    bertz = float(GraphDescriptors.BertzCT(capped))
    balaban = float(GraphDescriptors.BalabanJ(capped))
    n_heavy_cap = max(1.0, float(capped.GetNumHeavyAtoms()))

    feats.update({
        "mw": mw,
        "log_mw": math.log1p(mw),
        "rotb": rotb,
        "rotb_per_heavy": rotb / n_heavy_cap,
        "tpsa": tpsa,
        "tpsa_per_heavy": tpsa / n_heavy_cap,
        "tpsa_per_asa": tpsa / lasa,
        "lasa": lasa,
        "lasa_per_heavy": lasa / n_heavy_cap,
        "molmr": molmr,
        "molmr_per_heavy": molmr / n_heavy_cap,
        "mollogp": mollogp,
        "mollogp_per_heavy": mollogp / n_heavy_cap,
        "hbd_per_heavy": hbd / n_heavy_cap,
        "hba_per_heavy": hba / n_heavy_cap,
        "fsp3": fsp3,
        "arom_rings_per_heavy": n_arom_r / n_heavy_cap,
        "aliph_rings_per_heavy": n_aliph_r / n_heavy_cap,
        "sat_rings_per_heavy": n_sat_r / n_heavy_cap,
        "arom_het_per_heavy": n_arom_het / n_heavy_cap,
        "aliph_het_per_heavy": n_aliph_het / n_heavy_cap,
        "spiro_per_heavy": n_spiro / n_heavy_cap,
        "bridgehead_per_heavy": n_bridge / n_heavy_cap,
        "kier_phi": (k1 * k2) / n_heavy_cap,
        "k1_per_heavy": k1 / n_heavy_cap,
        "k2_per_heavy": k2 / n_heavy_cap,
        "k3_per_heavy": k3 / n_heavy_cap,
        "hk_alpha_per_heavy": hk_alpha / n_heavy_cap,
        "bertz_per_heavy": bertz / n_heavy_cap,
        "balaban_j": balaban,
        "chi0v_per_heavy": float(GraphDescriptors.Chi0v(capped)) / n_heavy_cap,
        "chi1v_per_heavy": float(GraphDescriptors.Chi1v(capped)) / n_heavy_cap,
        "chi2v_per_heavy": float(GraphDescriptors.Chi2v(capped)) / n_heavy_cap,
        "chi3v_per_heavy": float(GraphDescriptors.Chi3v(capped)) / n_heavy_cap,
        "chi4v_per_heavy": float(GraphDescriptors.Chi4v(capped)) / n_heavy_cap,
        "max_abs_estate": float(Descriptors.MaxAbsEStateIndex(capped)),
        "min_estate": float(Descriptors.MinEStateIndex(capped)),
    })

    # Intensive VSA surface area fractions (cohesive energy / polarity / polarizability bins)
    for i in range(1, 15):
        fn = getattr(MolSurf, f"PEOE_VSA{i}")
        feats[f"peoe_vsa_frac_{i}"] = float(fn(capped)) / lasa
    for i in range(1, 11):
        fn = getattr(MolSurf, f"SMR_VSA{i}")
        feats[f"smr_vsa_frac_{i}"] = float(fn(capped)) / lasa
    for i in range(1, 13):
        fn = getattr(MolSurf, f"SlogP_VSA{i}")
        feats[f"slogp_vsa_frac_{i}"] = float(fn(capped)) / lasa

    # Sanitize NaN/Inf
    for k, v in list(feats.items()):
        if not math.isfinite(v):
            feats[k] = 0.0
    return feats


def build_multiscale_features(smiles_list: list[str]) -> dict[str, Any]:
    """Compute Physics Descriptors + MACCS + AtomPair + TopTorsion + FCFP for all SMILES."""
    t0 = time.time()
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512)
    fcfp_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=512,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )

    phys_rows = []
    maccs_list = []
    ap_list = []
    tt_list = []
    fcfp_list = []
    heavy_list = []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        phys = compute_single_molecule_physics(smi)
        phys_rows.append(phys)
        n_heavy = phys["n_heavy"]
        heavy_list.append(n_heavy)

        maccs = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
        ap_cnt = ap_gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        tt_cnt = tt_gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        fcfp_cnt = fcfp_gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)

        maccs_list.append(maccs)
        # Store density-scaled log1p for hashed counts so size invariance is baked in cleanly
        ap_list.append(np.log1p(ap_cnt / max(1.0, n_heavy) * 30.0))
        tt_list.append(np.log1p(tt_cnt / max(1.0, n_heavy) * 30.0))
        fcfp_list.append(np.log1p(fcfp_cnt / max(1.0, n_heavy) * 30.0))

    phys_names = list(phys_rows[0].keys())
    X_phys = np.array([[r[k] for k in phys_names] for r in phys_rows], dtype=np.float32)
    X_maccs = np.vstack(maccs_list).astype(np.float32)
    X_ap = np.vstack(ap_list).astype(np.float32)
    X_tt = np.vstack(tt_list).astype(np.float32)
    X_fcfp = np.vstack(fcfp_list).astype(np.float32)
    n_heavy_arr = np.array(heavy_list, dtype=np.float32)

    print(
        f"[Features] Computed in {time.time()-t0:.1f}s | "
        f"Phys={X_phys.shape}, MACCS={X_maccs.shape}, AP={X_ap.shape}, TT={X_tt.shape}, FCFP={X_fcfp.shape}"
    )
    return {
        "phys_names": phys_names,
        "X_phys": X_phys,
        "X_maccs": X_maccs,
        "X_ap": X_ap,
        "X_tt": X_tt,
        "X_fcfp": X_fcfp,
        "n_heavy": n_heavy_arr,
    }


def load_sparse_morgan_v4(v4_df: pd.DataFrame) -> tuple[csr_matrix, list[str]]:
    """Load unfolded Morgan r=3 count matrix aligned exactly to v4_df row order."""
    fp_df = pd.read_csv(IN_FP_V4)
    # Pivot triplet CSV (Dataset_ID, Feature_ID, Count) or inspect format
    cols = list(fp_df.columns)
    if {"Dataset_ID", "Feature_ID", "Count"}.issubset(cols):
        id_to_row = {did: i for i, did in enumerate(v4_df["Dataset_ID"].tolist())}
        feat_names = sorted(fp_df["Feature_ID"].unique().tolist())
        feat_to_col = {fid: j for j, fid in enumerate(feat_names)}
        rows = fp_df["Dataset_ID"].map(id_to_row).to_numpy(dtype=np.int32)
        cidx = fp_df["Feature_ID"].map(feat_to_col).to_numpy(dtype=np.int32)
        vals = fp_df["Count"].to_numpy(dtype=np.float32)
        mat = csr_matrix((vals, (rows, cidx)), shape=(len(v4_df), len(feat_names)), dtype=np.float32)
        return mat, feat_names
    else:
        raise ValueError(f"Unexpected Morgan matrix columns: {cols[:10]}")


def select_morgan_train_only(X_tr: csr_matrix, cov_target: float = 0.90) -> np.ndarray:
    """Leakage-free CountCov selection strictly inside training rows."""
    occ = np.asarray(X_tr.sum(axis=0)).ravel()
    order = np.argsort(-occ)
    total = float(occ.sum())
    csum = np.cumsum(occ[order])
    k = int(np.searchsorted(csum, cov_target * total)) + 1
    k = min(k, int((occ > 0).sum()))
    return np.sort(order[:k])


# ==============================================================================
# MODULE 2: Plan 3 — Pure FFNN Architectures (Dual-Branch, SwiGLU, Cross-Gated, Unified)
# ==============================================================================
class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25, act: str = "silu"):
        super().__init__()
        act_fn = nn.SiLU if act == "silu" else nn.GELU
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            act_fn(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = act_fn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class SwiGLUBlock(nn.Module):
    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim_in)
        self.w_gate = nn.Linear(dim_in, dim_hidden)
        self.w_val = nn.Linear(dim_in, dim_hidden)
        self.drop = nn.Dropout(dropout)
        self.w_out = nn.Linear(dim_hidden, dim_out)
        self.proj = nn.Linear(dim_in, dim_out) if dim_in != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.w_gate(h)) * self.w_val(h)
        out = self.w_out(self.drop(gated))
        return self.proj(x) + out


class DualBranchResFFNN(nn.Module):
    """Arch 1: Dual-branch Residual FFNN separating dense polymer physics from sparse multi-scale FPs."""

    def __init__(self, d_phys: int, d_fp: int, h_phys: int = 128, h_fp: int = 320, dropout: float = 0.25, in_drop: float = 0.10):
        super().__init__()
        self.phys_in = nn.Sequential(
            nn.Linear(d_phys, h_phys),
            nn.LayerNorm(h_phys),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
        )
        self.phys_res = ResMLPBlock(h_phys, dropout=dropout * 0.8, act="silu")

        self.fp_in = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(d_fp, h_fp),
            nn.LayerNorm(h_fp),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.fp_res = ResMLPBlock(h_fp, dropout=dropout, act="silu")

        self.head = nn.Sequential(
            nn.Linear(h_phys + h_fp, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        self.phys_skip = nn.Linear(h_phys, 1)

    def forward(self, x_phys: torch.Tensor, x_fp: torch.Tensor) -> torch.Tensor:
        hp = self.phys_res(self.phys_in(x_phys))
        hf = self.fp_res(self.fp_in(x_fp))
        h = torch.cat([hp, hf], dim=-1)
        return (self.head(h) + 0.25 * self.phys_skip(hp)).squeeze(-1)


class DualBranchSwiGLUFFNN(nn.Module):
    """Arch 2: Dual-branch SwiGLU FFNN for smooth multiplicative substructure x physics interactions."""

    def __init__(self, d_phys: int, d_fp: int, h_phys: int = 128, h_fp: int = 256, dropout: float = 0.25, in_drop: float = 0.10):
        super().__init__()
        self.phys_proj = nn.Sequential(nn.Linear(d_phys, h_phys), nn.LayerNorm(h_phys), nn.SiLU())
        self.phys_glu = SwiGLUBlock(h_phys, h_phys * 2, h_phys, dropout=dropout * 0.8)

        self.fp_proj = nn.Sequential(nn.Dropout(in_drop), nn.Linear(d_fp, h_fp), nn.LayerNorm(h_fp), nn.SiLU())
        self.fp_glu = SwiGLUBlock(h_fp, h_fp * 2, h_fp, dropout=dropout)

        fdim = h_phys + h_fp
        self.fuse_glu = SwiGLUBlock(fdim, 256, 128, dropout=dropout)
        self.out = nn.Sequential(
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x_phys: torch.Tensor, x_fp: torch.Tensor) -> torch.Tensor:
        hp = self.phys_glu(self.phys_proj(x_phys))
        hf = self.fp_glu(self.fp_proj(x_fp))
        h = self.fuse_glu(torch.cat([hp, hf], dim=-1))
        return self.out(h).squeeze(-1)


class DualBranchCrossGatedFFNN(nn.Module):
    """Arch 3: Physics-conditioned Cross-Gated FFNN (global polymer regime modulates substructure branch)."""

    def __init__(self, d_phys: int, d_fp: int, h_phys: int = 128, h_fp: int = 256, dropout: float = 0.25, in_drop: float = 0.10):
        super().__init__()
        self.phys_net = nn.Sequential(
            nn.Linear(d_phys, h_phys),
            nn.LayerNorm(h_phys),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            ResMLPBlock(h_phys, dropout=dropout * 0.8, act="gelu"),
        )
        self.fp_net = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(d_fp, h_fp),
            nn.LayerNorm(h_fp),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # FiLM-style scale & shift from polymer physics onto fingerprint embedding
        self.film_scale = nn.Linear(h_phys, h_fp)
        self.film_shift = nn.Linear(h_phys, h_fp)
        self.fp_res = ResMLPBlock(h_fp, dropout=dropout, act="gelu")

        self.head = nn.Sequential(
            nn.Linear(h_phys + h_fp, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.phys_skip = nn.Linear(h_phys, 1)

    def forward(self, x_phys: torch.Tensor, x_fp: torch.Tensor) -> torch.Tensor:
        hp = self.phys_net(x_phys)
        hf = self.fp_net(x_fp)
        gamma = 1.0 + 0.5 * torch.tanh(self.film_scale(hp))
        beta = 0.5 * torch.tanh(self.film_shift(hp))
        hf = self.fp_res(hf * gamma + beta)
        return (self.head(torch.cat([hp, hf], dim=-1)) + 0.25 * self.phys_skip(hp)).squeeze(-1)


class UnifiedResFFNN(nn.Module):
    """Arch 4: Unified Residual MLP on concatenated features with input dropout & GELU."""

    def __init__(self, d_phys: int, d_fp: int, h0: int = 384, dropout: float = 0.28, in_drop: float = 0.12):
        super().__init__()
        d_in = d_phys + d_fp
        self.in_proj = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(d_in, h0),
            nn.LayerNorm(h0),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResMLPBlock(h0, dropout=dropout, act="gelu")
        self.head = nn.Sequential(
            nn.Linear(h0, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_phys: torch.Tensor, x_fp: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_phys, x_fp], dim=-1)
        h = self.res1(self.in_proj(x))
        return self.head(h).squeeze(-1)


def make_ffnn(arch: str, d_phys: int, d_fp: int, dropout: float = 0.25, in_drop: float = 0.10) -> nn.Module:
    if arch == "DualBranchResFFNN":
        return DualBranchResFFNN(d_phys, d_fp, h_phys=128, h_fp=320, dropout=dropout, in_drop=in_drop)
    if arch == "DualBranchSwiGLU":
        return DualBranchSwiGLUFFNN(d_phys, d_fp, h_phys=128, h_fp=256, dropout=dropout, in_drop=in_drop)
    if arch == "DualBranchCrossGated":
        return DualBranchCrossGatedFFNN(d_phys, d_fp, h_phys=128, h_fp=256, dropout=dropout, in_drop=in_drop)
    if arch == "UnifiedResFFNN":
        return UnifiedResFFNN(d_phys, d_fp, h0=384, dropout=dropout, in_drop=in_drop)
    raise ValueError(f"Unknown arch: {arch}")


# ==============================================================================
# MODULE 3: Leakage-Free Fold Preprocessing & Checkpoint-Soup Training Loop
# ==============================================================================
def build_fold_tensors(
    idx_tr: np.ndarray,
    idx_eval_list: list[np.ndarray],
    X_morgan: csr_matrix,
    feats_dict: dict[str, Any],
    feature_mode: str,
    morgan_cov: float = 0.90,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    """Fit ALL feature selections & scalers strictly on idx_tr, transform idx_tr + eval sets."""
    # 1. Physics branch
    X_phys_all = feats_dict["X_phys"]
    if feature_mode == "F0_MorganOnly":
        # Dummy 1-col zero physics branch for pure F0 control
        phys_keep = np.array([], dtype=np.int64)
        phys_scaler = None
        X_phys_tr = np.zeros((len(idx_tr), 1), dtype=np.float32)
        X_phys_evals = [np.zeros((len(ix), 1), dtype=np.float32) for ix in idx_eval_list]
    else:
        tr_p = X_phys_all[idx_tr]
        p_std = tr_p.std(axis=0)
        phys_keep = np.where(p_std > 1e-7)[0]
        phys_scaler = RobustScaler(quantile_range=(5.0, 95.0))
        X_phys_tr = np.clip(phys_scaler.fit_transform(tr_p[:, phys_keep]), -8.0, 8.0).astype(np.float32)
        X_phys_evals = [
            np.clip(phys_scaler.transform(X_phys_all[ix][:, phys_keep]), -8.0, 8.0).astype(np.float32)
            for ix in idx_eval_list
        ]

    # 2. Fingerprint branch
    m_cols = select_morgan_train_only(X_morgan[idx_tr], cov_target=morgan_cov)
    n_heavy = feats_dict["n_heavy"]

    def make_fp_raw(ix: np.ndarray) -> np.ndarray:
        m_sub = X_morgan[ix][:, m_cols].toarray().astype(np.float32)
        m_log = np.log1p(m_sub)
        if feature_mode == "F0_MorganOnly":
            return m_log
        m_den = m_sub / np.maximum(1.0, n_heavy[ix])[:, None]
        parts = [m_log, m_den]
        if feature_mode in ("F2_PlusMACCS", "F3_PlusLongRange", "F4_FullMultiScale"):
            parts.append(feats_dict["X_maccs"][ix])
        if feature_mode in ("F3_PlusLongRange", "F4_FullMultiScale"):
            parts.append(feats_dict["X_ap"][ix])
            parts.append(feats_dict["X_tt"][ix])
        if feature_mode == "F4_FullMultiScale":
            parts.append(feats_dict["X_fcfp"][ix])
        return np.hstack(parts).astype(np.float32)

    fp_tr_raw = make_fp_raw(idx_tr)
    fp_std = fp_tr_raw.std(axis=0)
    fp_keep = np.where(fp_std > 1e-7)[0]
    fp_scaler = StandardScaler()
    X_fp_tr = np.clip(fp_scaler.fit_transform(fp_tr_raw[:, fp_keep]), -8.0, 8.0).astype(np.float32)
    X_fp_evals = [
        np.clip(fp_scaler.transform(make_fp_raw(ix)[:, fp_keep]), -8.0, 8.0).astype(np.float32)
        for ix in idx_eval_list
    ]

    prep_state = {
        "feature_mode": feature_mode,
        "morgan_cols": m_cols,
        "phys_keep": phys_keep,
        "phys_center": phys_scaler.center_.astype(np.float32) if phys_scaler is not None else None,
        "phys_scale": phys_scaler.scale_.astype(np.float32) if phys_scaler is not None else None,
        "fp_keep": fp_keep,
        "fp_mean": fp_scaler.mean_.astype(np.float32),
        "fp_scale": fp_scaler.scale_.astype(np.float32),
    }
    outputs = [(X_phys_tr, X_fp_tr)] + list(zip(X_phys_evals, X_fp_evals))
    return prep_state, outputs


def train_single_ffnn_member(
    X_phys_tr: np.ndarray,
    X_fp_tr: np.ndarray,
    y_tr: np.ndarray,
    X_phys_va: np.ndarray,
    X_fp_va: np.ndarray,
    y_va: np.ndarray,
    arch: str,
    loss_type: str = "huber15",
    dropout: float = 0.25,
    in_drop: float = 0.10,
    lr: float = 1.0e-3,
    weight_decay: float = 0.025,
    batch_size: int = 64,
    max_epochs: int = 120,
    patience: int = 20,
    top_k_soup: int = 3,
    seed: int = 42,
) -> tuple[nn.Module, float, float, float, int]:
    """Train one pure FFNN with CosineAnnealingLR, Early Stopping, and Top-K Checkpoint Soup."""
    seed_everything(seed)
    y_mean = float(y_tr.mean())
    y_std = float(y_tr.std())
    y_tr_n = ((y_tr - y_mean) / y_std).astype(np.float32)

    model = make_ffnn(arch, X_phys_tr.shape[1], X_fp_tr.shape[1], dropout=dropout, in_drop=in_drop).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.02)

    if loss_type == "l1":
        crit = nn.L1Loss()
    elif loss_type == "huber15":
        crit = nn.HuberLoss(delta=15.0 / y_std)
    elif loss_type == "huber25":
        crit = nn.HuberLoss(delta=25.0 / y_std)
    elif loss_type == "mse":
        crit = nn.MSELoss()
    else:
        raise ValueError(loss_type)

    xp_tr_t = torch.from_numpy(X_phys_tr).to(DEVICE)
    xf_tr_t = torch.from_numpy(X_fp_tr).to(DEVICE)
    y_tr_t = torch.from_numpy(y_tr_n).to(DEVICE)
    xp_va_t = torch.from_numpy(X_phys_va).to(DEVICE)
    xf_va_t = torch.from_numpy(X_fp_va).to(DEVICE)

    n = len(y_tr)
    best_val_mae = 1e9
    best_epoch = 0
    no_improve = 0
    top_states: list[tuple[float, dict[str, torch.Tensor]]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for start in range(0, n, batch_size):
            b = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred_n = model(xp_tr_t[b], xf_tr_t[b])
            loss = crit(pred_n, y_tr_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(xp_va_t, xf_va_t).cpu().numpy() * y_std + y_mean
        va_mae = float(mean_absolute_error(y_va, va_pred))

        if len(top_states) < top_k_soup or va_mae < top_states[-1][0]:
            st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_states.append((va_mae, st))
            top_states.sort(key=lambda x: x[0])
            top_states = top_states[:top_k_soup]

        if va_mae < best_val_mae - 1e-4:
            best_val_mae = va_mae
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Average top-K checkpoint weights (Checkpoint Soup) for lower variance
    avg_state = {}
    k_eff = len(top_states)
    for key in top_states[0][1].keys():
        avg_state[key] = sum(st[key] for _, st in top_states) / float(k_eff)
    model.load_state_dict(avg_state)
    model.eval()
    with torch.no_grad():
        soup_pred = model(xp_va_t, xf_va_t).cpu().numpy() * y_std + y_mean
    soup_mae = float(mean_absolute_error(y_va, soup_pred))

    # Keep soup if it beats or matches best single epoch; otherwise fallback to best single epoch
    if soup_mae > top_states[0][0] + 0.15:
        model.load_state_dict(top_states[0][1])
        final_mae = top_states[0][0]
    else:
        final_mae = soup_mae

    return model, y_mean, y_std, final_mae, best_epoch


def predict_member(model: nn.Module, xp: np.ndarray, xf: np.ndarray, y_mean: float, y_std: float) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        p = model(torch.from_numpy(xp).to(DEVICE), torch.from_numpy(xf).to(DEVICE)).cpu().numpy()
    return p * y_std + y_mean


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "MedAE": round(float(median_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "Bias": round(float(np.mean(y_pred - y_true)), 3),
    }


# ==============================================================================
# MODULE 4: Run Controlled CV Ablation & Build Heterogeneous Pure-FFNN Ensemble
# ==============================================================================
def run_cv_experiment(
    dataset_label: str,
    df: pd.DataFrame,
    X_morgan: csr_matrix,
    feats_dict: dict[str, Any],
    dev_idx: np.ndarray,
    test_idx: np.ndarray,
    configs: list[dict[str, Any]],
    seeds: list[int],
    save_prefix: str,
    save_checkpoint: bool = False,
) -> dict[str, Any]:
    """Run 5-fold stratified CV across candidate pure-FFNN configs, then form heterogeneous ensemble."""
    y_all = df["Tg_C"].to_numpy(dtype=np.float32)
    y_dev = y_all[dev_idx]
    y_test = y_all[test_idx]

    bins = pd.qcut(y_dev, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(dev_idx, bins))

    # Cache fold preprocessed tensors by (feature_mode, fold_id) to avoid recomputing
    prep_cache: dict[tuple[str, int], Any] = {}

    def get_fold_data(feature_mode: str, fold_id: int, tr_local: np.ndarray, va_local: np.ndarray):
        key = (feature_mode, fold_id)
        if key not in prep_cache:
            tr_global = dev_idx[tr_local]
            va_global = dev_idx[va_local]
            prep_cache[key] = build_fold_tensors(
                tr_global, [va_global, test_idx], X_morgan, feats_dict, feature_mode=feature_mode
            )
        return prep_cache[key]

    print(f"\n==================== {dataset_label} (Dev={len(dev_idx)}, Test={len(test_idx)}) ====================")
    config_results = []
    config_oof_preds: dict[str, np.ndarray] = {}
    config_test_member_preds: dict[str, list[np.ndarray]] = {}
    config_train_preds: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    saved_members: dict[str, list[dict[str, Any]]] = {}

    for cfg in configs:
        cname = cfg["name"]
        fmode = cfg["feature_mode"]
        arch = cfg["arch"]
        loss_type = cfg["loss"]
        dropout = cfg.get("dropout", 0.25)
        in_drop = cfg.get("in_drop", 0.10)
        lr = cfg.get("lr", 1.0e-3)
        wd = cfg.get("weight_decay", 0.025)

        oof_sum = np.zeros(len(dev_idx), dtype=np.float64)
        oof_cnt = np.zeros(len(dev_idx), dtype=np.float64)
        test_preds_cfg = []
        tr_pairs = []
        members_cfg = []
        epochs_list = []
        d_phys_dim, d_fp_dim = 0, 0

        for fold_id, (tr_local, va_local) in enumerate(folds):
            prep_state, ((xp_tr, xf_tr), (xp_va, xf_va), (xp_te, xf_te)) = get_fold_data(
                fmode, fold_id, tr_local, va_local
            )
            d_phys_dim, d_fp_dim = xp_tr.shape[1], xf_tr.shape[1]
            y_tr_f = y_dev[tr_local]
            y_va_f = y_dev[va_local]

            fold_va_preds = []
            fold_tr_preds = []
            for s_idx, base_seed in enumerate(seeds):
                seed = base_seed + fold_id * 17 + s_idx * 3
                model, ym, ys, _, best_ep = train_single_ffnn_member(
                    xp_tr, xf_tr, y_tr_f, xp_va, xf_va, y_va_f,
                    arch=arch, loss_type=loss_type, dropout=dropout, in_drop=in_drop,
                    lr=lr, weight_decay=wd, seed=seed,
                )
                epochs_list.append(best_ep)
                p_va = predict_member(model, xp_va, xf_va, ym, ys)
                p_te = predict_member(model, xp_te, xf_te, ym, ys)
                p_tr = predict_member(model, xp_tr, xf_tr, ym, ys)

                fold_va_preds.append(p_va)
                fold_tr_preds.append(p_tr)
                test_preds_cfg.append(p_te)

                if save_checkpoint:
                    members_cfg.append({
                        "config_name": cname,
                        "arch": arch,
                        "feature_mode": fmode,
                        "dropout": dropout,
                        "in_drop": in_drop,
                        "fold": fold_id,
                        "seed": seed,
                        "y_mean": ym,
                        "y_std": ys,
                        "prep": prep_state,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    })

            va_mean = np.mean(fold_va_preds, axis=0)
            oof_sum[va_local] += va_mean
            oof_cnt[va_local] += 1.0
            tr_pairs.append((tr_local, np.mean(fold_tr_preds, axis=0)))

        oof_pred = oof_sum / oof_cnt
        test_mean = np.mean(test_preds_cfg, axis=0)
        cv_m = calc_metrics(y_dev, oof_pred)
        te_m = calc_metrics(y_test, test_mean)
        config_oof_preds[cname] = oof_pred
        config_test_member_preds[cname] = test_preds_cfg
        config_train_preds[cname] = tr_pairs
        saved_members[cname] = members_cfg

        rec = {
            "name": cname,
            "arch": arch,
            "feature_mode": fmode,
            "loss": loss_type,
            "d_phys": d_phys_dim,
            "d_fp": d_fp_dim,
            "mean_best_epoch": round(float(np.mean(epochs_list)), 1),
            "Dev_OOF": cv_m,
            "Holdout_Test": te_m,
        }
        config_results.append(rec)
        print(
            f"  {cname:42s} | d=({d_phys_dim:3d},{d_fp_dim:4d}) | "
            f"OOF MAE={cv_m['MAE']:6.3f} R2={cv_m['R2']:.4f} | "
            f"Test MAE={te_m['MAE']:6.3f} MedAE={te_m['MedAE']:5.2f} RMSE={te_m['RMSE']:6.3f} R2={te_m['R2']:.4f}"
        )

    # Sort strictly by Dev OOF MAE (zero test leakage!)
    config_results.sort(key=lambda x: x["Dev_OOF"]["MAE"])

    # Select top-3 DIVERSE architectures strictly by Dev OOF MAE for heterogeneous Pure-FFNN ensemble
    top_diverse: list[dict[str, Any]] = []
    seen_arches = set()
    for rec in config_results:
        if rec["feature_mode"] == "F0_MorganOnly":
            continue
        if rec["arch"] not in seen_arches:
            top_diverse.append(rec)
            seen_arches.add(rec["arch"])
        if len(top_diverse) == 3:
            break
    if len(top_diverse) < 3:
        for rec in config_results:
            if rec not in top_diverse:
                top_diverse.append(rec)
            if len(top_diverse) == 3:
                break

    ens_names = [r["name"] for r in top_diverse]
    ens_oof = np.mean([config_oof_preds[n] for n in ens_names], axis=0)
    ens_test_members = []
    for n in ens_names:
        ens_test_members.extend(config_test_member_preds[n])
    ens_test_arr = np.vstack(ens_test_members)  # (M, N_test)
    ens_test_mean = ens_test_arr.mean(axis=0)
    ens_test_sd = ens_test_arr.std(axis=0)

    # Pooled in-train prediction across the 3 diverse architectures (each dev row predicted by its 4 in-train folds)
    tr_sum = np.zeros(len(dev_idx), dtype=np.float64)
    tr_cnt = np.zeros(len(dev_idx), dtype=np.float64)
    for n in ens_names:
        for tr_local, tr_p in config_train_preds[n]:
            tr_sum[tr_local] += tr_p
            tr_cnt[tr_local] += 1.0
    ens_train_pooled = tr_sum / tr_cnt

    ens_train_m = calc_metrics(y_dev, ens_train_pooled)
    ens_oof_m = calc_metrics(y_dev, ens_oof)
    ens_test_m = calc_metrics(y_test, ens_test_mean)
    rho, pval = spearmanr(ens_test_sd, np.abs(y_test - ens_test_mean))

    # Block breakdown on Test
    test_blocks = df.iloc[test_idx]["Data_Block"].to_numpy()
    by_block = {}
    for blk in sorted(np.unique(test_blocks)):
        mask = test_blocks == blk
        m = calc_metrics(y_test[mask], ens_test_mean[mask])
        m["n"] = int(mask.sum())
        by_block[str(blk)] = m

    print(f"\n  >>> HETEROGENEOUS PURE-FFNN ENSEMBLE ({len(ens_test_members)} members: {ens_names}):")
    print(f"      Train (Pooled) : R2={ens_train_m['R2']:.4f} | MAE={ens_train_m['MAE']:.3f} | MedAE={ens_train_m['MedAE']:.3f} | RMSE={ens_train_m['RMSE']:.3f}")
    print(f"      Dev 5-Fold OOF : R2={ens_oof_m['R2']:.4f} | MAE={ens_oof_m['MAE']:.3f} | MedAE={ens_oof_m['MedAE']:.3f} | RMSE={ens_oof_m['RMSE']:.3f}")
    print(f"      Holdout Test   : R2={ens_test_m['R2']:.4f} | MAE={ens_test_m['MAE']:.3f} | MedAE={ens_test_m['MedAE']:.3f} | RMSE={ens_test_m['RMSE']:.3f} | Bias={ens_test_m['Bias']:+.3f}")
    print(f"      Uncertainty SD : Mean={float(ens_test_sd.mean()):.2f} C | Spearman rho={float(rho):.4f} (p={float(pval):.2e})")

    # Save predictions
    test_df = df.iloc[test_idx][["Dataset_ID", "PI number", "Data_Block", "Tg_C", "Canonical_SMILES_Stereo"]].copy()
    test_df["Pred_Tg_Mean_C"] = np.round(ens_test_mean, 4)
    test_df["Pred_Tg_Std_C"] = np.round(ens_test_sd, 4)
    test_df["Residual_C"] = np.round(ens_test_mean - y_test, 4)
    test_df["Abs_Error_C"] = np.round(np.abs(ens_test_mean - y_test), 4)
    test_df.to_csv(os.path.join(OUT_MODELS, f"{save_prefix}_test_predictions.csv"), index=False, encoding="utf-8-sig")

    oof_df = df.iloc[dev_idx][["Dataset_ID", "PI number", "Data_Block", "Tg_C"]].copy()
    oof_df["Pred_Tg_OOF_C"] = np.round(ens_oof, 4)
    oof_df["Pred_Tg_Train_Pooled_C"] = np.round(ens_train_pooled, 4)
    oof_df.to_csv(os.path.join(OUT_MODELS, f"{save_prefix}_dev_predictions.csv"), index=False, encoding="utf-8-sig")

    ckpt_info = {}
    if save_checkpoint:
        final_members = []
        for n in ens_names:
            final_members.extend(saved_members[n])
        ckpt_path = os.path.join(OUT_MODELS, f"{save_prefix}_ensemble.pt")
        torch.save(
            {
                "dataset_label": dataset_label,
                "ensemble_configs": ens_names,
                "num_members": len(final_members),
                "phys_names": feats_dict["phys_names"],
                "members": final_members,
            },
            ckpt_path,
        )
        # Verify exact reload on Test
        reloaded = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        re_preds = []
        for mem in reloaded["members"]:
            m = make_ffnn(
                mem["arch"],
                len(mem["prep"]["phys_keep"]) if mem["prep"]["phys_center"] is not None else 1,
                len(mem["prep"]["fp_keep"]),
                dropout=mem["dropout"],
                in_drop=mem["in_drop"],
            ).to(DEVICE)
            m.load_state_dict(mem["state_dict"])
            m.eval()
            p = mem["prep"]
            if p["phys_center"] is not None:
                xp = np.clip((feats_dict["X_phys"][test_idx][:, p["phys_keep"]] - p["phys_center"]) / p["phys_scale"], -8.0, 8.0).astype(np.float32)
            else:
                xp = np.zeros((len(test_idx), 1), dtype=np.float32)
            m_sub = X_morgan[test_idx][:, p["morgan_cols"]].toarray().astype(np.float32)
            parts = [np.log1p(m_sub), m_sub / np.maximum(1.0, feats_dict["n_heavy"][test_idx])[:, None]]
            fm = p["feature_mode"]
            if fm in ("F2_PlusMACCS", "F3_PlusLongRange", "F4_FullMultiScale"):
                parts.append(feats_dict["X_maccs"][test_idx])
            if fm in ("F3_PlusLongRange", "F4_FullMultiScale"):
                parts.append(feats_dict["X_ap"][test_idx])
                parts.append(feats_dict["X_tt"][test_idx])
            if fm == "F4_FullMultiScale":
                parts.append(feats_dict["X_fcfp"][test_idx])
            fp_raw = np.hstack(parts).astype(np.float32)[:, p["fp_keep"]]
            xf = np.clip((fp_raw - p["fp_mean"]) / p["fp_scale"], -8.0, 8.0).astype(np.float32)
            re_preds.append(predict_member(m, xp, xf, mem["y_mean"], mem["y_std"]))
        re_mean = np.mean(re_preds, axis=0)
        max_diff = float(np.max(np.abs(re_mean - ens_test_mean)))
        ckpt_sha = sha256_file(ckpt_path)
        print(f"      Checkpoint saved & verified: {os.path.basename(ckpt_path)} | SHA256={ckpt_sha[:16]} | reload_max_diff={max_diff:.2e} C")
        ckpt_info = {
            "checkpoint_file": os.path.basename(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "reload_max_abs_diff_C": max_diff,
            "num_members": len(final_members),
        }

    return {
        "dataset_label": dataset_label,
        "n_dev": int(len(dev_idx)),
        "n_test": int(len(test_idx)),
        "config_ranking": config_results,
        "ensemble_selected_configs": ens_names,
        "ensemble_num_members": len(ens_test_members),
        "metrics": {
            "Train_Pooled": ens_train_m,
            "Dev_5Fold_OOF": ens_oof_m,
            "Holdout_Test": ens_test_m,
            "Holdout_Test_By_Block": by_block,
            "Ensemble_Uncertainty_Mean_SD_C": round(float(ens_test_sd.mean()), 3),
            "Uncertainty_Error_Spearman_Rho": round(float(rho), 4),
            "Uncertainty_Error_Spearman_P": float(pval),
        },
        "checkpoint": ckpt_info,
        "_arrays": {
            "y_dev": y_dev,
            "ens_train_pooled": ens_train_pooled,
            "ens_oof": ens_oof,
            "y_test": y_test,
            "ens_test_mean": ens_test_mean,
            "ens_test_sd": ens_test_sd,
            "test_blocks": test_blocks,
        },
    }


def blind_predict_cej2023_table2(
    ckpt_path: str,
    morgan_feat_names: list[str],
    v4_map_path: str,
) -> list[dict[str, Any]]:
    """Blind-predict CEJ 2023 Table 2's 3 novel polyimides with our saved v5 Pure-FFNN checkpoint."""
    from rdkit.Chem import AllChem
    map_df = pd.read_csv(v4_map_path)
    id_to_feat = dict(zip(map_df["Morgan_Identifier"].astype(int), map_df["Feature_ID"]))
    feat_to_col = {f: i for i, f in enumerate(morgan_feat_names)}

    reloaded = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    smiles_list = [x["smiles"] for x in CEJ2023_TABLE2_NOVEL]
    feats = build_multiscale_features(smiles_list)

    # Build unfolded Morgan count matrix aligned to v4 vocabulary
    M = np.zeros((len(smiles_list), len(morgan_feat_names)), dtype=np.float32)
    for row_i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprint(mol, radius=3, useCounts=True, useChirality=True)
        for mid, cnt in fp.GetNonzeroElements().items():
            fid = id_to_feat.get(int(mid))
            if fid is not None and fid in feat_to_col:
                M[row_i, feat_to_col[fid]] = float(cnt)

    member_preds = []
    for mem in reloaded["members"]:
        p = mem["prep"]
        m = make_ffnn(
            mem["arch"],
            len(p["phys_keep"]) if p["phys_center"] is not None else 1,
            len(p["fp_keep"]),
            dropout=mem["dropout"],
            in_drop=mem["in_drop"],
        ).to(DEVICE)
        m.load_state_dict(mem["state_dict"])
        m.eval()

        xp = np.clip((feats["X_phys"][:, p["phys_keep"]] - p["phys_center"]) / p["phys_scale"], -8.0, 8.0).astype(np.float32)
        m_sub = M[:, p["morgan_cols"]]
        parts = [np.log1p(m_sub), m_sub / np.maximum(1.0, feats["n_heavy"])[:, None]]
        fm = p["feature_mode"]
        if fm in ("F2_PlusMACCS", "F3_PlusLongRange", "F4_FullMultiScale"):
            parts.append(feats["X_maccs"])
        if fm in ("F3_PlusLongRange", "F4_FullMultiScale"):
            parts.append(feats["X_ap"])
            parts.append(feats["X_tt"])
        if fm == "F4_FullMultiScale":
            parts.append(feats["X_fcfp"])
        fp_raw = np.hstack(parts).astype(np.float32)[:, p["fp_keep"]]
        xf = np.clip((fp_raw - p["fp_mean"]) / p["fp_scale"], -8.0, 8.0).astype(np.float32)
        member_preds.append(predict_member(m, xp, xf, mem["y_mean"], mem["y_std"]))

    pred_arr = np.vstack(member_preds)
    out = []
    for i, item in enumerate(CEJ2023_TABLE2_NOVEL):
        pm = float(pred_arr[:, i].mean())
        ps = float(pred_arr[:, i].std())
        out.append({
            **item,
            "our_v5_ffnn_pred_C": round(pm, 2),
            "our_v5_ffnn_sd_C": round(ps, 2),
            "diff_vs_paper_ml_C": round(pm - item["paper_ml_tg_C"], 2),
            "diff_vs_paper_md_C": round(pm - item["paper_md_tg_C"], 2),
        })
    return out


# ==============================================================================
# MODULE 5: Publication-Grade Comparison & Diagnostic Plots
# ==============================================================================
def plot_stage15_figures(
    v4_base_m: dict[str, Any],
    v4_base_on_le500: dict[str, float],
    res_v4_enh: dict[str, Any],
    res_v5_final: dict[str, Any],
) -> dict[str, str]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "figure.dpi": 220,
    })

    # Figure 1: Controlled Progression Bar Chart (R2, MAE, MedAE, RMSE)
    stages = [
        "Stage 14\nv4 Base\n(N=632)",
        "Plan 2+3\nv4 Frozen\n(N=632)",
        "v4 Base on\nTg<=500\n(N=620)",
        "Plan 1+2+3\nv5 Final\n(N=620)",
    ]
    r2s = [
        v4_base_m["R2"],
        res_v4_enh["metrics"]["Holdout_Test"]["R2"],
        v4_base_on_le500["R2"],
        res_v5_final["metrics"]["Holdout_Test"]["R2"],
    ]
    maes = [
        v4_base_m["MAE"],
        res_v4_enh["metrics"]["Holdout_Test"]["MAE"],
        v4_base_on_le500["MAE"],
        res_v5_final["metrics"]["Holdout_Test"]["MAE"],
    ]
    medaes = [
        v4_base_m["MedAE"],
        res_v4_enh["metrics"]["Holdout_Test"]["MedAE"],
        v4_base_on_le500["MedAE"],
        res_v5_final["metrics"]["Holdout_Test"]["MedAE"],
    ]
    rmses = [
        v4_base_m["RMSE"],
        res_v4_enh["metrics"]["Holdout_Test"]["RMSE"],
        v4_base_on_le500["RMSE"],
        res_v5_final["metrics"]["Holdout_Test"]["RMSE"],
    ]
    colors = ["#7B8FA1", "#2E86AB", "#E09F3E", "#1B998B"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    # Panel A: R2
    bars = axes[0].bar(range(4), r2s, color=colors, width=0.58, edgecolor="#222222", linewidth=0.8)
    axes[0].axhline(0.78, color="#C84B31", linestyle="--", linewidth=1.2, label="CEJ 2023 Paper Test R² (0.78)")
    axes[0].set_ylim(0.65, max(0.86, max(r2s) + 0.04))
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(stages, fontsize=8.3)
    axes[0].set_ylabel("Holdout Test R²", fontsize=10.5, fontweight="bold")
    axes[0].set_title("(a) Holdout Test R² Progression", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    axes[0].grid(axis="y", alpha=0.25)
    for b, v in zip(bars, r2s):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: MAE & MedAE
    x = np.arange(4)
    w = 0.34
    b1 = axes[1].bar(x - w / 2, maes, width=w, color="#2E86AB", edgecolor="#222222", linewidth=0.7, label="MAE (°C)")
    b2 = axes[1].bar(x + w / 2, medaes, width=w, color="#1B998B", edgecolor="#222222", linewidth=0.7, label="MedAE (°C)")
    axes[1].axhline(23.8, color="#C84B31", linestyle="--", linewidth=1.2, label="CEJ 2023 Paper MAE (23.8 °C)")
    axes[1].set_ylim(0, max(maes) + 6.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stages, fontsize=8.3)
    axes[1].set_ylabel("Error (°C)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("(b) Holdout Test MAE & MedAE", fontsize=11, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[1].grid(axis="y", alpha=0.25)
    for b, v in zip(b1, maes):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for b, v in zip(b2, medaes):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel C: RMSE
    bars3 = axes[2].bar(range(4), rmses, color=colors, width=0.58, edgecolor="#222222", linewidth=0.8)
    axes[2].axhline(35.2, color="#C84B31", linestyle="--", linewidth=1.2, label="CEJ 2023 Paper RMSE (35.2 °C)")
    axes[2].set_ylim(0, max(rmses) + 7.5)
    axes[2].set_xticks(range(4))
    axes[2].set_xticklabels(stages, fontsize=8.3)
    axes[2].set_ylabel("Holdout Test RMSE (°C)", fontsize=10.5, fontweight="bold")
    axes[2].set_title("(c) Holdout Test RMSE Progression", fontsize=11, fontweight="bold")
    axes[2].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[2].grid(axis="y", alpha=0.25)
    for b, v in zip(bars3, rmses):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Stage 15 Controlled Pure-FFNN Ablation: Data (Plan 1) + Polymer Features (Plan 2) + Dual-Branch FFNN (Plan 3)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = os.path.join(OUT_FIGS, "fig1_stage15_ablation_progression.png")
    fig.savefig(p1, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # Figure 2: 3-Panel Train / 5-Fold OOF / Holdout Test Parity Plot for v5 Final Pure-FFNN
    arr = res_v5_final["_arrays"]
    m_tr = res_v5_final["metrics"]["Train_Pooled"]
    m_va = res_v5_final["metrics"]["Dev_5Fold_OOF"]
    m_te = res_v5_final["metrics"]["Holdout_Test"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.1))
    lims = (75, 515)
    panels = [
        ("Training Set (Pooled In-Train, N=2,502)", arr["y_dev"], arr["ens_train_pooled"], None, m_tr, "#3A7CA5"),
        ("5-Fold CV Validation (OOF, N=2,502)", arr["y_dev"], arr["ens_oof"], None, m_va, "#2E86AB"),
        ("Holdout Test (N=620, ±Ensemble SD)", arr["y_test"], arr["ens_test_mean"], arr["ens_test_sd"], m_te, "#1B998B"),
    ]
    for ax, (title, yt, yp, sd, met, col) in zip(axes, panels):
        ax.plot(lims, lims, "k--", lw=1.1, alpha=0.75, label="Ideal y = x")
        ax.fill_between(lims, [lims[0] - 25, lims[1] - 25], [lims[0] + 25, lims[1] + 25], color="#999999", alpha=0.12, label="±25 °C band")
        if sd is not None:
            ax.errorbar(yt, yp, yerr=sd, fmt="o", markersize=3.4, elinewidth=0.6, alpha=0.62, color=col, ecolor="#666666", capsize=0)
        else:
            ax.scatter(yt, yp, s=11, alpha=0.45, color=col, edgecolors="none")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("Experimental $T_g$ (°C)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Predicted $T_g$ (°C)", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        txt = f"R² = {met['R2']:.4f}\nMAE = {met['MAE']:.2f} °C\nMedAE = {met['MedAE']:.2f} °C\nRMSE = {met['RMSE']:.2f} °C"
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.92))
        ax.grid(alpha=0.22)

    fig.suptitle("v5 Final Heterogeneous Pure-FFNN Ensemble (45 Members): Train / Val OOF / Holdout Test Parity", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    p2 = os.path.join(OUT_FIGS, "fig2_v5_ffnn_parity_3panel.png")
    fig.savefig(p2, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # Figure 3: Residual & Uncertainty Calibration on v5 Holdout Test
    resid = arr["ens_test_mean"] - arr["y_test"]
    abs_err = np.abs(resid)
    sd = arr["ens_test_sd"]
    blks = arr["test_blocks"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    # Residual vs Actual by Block
    for blk, col, lbl in [("C_PI_5891_8047", "#E07A5F", "Block C (Literature)"), ("D_PI_8048_10066", "#1B998B", "Block D (Standardized)")]:
        m = blks == blk
        axes[0].scatter(arr["y_test"][m], resid[m], s=16, alpha=0.65, color=col, label=f"{lbl} (n={m.sum()})")
    axes[0].axhline(0, color="k", ls="--", lw=1.0)
    axes[0].set_xlabel("Experimental $T_g$ (°C)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Residual (Pred - Actual, °C)", fontsize=10, fontweight="bold")
    axes[0].set_title("(a) Test Residuals by Data Block", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5, frameon=True)
    axes[0].grid(alpha=0.22)

    # Error Distribution Histogram
    axes[1].hist(resid, bins=36, color="#2E86AB", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="k", ls="--", lw=1.0)
    axes[1].set_xlabel("Residual (Pred - Actual, °C)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Count", fontsize=10, fontweight="bold")
    axes[1].set_title(f"(b) Residual Distribution (Bias = {m_te['Bias']:+.2f} °C)", fontsize=10.5, fontweight="bold")
    axes[1].grid(alpha=0.22)

    # Uncertainty Calibration Quintiles
    qbins = pd.qcut(sd, q=5, labels=["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"])
    cats = list(qbins.categories)
    q_mae = [float(abs_err[qbins == q].mean()) for q in cats]
    q_med = [float(np.median(abs_err[qbins == q])) for q in cats]
    q_sd = [float(sd[qbins == q].mean()) for q in cats]
    qx = np.arange(5)
    axes[2].plot(qx, q_mae, "o-", color="#C84B31", lw=2.0, markersize=6, label="Empirical MAE (°C)")
    axes[2].plot(qx, q_med, "s--", color="#1B998B", lw=1.8, markersize=5.5, label="Empirical MedAE (°C)")
    axes[2].plot(qx, q_sd, "^:", color="#3A7CA5", lw=1.6, markersize=5.5, label="Mean Ensemble SD (°C)")
    axes[2].set_xticks(qx)
    axes[2].set_xticklabels(cats, fontsize=8.8)
    axes[2].set_ylabel("°C", fontsize=10, fontweight="bold")
    rho = res_v5_final["metrics"]["Uncertainty_Error_Spearman_Rho"]
    axes[2].set_title(f"(c) Uncertainty Calibration (ρ = {rho:.3f})", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=8.5, frameon=True)
    axes[2].grid(alpha=0.22)

    fig.suptitle("v5 Final Pure-FFNN Diagnostics: Block Residuals & Uncertainty Calibration", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    p3 = os.path.join(OUT_FIGS, "fig3_v5_ffnn_residuals_and_calibration.png")
    fig.savefig(p3, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    return {
        "fig1_ablation": p1,
        "fig2_v5_parity": p2,
        "fig3_v5_diagnostics": p3,
    }


def main() -> None:
    t_start = time.time()
    print(f"[Stage 15] Device={DEVICE} | PyTorch={torch.__version__} | RDKit={RDKIT_VERSION}")

    v4_df = pd.read_csv(IN_V4)
    split_df = pd.read_csv(IN_SPLIT_V4)
    v4_cfg = json.load(open(IN_V4_CFG, encoding="utf-8"))
    v4_base_test_df = pd.read_csv(IN_V4_TEST_PRED)

    # Align exact v4 split indices
    pi_to_split = dict(zip(split_df["PI number"].astype(int), split_df["Split"]))
    v4_splits = v4_df["PI number"].astype(int).map(pi_to_split).to_numpy()
    dev_idx_v4 = np.where(v4_splits == "Dev")[0]
    test_idx_v4 = np.where(v4_splits == "Test")[0]
    assert len(dev_idx_v4) == 2525 and len(test_idx_v4) == 632

    # Compute baseline Stage 14 metrics on the Tg <= 500 C test subset (N=620) for pure data-vs-model separation
    le500_mask_base = v4_base_test_df["Actual_Tg_C"].to_numpy() <= 500.0
    v4_base_on_le500 = calc_metrics(
        v4_base_test_df.loc[le500_mask_base, "Actual_Tg_C"].to_numpy(),
        v4_base_test_df.loc[le500_mask_base, "Pred_Tg_Mean_C"].to_numpy(),
    )
    print(f"[Baseline Check] Stage 14 v4 on full Test (N=632): {v4_cfg['final_metrics']['Holdout_Test']}")
    print(f"[Baseline Check] Stage 14 v4 on Tg<=500 subset (N={int(le500_mask_base.sum())}): {v4_base_on_le500}")

    # Load Morgan r=3 unfolded matrix + compute all Plan 2 enhanced features once for all 3,157 molecules
    X_morgan_v4, morgan_feat_names = load_sparse_morgan_v4(v4_df)
    feats_v4 = build_multiscale_features(v4_df["Canonical_SMILES_Stereo"].tolist())

    # ------------------------------------------------------------------
    # STEP A: Feature-Group & Pure-FFNN Architecture Screening on FROZEN v4 (Dev=2,525 / Test=632)
    # ------------------------------------------------------------------
    v4_screening_configs = [
        # Feature progression with DualBranchResFFNN (Plan 2 ablation)
        {"name": "F1_DualBranchRes_Phys+MorganDen_L1",       "feature_mode": "F1_Phys+MorganDen", "arch": "DualBranchResFFNN",    "loss": "l1",      "dropout": 0.25, "in_drop": 0.10, "lr": 1.0e-3, "weight_decay": 0.025},
        {"name": "F2_DualBranchRes_PlusMACCS_L1",            "feature_mode": "F2_PlusMACCS",      "arch": "DualBranchResFFNN",    "loss": "l1",      "dropout": 0.25, "in_drop": 0.10, "lr": 1.0e-3, "weight_decay": 0.025},
        {"name": "F3_DualBranchRes_PlusLongRange_L1",        "feature_mode": "F3_PlusLongRange",  "arch": "DualBranchResFFNN",    "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 1.0e-3, "weight_decay": 0.030},
        {"name": "F4_DualBranchRes_FullMultiScale_L1",       "feature_mode": "F4_FullMultiScale", "arch": "DualBranchResFFNN",    "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 1.0e-3, "weight_decay": 0.030},
        {"name": "F4_DualBranchRes_FullMultiScale_Huber15",  "feature_mode": "F4_FullMultiScale", "arch": "DualBranchResFFNN",    "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 1.0e-3, "weight_decay": 0.030},
        # Pure-FFNN Architecture diversity on best multi-scale features (Plan 3)
        {"name": "F4_DualBranchSwiGLU_FullMultiScale_L1",    "feature_mode": "F4_FullMultiScale", "arch": "DualBranchSwiGLU",     "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F4_DualBranchCrossGated_FullMS_L1",        "feature_mode": "F4_FullMultiScale", "arch": "DualBranchCrossGated", "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F4_UnifiedResFFNN_FullMultiScale_L1",      "feature_mode": "F4_FullMultiScale", "arch": "UnifiedResFFNN",       "loss": "l1",      "dropout": 0.28, "in_drop": 0.15, "lr": 1.0e-3, "weight_decay": 0.030},
        {"name": "F3_DualBranchCrossGated_LongRange_L1",     "feature_mode": "F3_PlusLongRange",  "arch": "DualBranchCrossGated", "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F3_DualBranchSwiGLU_LongRange_Huber15",    "feature_mode": "F3_PlusLongRange",  "arch": "DualBranchSwiGLU",     "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
    ]

    res_v4_enh = run_cv_experiment(
        dataset_label="Frozen v4 (Plan 2 + Plan 3 Only, N=3,157)",
        df=v4_df,
        X_morgan=X_morgan_v4,
        feats_dict=feats_v4,
        dev_idx=dev_idx_v4,
        test_idx=test_idx_v4,
        configs=v4_screening_configs,
        seeds=[101, 202, 303],
        save_prefix="v4_enhanced_ffnn",
        save_checkpoint=False,
    )

    # ------------------------------------------------------------------
    # STEP B: Audited Clean v5 (Plan 1 R13 Tg<=500C + Plan 2 + Plan 3, N=3,122)
    # Exact inherited Dev/Test split mask (Dev=2,502 / Test=620, ZERO reshuffling!)
    # ------------------------------------------------------------------
    keep_v5_mask = v4_df["Tg_C"].to_numpy() <= 500.0
    v5_pos = np.where(keep_v5_mask)[0]
    v5_df = pd.read_csv(IN_V5)
    assert len(v5_df) == len(v5_pos) == 3122
    assert (v5_df["PI number"].to_numpy() == v4_df.iloc[v5_pos]["PI number"].to_numpy()).all()

    X_morgan_v5 = X_morgan_v4[v5_pos]
    feats_v5 = {
        "phys_names": feats_v4["phys_names"],
        "X_phys": feats_v4["X_phys"][v5_pos],
        "X_maccs": feats_v4["X_maccs"][v5_pos],
        "X_ap": feats_v4["X_ap"][v5_pos],
        "X_tt": feats_v4["X_tt"][v5_pos],
        "X_fcfp": feats_v4["X_fcfp"][v5_pos],
        "n_heavy": feats_v4["n_heavy"][v5_pos],
    }
    v5_splits = v5_df["PI number"].astype(int).map(pi_to_split).to_numpy()
    dev_idx_v5 = np.where(v5_splits == "Dev")[0]
    test_idx_v5 = np.where(v5_splits == "Test")[0]
    assert len(dev_idx_v5) == 2502 and len(test_idx_v5) == 620

    # On v5 (clean Tg <= 500 C), also include Huber15 & Huber25 variants since extreme 650-730 C outliers are gone!
    v5_configs = [
        {"name": "F4_DualBranchRes_FullMS_L1",        "feature_mode": "F4_FullMultiScale", "arch": "DualBranchResFFNN",    "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 1.0e-3, "weight_decay": 0.030},
        {"name": "F4_DualBranchRes_FullMS_Huber15",   "feature_mode": "F4_FullMultiScale", "arch": "DualBranchResFFNN",    "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 1.0e-3, "weight_decay": 0.030},
        {"name": "F4_DualBranchSwiGLU_FullMS_L1",     "feature_mode": "F4_FullMultiScale", "arch": "DualBranchSwiGLU",     "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F4_DualBranchSwiGLU_FullMS_Huber15","feature_mode": "F4_FullMultiScale", "arch": "DualBranchSwiGLU",     "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F4_DualBranchCrossGated_FullMS_L1", "feature_mode": "F4_FullMultiScale", "arch": "DualBranchCrossGated", "loss": "l1",      "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F4_DualBranchCrossGated_FullMS_H15","feature_mode": "F4_FullMultiScale", "arch": "DualBranchCrossGated", "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F4_UnifiedResFFNN_FullMS_Huber15",  "feature_mode": "F4_FullMultiScale", "arch": "UnifiedResFFNN",       "loss": "huber15", "dropout": 0.28, "in_drop": 0.15, "lr": 1.0e-3, "weight_decay": 0.030},
        {"name": "F3_DualBranchCrossGated_LR_Huber15","feature_mode": "F3_PlusLongRange",  "arch": "DualBranchCrossGated", "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 9.0e-4, "weight_decay": 0.030},
        {"name": "F3_DualBranchRes_LR_Huber15",       "feature_mode": "F3_PlusLongRange",  "arch": "DualBranchResFFNN",    "loss": "huber15", "dropout": 0.25, "in_drop": 0.12, "lr": 1.0e-3, "weight_decay": 0.030},
    ]

    res_v5_final = run_cv_experiment(
        dataset_label="Audited v5 (Plan 1 + Plan 2 + Plan 3, N=3,122)",
        df=v5_df,
        X_morgan=X_morgan_v5,
        feats_dict=feats_v5,
        dev_idx=dev_idx_v5,
        test_idx=test_idx_v5,
        configs=v5_configs,
        seeds=[101, 202, 303],
        save_prefix="v5_final_ffnn",
        save_checkpoint=True,
    )

    # Bonus: Blind test CEJ 2023 Table 2's 3 novel polyimides
    cej_blind = blind_predict_cej2023_table2(
        os.path.join(OUT_MODELS, "v5_final_ffnn_ensemble.pt"),
        morgan_feat_names,
        os.path.join(ROOT, "fingerprints", "Morgan_Substructure_Mapping_v4.csv"),
    )
    print("\n=== Bonus Blind Test on Original CEJ 2023 Table 2 Novel Polyimides (#1, #2, #3) ===")
    for item in cej_blind:
        print(
            f"  {item['id']} | Our v5 FFNN={item['our_v5_ffnn_pred_C']:.2f} ± {item['our_v5_ffnn_sd_C']:.2f} C "
            f"| Paper ML={item['paper_ml_tg_C']:.2f} C (diff {item['diff_vs_paper_ml_C']:+.2f}) "
            f"| Paper MD={item['paper_md_tg_C']:.2f} C (diff {item['diff_vs_paper_md_C']:+.2f})"
        )

    # Plot figures
    figs = plot_stage15_figures(
        v4_cfg["final_metrics"]["Holdout_Test"],
        v4_base_on_le500,
        res_v4_enh,
        res_v5_final,
    )

    # Strip internal numpy arrays before saving JSON summary
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t_start, 1),
        "device": str(DEVICE),
        "environment": {
            "torch": torch.__version__,
            "rdkit": RDKIT_VERSION,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "stage14_v4_baseline": {
            "Holdout_Test_N632": v4_cfg["final_metrics"]["Holdout_Test"],
            "Holdout_Test_TgLe500_Subset_N620": v4_base_on_le500,
        },
        "v4_enhanced_plan2_plan3": {k: v for k, v in res_v4_enh.items() if k != "_arrays"},
        "v5_final_plan1_plan2_plan3": {k: v for k, v in res_v5_final.items() if k != "_arrays"},
        "cej2023_table2_blind_test": cej_blind,
        "figures": {k: {"path": v, "sha256": sha256_file(v)} for k, v in figs.items()},
    }
    summary_path = os.path.join(OUT_MODELS, "stage15_optimization_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Stage 15 DONE] Total elapsed: {summary['elapsed_seconds']}s | Summary: {summary_path}")


if __name__ == "__main__":
    main()
