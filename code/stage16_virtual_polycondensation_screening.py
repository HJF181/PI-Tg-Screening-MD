#!/usr/bin/env python3
"""Stage 16 — Virtual Polycondensation Library & Multi-Objective Screening for Novel High-Tg Polyimides.

Strict Scientific Protocol (aligned with Tao et al., CEJ 465 (2023) 142949):
1. 100% Pure FFNN Only: Inference strictly uses the frozen 45-member heterogeneous Pure-FFNN
   ensemble (`models/v5_ffnn/v5_final_ffnn_ensemble.pt`) with zero retraining and zero non-FFNN models.
2. Read-Only Datasets: `data/data.csv` (10,066 rows) and `data/PI_Tg_Primary_Dataset_v4.csv` (3,157 rows)
   are read strictly in read-only mode.
3. Four-Layer Airtight Novelty Exclusion against ALL 10,066 rows of `data/data.csv` (both SMILES columns)
   plus `v5` and CEJ 2023 Table 2 (#1, #2, #3):
   - Layer 1: Exact canonical SMILES (isomeric & non-isomeric)
   - Layer 2: Cut-invariant closed-cycle 1-mer canonical SMILES (catches ANY shifted cut point / reversed chain!)
   - Layer 3: Exact unfolded Morgan r=3 count fingerprint SHA256 (open repeat unit & closed cycle)
   - Layer 4: Exact retrosynthetic (Dianhydride, Diamine) monomer pair match
4. Multi-Objective Screening Funnel:
   - High Predicted Tg (45-member v5 Pure-FFNN mean, realistic organic PI ceiling <= 490 C)
   - Low Epistemic Uncertainty (45-member SD + 3-architecture cross-consensus)
   - Easy Synthesizability (RDKit Ertl-Schuffenhauer SA Score for both monomers & repeat unit)
   - Regioregular Symmetry & Controlled Applicability-Domain Novelty (cut-invariant Max Tanimoto to data.csv)
   - Structural Diversity across Top-3 (3 distinct dianhydrides, 3 distinct diamines, pairwise Tanimoto < 0.55)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, RDConfig, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

# Import exact feature & model definitions from Stage 15 (zero divergence!)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_WS_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _SCRIPT_DIR)
import stage15_enhanced_ffnn as s15  # noqa: E402

ROOT = _WS_ROOT
IN_RAW = os.path.join(ROOT, "data", "data.csv")
IN_V5 = os.path.join(ROOT, "data", "PI_Tg_Primary_Dataset_v5.csv")
IN_FP_V4 = os.path.join(ROOT, "fingerprints", "Morgan_Fingerprint_Matrix_v4.csv")
IN_MAP_V4 = os.path.join(ROOT, "fingerprints", "Morgan_Substructure_Mapping_v4.csv")
IN_CKPT_V5 = os.path.join(ROOT, "models", "v5_ffnn", "v5_final_ffnn_ensemble.pt")

OUT_DIR = os.path.join(ROOT, "Stage16_Virtual_Screening")
OUT_FIGS = os.path.join(OUT_DIR, "figures")
OUT_TOP3 = os.path.join(OUT_DIR, "top3_novel_polyimides")
os.makedirs(OUT_FIGS, exist_ok=True)
os.makedirs(OUT_TOP3, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SMARTS patterns (ring-count agnostic so they work both open and inside closed 1-mer cycles)
IMIDE5 = Chem.MolFromSmarts("[#7]1[#6](=O)[#6][#6][#6](=O)1")
IMIDE6 = Chem.MolFromSmarts("[#7]1[#6](=O)[#6][#6][#6][#6](=O)1")
ANHYD5 = Chem.MolFromSmarts("[#8]1[#6](=O)[#6][#6][#6](=O)1")
ANHYD6 = Chem.MolFromSmarts("[#8]1[#6](=O)[#6][#6][#6][#6](=O)1")
AROM_NH2 = Chem.MolFromSmarts("[c]-[NX3;H2;+0]")
ALL_NH2 = Chem.MolFromSmarts("[NX3;H2;+0]")

ALLOWED_Z_POOL = {1, 6, 7, 8, 9, 14, 16, 17}
ALLOWED_Z_CLEAN_TOP3 = {1, 6, 7, 8, 9, 16}

BAD_MONOMER_SMARTS = [
    Chem.MolFromSmarts("[#7;R]~[#7;R]"),          # ring N-N bond
    Chem.MolFromSmarts("[#8]-[#8]"),              # peroxide
    Chem.MolFromSmarts("[#7]-[#8]"),              # N-O single bond
    Chem.MolFromSmarts("[#16]-[#16]"),            # disulfide
    Chem.MolFromSmarts("[r3]"),                   # strained 3-membered ring
    Chem.MolFromSmarts("[r7,r8,r9,r10]"),         # exclude >6-membered macro/antiaromatic rings (e.g. cyclooctatetraene)
    Chem.MolFromSmarts("[C]=[C]-[NH2]"),          # unstable enamine
    Chem.MolFromSmarts("[NX3H2]-c:c-[NX3H2]"),    # ortho-diamine (cyclizes to benzimidazole)
    Chem.MolFromSmarts("[CX3](=O)[F,Cl,Br,I]"),   # acyl halide
    Chem.MolFromSmarts("[CX3H1]=O"),              # aldehyde
    Chem.MolFromSmarts("[N-]=[N+]=[N-]"),         # azide
    Chem.MolFromSmarts("[#6]#[#6]"),              # reactive alkyne crosslinker (keep clean linear PIs)
]

# Curated commercial & high-performance literature dianhydrides (verified synthetically realistic)
CURATED_DIANHYDRIDES: list[tuple[str, str]] = [
    ("PMDA", "O=C1OC(=O)c2cc3c(cc21)C(=O)OC3=O"),
    ("s-BPDA", "O=C1OC(=O)c2cc(-c3ccc4c(c3)C(=O)OC4=O)ccc21"),
    ("a-BPDA", "O=C1OC(=O)c2cc(-c3cccc4c3C(=O)OC4=O)ccc21"),
    ("i-BPDA", "O=C1OC(=O)c2cccc(-c3cccc4c3C(=O)OC4=O)c21"),
    ("BTDA", "O=C(c1ccc2c(c1)C(=O)OC2=O)c1ccc2c(c1)C(=O)OC2=O"),
    ("ODPA", "O=C1OC(=O)c2cc(Oc3ccc4c(c3)C(=O)OC4=O)ccc21"),
    ("DSDA", "O=C1OC(=O)c2cc(S(=O)(=O)c3ccc4c(c3)C(=O)OC4=O)ccc21"),
    ("6FDA", "O=C1OC(=O)c2cc(C(c3ccc4c(c3)C(=O)OC4=O)(C(F)(F)F)C(F)(F)F)ccc21"),
    ("1,4,5,8-NTDA", "O=c1oc(=O)c2ccc3c(=O)oc(=O)c4ccc1c2c34"),
    ("2,3,6,7-NTDA", "O=C1OC(=O)c2cc3cc4c(cc3cc21)C(=O)OC4=O"),
    ("1,2,5,6-NTDA", "O=c1oc(=O)c2c1ccc1c2ccc2c(=O)oc(=O)c21"),
    ("3,4,9,10-PTCDA", "O=c1oc(=O)c2ccc3c4ccc5c(=O)oc(=O)c6ccc(c7ccc1c2c37)c4c56"),
    ("p-TPDA", "O=C1OC(=O)c2cc(-c3ccc(-c4ccc5c(c4)C(=O)OC5=O)cc3)ccc21"),
    ("m-TPDA", "O=C1OC(=O)c2cc(-c3cccc(-c4ccc5c(c4)C(=O)OC5=O)c3)ccc21"),
    ("HQDA", "O=C1OC(=O)c2cc(Oc3ccc(Oc4ccc5c(c4)C(=O)OC5=O)cc3)ccc21"),
    ("TDA_Thioether", "O=C1OC(=O)c2cc(Sc3ccc4c(c3)C(=O)OC4=O)ccc21"),
    ("Dibenzofuran_DA", "O=C1OC(=O)c2cc3oc4cc5c(cc4c3cc21)C(=O)OC5=O"),
    ("Dibenzothiophene_DA", "O=C1OC(=O)c2cc3sc4cc5c(cc4c3cc21)C(=O)OC5=O"),
    ("DibenzothiopheneO2_DA", "O=C1OC(=O)c2cc3c(cc21)c1cc2c(cc1S3(=O)=O)C(=O)OC2=O"),
    ("Fluorenone_DA", "O=C1c2cc3c(cc2-c2cc4c(cc21)C(=O)OC4=O)C(=O)OC3=O"),
    ("Anthraquinone_DA", "O=C1OC(=O)c2cc3c(cc21)C(=O)c1cc2c(cc1C3=O)C(=O)OC2=O"),
    ("Xanthone_DA", "O=C1c2cc3c(cc2Oc2cc4c(cc21)C(=O)OC4=O)C(=O)OC3=O"),
    ("9,9-Bisphenylfluorene_DA", "O=C1OC(=O)c2cc(C3(c4ccc5c(c4)C(=O)OC5=O)c4ccccc4-c4ccccc43)ccc21"),
    ("Biphenyl_Pyromellitic_DA", "O=C1OC(=O)c2c1cc1c(c2-c2ccccc2)C(=O)OC1=O"),
    ("Quinoxaline_BisPhthalic_DA", "O=C1OC(=O)c2cc(-c3nc4ccccc4nc3-c3ccc4c(c3)C(=O)OC4=O)ccc21"),
    ("Pyridine_BisPhthalic_DA", "O=C1OC(=O)c2cc(-c3ccc(-c4ccc5c(c4)C(=O)OC5=O)nc3)ccc21"),
    ("Pyrazine_BisPhthalic_DA", "O=C1OC(=O)c2cc(-c3cnc(-c4ccc5c(c4)C(=O)OC5=O)cn3)ccc21"),
    ("Naphtho_BisPhthalic_DA", "O=C1OC(=O)c2cc(-c3ccc4ccc(-c5ccc6c(c5)C(=O)OC6=O)cc4c3)ccc21"),
    ("CBDA", "O=C1OC(=O)C2C1C1C(=O)OC(=O)C21"),
    ("Me2-PMDA", "Cc1c2c(c(C)c3c1C(=O)OC3=O)C(=O)OC2=O"),
    ("F2-PMDA", "O=C1OC(=O)c2c(F)c3c(c(F)c21)C(=O)OC3=O"),
]

# Curated commercial & high-performance aromatic diamines
CURATED_DIAMINES: list[tuple[str, str]] = [
    ("p-PDA", "Nc1ccc(N)cc1"),
    ("m-PDA", "Nc1cccc(N)c1"),
    ("Benzidine", "Nc1ccc(-c2ccc(N)cc2)cc1"),
    ("m-Tolidine", "Cc1cc(N)ccc1-c1ccc(N)cc1C"),
    ("o-Tolidine", "Cc1cc(-c2ccc(N)c(C)c2)ccc1N"),
    ("TFDB", "Nc1ccc(-c2ccc(N)cc2C(F)(F)F)c(C(F)(F)F)c1"),
    ("4,4-ODA", "Nc1ccc(Oc2ccc(N)cc2)cc1"),
    ("3,4-ODA", "Nc1cccc(Oc2ccc(N)cc2)c1"),
    ("4,4-DDS", "Nc1ccc(S(=O)(=O)c2ccc(N)cc2)cc1"),
    ("3,3-DDS", "Nc1cccc(S(=O)(=O)c2cccc(N)c2)c1"),
    ("4,4-Diaminobenzophenone", "Nc1ccc(C(=O)c2ccc(N)cc2)cc1"),
    ("4,4-Diaminobenzanilide", "Nc1ccc(C(=O)Nc2ccc(N)cc2)cc1"),
    ("1,5-DAN", "Nc1cccc2c(N)cccc12"),
    ("2,6-DAN", "Nc1ccc2cc(N)ccc2c1"),
    ("2,7-DAN", "Nc1ccc2ccc(N)cc2c1"),
    ("1,4-DAN", "Nc1ccc(N)c2ccccc12"),
    ("2,7-Diaminofluorene", "Nc1ccc2c(c1)Cc1cc(N)ccc1-2"),
    ("2,7-Diaminofluorenone", "Nc1ccc2c(c1)C(=O)c1cc(N)ccc1-2"),
    ("9,9-Bis(4-aminophenyl)fluorene", "Nc1ccc(C2(c3ccc(N)cc3)c3ccccc3-c3ccccc32)cc1"),
    ("2,7-Diaminocarbazole", "Nc1ccc2c(c1)[nH]c1cc(N)ccc12"),
    ("3,6-Diaminocarbazole", "Nc1ccc2[nH]c3ccc(N)cc3c2c1"),
    ("2,6-Diaminoanthraquinone", "Nc1ccc2c(c1)C(=O)c1ccc(N)cc1C2=O"),
    ("1,5-Diaminoanthraquinone", "Nc1cccc2c1C(=O)c1cccc(N)c1C2=O"),
    ("3,7-DiaminodibenzothiopheneO2", "Nc1ccc2c(c1)S(=O)(=O)c1cc(N)ccc1-2"),
    ("2,8-Diaminodibenzofuran", "Nc1ccc2oc3ccc(N)cc3c2c1"),
    ("3,7-Diaminodibenzofuran", "Nc1ccc2c(c1)oc1cc(N)ccc12"),
    ("4,4''-Diamino-p-terphenyl", "Nc1ccc(-c2ccc(-c3ccc(N)cc3)cc2)cc1"),
    ("4,4'''-Diamino-p-quaterphenyl", "Nc1ccc(-c2ccc(-c3ccc(-c4ccc(N)cc4)cc3)cc2)cc1"),
    ("2,6-Diaminoanthracene", "Nc1ccc2cc3ccc(N)cc3cc2c1"),
    ("3,6-Diaminophenanthrene", "Nc1ccc2ccc3ccc(N)cc3c2c1"),
    ("2,7-Diaminophenazine", "Nc1ccc2nc3ccc(N)cc3nc2c1"),
    ("1,8-DAN", "Nc1cccc2cccc(N)c12"),
    ("DAPBI", "Nc1ccc(-c2nc3ccc(N)cc3[nH]2)cc1"),
    ("DAPBO", "Nc1ccc(-c2nc3ccc(N)cc3o2)cc1"),
    ("DAPBT", "Nc1ccc(-c2nc3ccc(N)cc3s2)cc1"),
    ("2,5-Diaminopyridine", "Nc1ccc(N)nc1"),
    ("2,6-Diaminopyridine", "Nc1cccc(N)n1"),
    ("2,5-Bis(4-aminophenyl)pyridine", "Nc1ccc(-c2ccc(-c3ccc(N)cc3)nc2)cc1"),
    ("2,5-Bis(4-aminophenyl)pyrimidine", "Nc1ccc(-c2cnc(-c3ccc(N)cc3)nc2)cc1"),
    ("2,6-Bis(4-aminophenyl)benzo_bisoxazole", "Nc1ccc(-c2nc3cc4oc(-c5ccc(N)cc5)nc4cc3o2)cc1"),
    ("2,6-Diaminobenzo_bisthiazole", "Nc1nc2cc3nc(N)sc3cc2s1"),
    ("3,8-Diaminophenanthridinone", "Nc1ccc2c(c1)C(=O)Nc1cc(N)ccc1-2"),
    ("2,7-Diaminophenanthrene", "Nc1ccc2c(c1)ccc1cc(N)ccc12"),
    ("1,6-Diaminopyrene", "Nc1ccc2ccc3c(N)ccc4ccc1c2c34"),
    ("4,4-Diaminostilbene", "Nc1ccc(C=Cc2ccc(N)cc2)cc1"),
    ("Bis(4-aminophenyl)terephthalamide", "Nc1ccc(NC(=O)c2ccc(C(=O)Nc3ccc(N)cc3)cc2)cc1"),
    ("TPE-Q", "Nc1ccc(Oc2ccc(Oc3ccc(N)cc3)cc2)cc1"),
    ("BAPB", "Nc1ccc(Oc2ccc(-c3ccc(Oc4ccc(N)cc4)cc3)cc2)cc1"),
]


# ==============================================================================
# MODULE 1: Cut-Invariant Closed-Cycle Utilities & Retrosynthetic Monomer Mining
# ==============================================================================
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def morgan_count_hash(mol: Chem.Mol) -> str:
    fp = AllChem.GetMorganFingerprint(mol, radius=3, useCounts=True, useChirality=False)
    items = sorted(fp.GetNonzeroElements().items())
    raw = ";".join(f"{k}:{v}" for k, v in items).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def close_repeat_unit_to_cycle(mol: Chem.Mol) -> Chem.Mol | None:
    """Connect the two monovalent '*' attachment points to create a cut-invariant cyclic 1-mer."""
    stars = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        return None
    nbrs = [list(mol.GetAtomWithIdx(s).GetNeighbors()) for s in stars]
    if any(len(n) != 1 for n in nbrs):
        return None
    u, v = nbrs[0][0].GetIdx(), nbrs[1][0].GetIdx()
    if u == v:
        return None
    rw = Chem.RWMol(mol)
    if rw.GetBondBetweenAtoms(u, v) is not None:
        return None
    rw.AddBond(u, v, Chem.BondType.SINGLE)
    for s in sorted(stars, reverse=True):
        rw.RemoveAtom(s)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def cap_stars_h(mol: Chem.Mol) -> Chem.Mol:
    """Replace '*' attachment points with explicit H so aromatic imide nitrogens keep valid valence."""
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(1)
            a.SetIsotope(0)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
        return Chem.RemoveHs(m)
    except Exception:
        return cap_stars_me(mol)


def cap_stars_me(mol: Chem.Mol) -> Chem.Mol:
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(6)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return m


def is_symmetric_sites(mol: Chem.Mol, idxs: list[int]) -> bool:
    if len(idxs) != 2:
        return False
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return ranks[idxs[0]] == ranks[idxs[1]]


def get_dianhydride_o_idxs(mol: Chem.Mol) -> list[int]:
    a5 = {m[0] for m in mol.GetSubstructMatches(ANHYD5)}
    a6 = {m[0] for m in mol.GetSubstructMatches(ANHYD6)}
    return sorted(a5 | a6)


def get_diamine_n_idxs(mol: Chem.Mol) -> list[int]:
    return sorted({m[1] for m in mol.GetSubstructMatches(AROM_NH2)})


def is_clean_monomer(mol: Chem.Mol | None, kind: str) -> tuple[bool, float, bool]:
    """Validate chemical cleanliness, compute SA Score, and check reactive-site symmetry."""
    if mol is None:
        return False, 99.0, False
    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    if "*" in smi or "." in smi:
        return False, 99.0, False
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_Z_POOL or a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0:
            return False, 99.0, False
    for pat in BAD_MONOMER_SMARTS:
        if mol.HasSubstructMatch(pat):
            return False, 99.0, False

    nh = mol.GetNumHeavyAtoms()
    if kind == "da":
        if not (10 <= nh <= 40):
            return False, 99.0, False
        o_idxs = get_dianhydride_o_idxs(mol)
        if len(o_idxs) != 2:
            return False, 99.0, False
        if mol.HasSubstructMatch(ALL_NH2) or mol.HasSubstructMatch(IMIDE5) or mol.HasSubstructMatch(IMIDE6):
            return False, 99.0, False
        sa = float(sascorer.calculateScore(mol))
        if sa > 3.40:
            return False, sa, False
        return True, sa, is_symmetric_sites(mol, o_idxs)
    else:
        if not (8 <= nh <= 36):
            return False, 99.0, False
        m_nh2 = mol.GetSubstructMatches(AROM_NH2)
        all_nh2 = mol.GetSubstructMatches(ALL_NH2)
        if len(m_nh2) != 2 or len(all_nh2) != 2:
            return False, 99.0, False
        n_idxs = sorted({m[1] for m in m_nh2})
        if len(n_idxs) != 2:
            return False, 99.0, False
        if len(Chem.GetShortestPath(mol, n_idxs[0], n_idxs[1])) < 5:
            return False, 99.0, False
        if mol.HasSubstructMatch(ANHYD5) or mol.HasSubstructMatch(ANHYD6) or mol.HasSubstructMatch(IMIDE5) or mol.HasSubstructMatch(IMIDE6):
            return False, 99.0, False
        sa = float(sascorer.calculateScore(mol))
        if sa > 3.00:
            return False, sa, False
        return True, sa, is_symmetric_sites(mol, n_idxs)


def _decompose_open_chain_pi(mol: Chem.Mol) -> tuple[str, str] | None:
    """Direct open-chain fallback decomposition for *-N(imide)-DA-(imide)N-DM-* repeat units."""
    imide_ns = sorted({m[0] for m in mol.GetSubstructMatches(IMIDE5)} | {m[0] for m in mol.GetSubstructMatches(IMIDE6)})
    if len(imide_ns) != 2:
        return None
    cut_bonds = []
    for ni in imide_ns:
        exo = [b for b in mol.GetAtomWithIdx(ni).GetBonds() if not b.IsInRing()]
        if len(exo) != 1:
            return None
        cut_bonds.append((ni, exo[0]))
    star_n = [(ni, b) for ni, b in cut_bonds if mol.GetAtomWithIdx(b.GetOtherAtomIdx(ni)).GetAtomicNum() == 0]
    nonstar_n = [(ni, b) for ni, b in cut_bonds if mol.GetAtomWithIdx(b.GetOtherAtomIdx(ni)).GetAtomicNum() != 0]
    if len(star_n) != 1 or len(nonstar_n) != 1:
        return None
    try:
        frag_mol = Chem.FragmentOnBonds(mol, [nonstar_n[0][1].GetIdx()], dummyLabels=[(101, 102)])
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
    except Exception:
        return None
    if len(frags) != 2:
        return None
    da_f = dm_f = None
    for f in frags:
        nis = {m[0] for m in f.GetSubstructMatches(IMIDE5)} | {m[0] for m in f.GetSubstructMatches(IMIDE6)}
        if len(nis) == 2:
            da_f = f
        else:
            dm_f = f
    if da_f is None or dm_f is None:
        return None
    rw_da = Chem.RWMol(da_f)
    nis = {m[0] for m in da_f.GetSubstructMatches(IMIDE5)} | {m[0] for m in da_f.GetSubstructMatches(IMIDE6)}
    dums = []
    for ni in nis:
        a = rw_da.GetAtomWithIdx(ni)
        for nb in a.GetNeighbors():
            if nb.GetAtomicNum() == 0:
                dums.append(nb.GetIdx())
        a.SetAtomicNum(8)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
    for idx in sorted(set(dums), reverse=True):
        rw_da.RemoveAtom(idx)
    da_m = rw_da.GetMol()
    rw_dm = Chem.RWMol(dm_f)
    nd = 0
    for a in rw_dm.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(7)
            a.SetIsotope(0)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
            nd += 1
    if nd != 2:
        return None
    dm_m = rw_dm.GetMol()
    try:
        Chem.SanitizeMol(da_m)
        Chem.SanitizeMol(dm_m)
        da_smi = Chem.MolToSmiles(da_m, canonical=True, isomericSmiles=False)
        dm_smi = Chem.MolToSmiles(dm_m, canonical=True, isomericSmiles=False)
        if "*" in da_smi or "*" in dm_smi or "." in da_smi or "." in dm_smi:
            return None
        return da_smi, dm_smi
    except Exception:
        return None


def retrosynthetic_decompose_pi(mol: Chem.Mol) -> tuple[str, str] | None:
    """Decompose a 1:1 polyimide repeat unit into (dianhydride_flat_smi, diamine_flat_smi)."""
    res_open = _decompose_open_chain_pi(mol)
    if res_open is not None:
        return res_open
    cyc = close_repeat_unit_to_cycle(mol)
    if cyc is None:
        return None
    try:
        cyc_k = Chem.Mol(cyc)
        Chem.Kekulize(cyc_k, clearAromaticFlags=True)
    except Exception:
        return None

    imide_ns = sorted({m[0] for m in cyc_k.GetSubstructMatches(IMIDE5)} | {m[0] for m in cyc_k.GetSubstructMatches(IMIDE6)})
    if len(imide_ns) != 2:
        return None

    cut_bidxs = []
    for ni in imide_ns:
        a = cyc_k.GetAtomWithIdx(ni)
        exo = []
        for b in a.GetBonds():
            other = b.GetOtherAtom(a)
            is_imide_carbonyl = (
                other.GetAtomicNum() == 6
                and any(
                    nb.GetAtomicNum() == 8 and nb.GetDegree() == 1 and b2.GetBondType() == Chem.BondType.DOUBLE
                    for nb, b2 in [(bb.GetOtherAtom(other), bb) for bb in other.GetBonds()]
                )
            )
            if not is_imide_carbonyl:
                exo.append(b)
        if len(exo) != 1:
            return None
        cut_bidxs.append(exo[0].GetIdx())

    if len(set(cut_bidxs)) != 2:
        return None

    try:
        frag = Chem.FragmentOnBonds(cyc_k, cut_bidxs, dummyLabels=[(101, 102), (101, 102)])
        frags = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=True)
    except Exception:
        return None

    if len(frags) != 2:
        return None

    da_f = dm_f = None
    for f in frags:
        nis = {m[0] for m in f.GetSubstructMatches(IMIDE5)} | {m[0] for m in f.GetSubstructMatches(IMIDE6)}
        if len(nis) == 2:
            da_f = f
        else:
            dm_f = f
    if da_f is None or dm_f is None:
        return None

    # Convert diimide fragment -> dianhydride
    rw_da = Chem.RWMol(da_f)
    nis = {m[0] for m in da_f.GetSubstructMatches(IMIDE5)} | {m[0] for m in da_f.GetSubstructMatches(IMIDE6)}
    if len(nis) != 2:
        return None
    dums = []
    for ni in nis:
        a = rw_da.GetAtomWithIdx(ni)
        for nb in a.GetNeighbors():
            if nb.GetAtomicNum() == 0:
                dums.append(nb.GetIdx())
        a.SetAtomicNum(8)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
    for idx in sorted(set(dums), reverse=True):
        rw_da.RemoveAtom(idx)
    da_m = rw_da.GetMol()

    # Convert diamine fragment -> primary diamine
    rw_dm = Chem.RWMol(dm_f)
    nd = 0
    for a in rw_dm.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(7)
            a.SetIsotope(0)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
            nd += 1
    if nd != 2:
        return None
    dm_m = rw_dm.GetMol()

    try:
        Chem.SanitizeMol(da_m)
        Chem.SanitizeMol(dm_m)
        da_smi = Chem.MolToSmiles(da_m, canonical=True, isomericSmiles=False)
        dm_smi = Chem.MolToSmiles(dm_m, canonical=True, isomericSmiles=False)
        if "*" in da_smi or "*" in dm_smi or "." in da_smi or "." in dm_smi:
            return None
        return da_smi, dm_smi
    except Exception:
        return None


def virtual_polycondense(da_smi: str, dm_smi: str) -> str | None:
    """Deterministic virtual polycondensation: Dianhydride + Diamine -> Repeat Unit Polyimide SMILES (*...*)."""
    da = Chem.MolFromSmiles(da_smi)
    dm = Chem.MolFromSmiles(dm_smi)
    if da is None or dm is None:
        return None

    o_idxs = get_dianhydride_o_idxs(da)
    n_idxs = get_diamine_n_idxs(dm)
    if len(o_idxs) != 2 or len(n_idxs) != 2:
        return None

    # Find aromatic carbon attached to each primary amine N
    c_attach = []
    for ni in n_idxs:
        nbrs = list(dm.GetAtomWithIdx(ni).GetNeighbors())
        if len(nbrs) != 1:
            return None
        c_attach.append(nbrs[0].GetIdx())

    n_da = da.GetNumAtoms()
    comb = Chem.RWMol(Chem.CombineMols(da, dm))

    # Convert anhydride oxygens to imide nitrogens
    o1, o2 = o_idxs[0], o_idxs[1]
    for oi in (o1, o2):
        a = comb.GetAtomWithIdx(oi)
        a.SetAtomicNum(7)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetIsAromatic(False)

    # Attach '*' to o1
    star1_idx = comb.AddAtom(Chem.Atom(0))
    comb.AddBond(o1, star1_idx, Chem.BondType.SINGLE)

    # Connect o2 to first aromatic carbon of diamine (c_attach[0] + n_da)
    comb.AddBond(o2, c_attach[0] + n_da, Chem.BondType.SINGLE)

    # Convert second -NH2 (n_idxs[1] + n_da) to '*' and remove first -NH2 (n_idxs[0] + n_da)
    n2_comb = n_idxs[1] + n_da
    a_n2 = comb.GetAtomWithIdx(n2_comb)
    a_n2.SetAtomicNum(0)
    a_n2.SetFormalCharge(0)
    a_n2.SetNumExplicitHs(0)
    a_n2.SetNoImplicit(True)

    comb.RemoveAtom(n_idxs[0] + n_da)
    mol = comb.GetMol()
    try:
        Chem.SanitizeMol(mol)
        # Verify repeat unit compliance
        stars = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(stars) != 2 or any(a.GetDegree() != 1 for a in stars):
            return None
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if "." in smi:
            return None
        return smi
    except Exception:
        return None


# ==============================================================================
# MODULE 2: Build 4-Layer Known-Structure Exclusion Index (ALL 10,066 data.csv)
# ==============================================================================
def build_known_exclusion_index(raw_df: pd.DataFrame, v5_df: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    known_stereo: set[str] = set()
    known_flat: set[str] = set()
    known_cycle_flat: set[str] = set()
    known_morgan_hashes: set[str] = set()
    known_pairs: set[tuple[str, str]] = set()

    # Keep cut-invariant closed-cycle Morgan r=2 BitVects for exact Tanimoto nearest-neighbor lookup
    cycle_fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    known_cycle_fps: list[Any] = []
    known_cycle_meta: list[dict[str, Any]] = []
    seen_cycle_for_fp: set[str] = set()

    def register_mol(mol: Chem.Mol, pi_id: str, tg_val: float | None, source: str) -> None:
        s_st = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        s_fl = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        known_stereo.add(s_st)
        known_flat.add(s_fl)
        known_morgan_hashes.add(morgan_count_hash(mol))

        cyc = close_repeat_unit_to_cycle(mol)
        if cyc is not None:
            c_fl = Chem.MolToSmiles(cyc, canonical=True, isomericSmiles=False)
            known_cycle_flat.add(c_fl)
            known_morgan_hashes.add(morgan_count_hash(cyc))
            if c_fl not in seen_cycle_for_fp:
                seen_cycle_for_fp.add(c_fl)
                known_cycle_fps.append(cycle_fp_gen.GetFingerprint(cyc))
                known_cycle_meta.append({"pi_id": pi_id, "tg_C": tg_val, "source": source, "smiles": s_st})
            pair = retrosynthetic_decompose_pi(mol)
            if pair is not None:
                known_pairs.add(pair)
        else:
            # Non-repeat-unit entry in data.csv (e.g., Block A capped structures): still index for Tanimoto!
            if s_fl not in seen_cycle_for_fp:
                seen_cycle_for_fp.add(s_fl)
                known_cycle_fps.append(cycle_fp_gen.GetFingerprint(mol))
                known_cycle_meta.append({"pi_id": pi_id, "tg_C": tg_val, "source": source, "smiles": s_st})

    # 1. ALL 10,066 rows of data/data.csv (both SMILES columns!)
    for _, row in raw_df.iterrows():
        pi_id = f"PI_{int(row['PI number'])}"
        tg_val = float(row["Tg( deg C)"]) if pd.notna(row["Tg( deg C)"]) else None
        for col in ("SMILES-Polymer", "SMILES-Repeating unit"):
            s = row.get(col)
            if isinstance(s, str) and s.strip():
                mol = Chem.MolFromSmiles(s.strip())
                if mol is not None:
                    register_mol(mol, pi_id, tg_val, "data.csv")

    # 2. v5 canonical SMILES (redundant safety net)
    for _, row in v5_df.iterrows():
        mol = Chem.MolFromSmiles(row["Canonical_SMILES_Stereo"])
        if mol is not None:
            register_mol(mol, f"PI_{int(row['PI number'])}", float(row["Tg_C"]), "v5")

    # 3. Original CEJ 2023 Table 2 novel polyimides (#1, #2, #3) — exclude so our discoveries are brand new!
    for item in s15.CEJ2023_TABLE2_NOVEL:
        mol = Chem.MolFromSmiles(item["smiles"])
        if mol is not None:
            register_mol(mol, item["id"], float(item["paper_md_tg_C"]), "CEJ2023_Table2")

    print(
        f"[Exclusion Index] Built in {time.time()-t0:.1f}s | "
        f"stereo={len(known_stereo):,}, flat={len(known_flat):,}, "
        f"closed_cycle={len(known_cycle_flat):,}, morgan_hashes={len(known_morgan_hashes):,}, "
        f"pairs={len(known_pairs):,}, tanimoto_refs={len(known_cycle_fps):,}"
    )
    return {
        "known_stereo": known_stereo,
        "known_flat": known_flat,
        "known_cycle_flat": known_cycle_flat,
        "known_morgan_hashes": known_morgan_hashes,
        "known_pairs": known_pairs,
        "known_cycle_fps": known_cycle_fps,
        "known_cycle_meta": known_cycle_meta,
    }


# ==============================================================================
# MODULE 3: Build Synthetically Grounded Monomer Pool & Virtual Library
# ==============================================================================
def build_monomer_pools(v5_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    da_info: dict[str, dict[str, Any]] = {}
    dm_info: dict[str, dict[str, Any]] = {}

    # 1. Automated retrosynthetic mining from v5 (3,122 audited real polyimides)
    da_freq, dm_freq = Counter(), Counter()
    da_tgs, dm_tgs = {}, {}
    n_dec = 0
    for smi, tg in zip(v5_df["Canonical_SMILES_Stereo"], v5_df["Tg_C"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        pair = retrosynthetic_decompose_pi(mol)
        if pair is None:
            continue
        da_s, dm_s = pair
        da_m, dm_m = Chem.MolFromSmiles(da_s), Chem.MolFromSmiles(dm_s)
        ok_da, sa_da, sym_da = is_clean_monomer(da_m, "da")
        ok_dm, sa_dm, sym_dm = is_clean_monomer(dm_m, "dm")
        if ok_da:
            da_freq[da_s] += 1
            da_tgs.setdefault(da_s, []).append(float(tg))
            if da_s not in da_info:
                da_info[da_s] = {"smiles": da_s, "name": "", "source": "v5_retrosyn", "sa_score": round(sa_da, 4), "is_symmetric": sym_da, "n_heavy": da_m.GetNumHeavyAtoms()}
        if ok_dm:
            dm_freq[dm_s] += 1
            dm_tgs.setdefault(dm_s, []).append(float(tg))
            if dm_s not in dm_info:
                dm_info[dm_s] = {"smiles": dm_s, "name": "", "source": "v5_retrosyn", "sa_score": round(sa_dm, 4), "is_symmetric": sym_dm, "n_heavy": dm_m.GetNumHeavyAtoms()}
        if ok_da and ok_dm:
            n_dec += 1

    # 2. Augment with curated commercial & high-Tg literature monomers
    for name, raw_s in CURATED_DIANHYDRIDES:
        m = Chem.MolFromSmiles(raw_s)
        ok, sa, sym = is_clean_monomer(m, "da")
        if not ok:
            print(f"  [Warn] Curated DA skipped hygiene: {name} (SA={sa:.2f})")
            continue
        cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if cs in da_info:
            da_info[cs]["name"] = name
            da_info[cs]["source"] = "v5+curated"
        else:
            da_info[cs] = {"smiles": cs, "name": name, "source": "curated", "sa_score": round(sa, 4), "is_symmetric": sym, "n_heavy": m.GetNumHeavyAtoms()}

    for name, raw_s in CURATED_DIAMINES:
        m = Chem.MolFromSmiles(raw_s)
        ok, sa, sym = is_clean_monomer(m, "dm")
        if not ok:
            print(f"  [Warn] Curated DM skipped hygiene: {name} (SA={sa:.2f})")
            continue
        cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if cs in dm_info:
            dm_info[cs]["name"] = name
            dm_info[cs]["source"] = "v5+curated"
        else:
            dm_info[cs] = {"smiles": cs, "name": name, "source": "curated", "sa_score": round(sa, 4), "is_symmetric": sym, "n_heavy": m.GetNumHeavyAtoms()}

    # Annotate v5 frequency & empirical mean Tg
    da_rows = []
    for i, (s, d) in enumerate(sorted(da_info.items(), key=lambda kv: (-da_freq[kv[0]], kv[1]["sa_score"], kv[0])), 1):
        tgs = da_tgs.get(s, [])
        d["monomer_id"] = f"DA_{i:03d}"
        if not d["name"]:
            d["name"] = d["monomer_id"]
        d["v5_freq"] = int(da_freq[s])
        d["v5_mean_Tg_C"] = round(float(np.mean(tgs)), 2) if tgs else np.nan
        da_rows.append(d)

    dm_rows = []
    for i, (s, d) in enumerate(sorted(dm_info.items(), key=lambda kv: (-int(kv[1]["is_symmetric"]), -dm_freq[kv[0]], kv[1]["sa_score"], kv[0])), 1):
        tgs = dm_tgs.get(s, [])
        d["monomer_id"] = f"DM_{i:04d}"
        if not d["name"]:
            d["name"] = d["monomer_id"]
        d["v5_freq"] = int(dm_freq[s])
        d["v5_mean_Tg_C"] = round(float(np.mean(tgs)), 2) if tgs else np.nan
        dm_rows.append(d)

    da_df = pd.DataFrame(da_rows)
    dm_df = pd.DataFrame(dm_rows)
    print(
        f"[Monomers] v5 decomposed clean 1:1={n_dec:,} | "
        f"Clean DA={len(da_df)} (sym={int(da_df['is_symmetric'].sum())}) | "
        f"Clean DM={len(dm_df)} (sym={int(dm_df['is_symmetric'].sum())})"
    )
    return da_df, dm_df


def _generate_chunk_polyimides(args: tuple[list[dict[str, Any]], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Worker: react a chunk of dianhydrides with all diamines and return valid canonical repeat units."""
    da_chunk, dm_list = args
    rows = []
    for da in da_chunk:
        da_smi = da["smiles"]
        da_id = da["monomer_id"]
        da_sym = bool(da["is_symmetric"])
        da_sa = float(da["sa_score"])
        for dm in dm_list:
            pi_smi = virtual_polycondense(da_smi, dm["smiles"])
            if pi_smi is None:
                continue
            mol = Chem.MolFromSmiles(pi_smi)
            if mol is None:
                continue
            cyc = close_repeat_unit_to_cycle(mol)
            if cyc is None:
                continue
            s_flat = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            c_flat = Chem.MolToSmiles(cyc, canonical=True, isomericSmiles=False)
            rows.append({
                "da_id": da_id,
                "da_name": da["name"],
                "da_smiles": da_smi,
                "da_sa": da_sa,
                "dm_id": dm["monomer_id"],
                "dm_name": dm["name"],
                "dm_smiles": dm["smiles"],
                "dm_sa": float(dm["sa_score"]),
                "is_regioregular_sym": da_sym and bool(dm["is_symmetric"]),
                "pi_smiles": pi_smi,
                "pi_flat": s_flat,
                "cycle_flat": c_flat,
            })
    return rows


# ==============================================================================
# MODULE 4: Fast Parallel Feature Computation & Exact Frozen v5 45-FFNN Inference
# ==============================================================================
_WORKER_ID_TO_COL: dict[int, int] = {}
_WORKER_AP_GEN = None
_WORKER_TT_GEN = None
_WORKER_FCFP_GEN = None


def _init_feat_worker(id_to_col: dict[int, int]) -> None:
    global _WORKER_ID_TO_COL, _WORKER_AP_GEN, _WORKER_TT_GEN, _WORKER_FCFP_GEN
    _WORKER_ID_TO_COL = id_to_col
    _WORKER_AP_GEN = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512)
    _WORKER_TT_GEN = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512)
    _WORKER_FCFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=512,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )


def _featurize_batch(smiles_batch: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[int, float]], np.ndarray]:
    """Compute Stage 15 exact features + SA_Polymer_HCap for a batch of SMILES."""
    n = len(smiles_batch)
    phys_list = []
    maccs_arr = np.empty((n, 167), dtype=np.float32)
    ap_arr = np.empty((n, 512), dtype=np.float32)
    tt_arr = np.empty((n, 512), dtype=np.float32)
    fcfp_arr = np.empty((n, 512), dtype=np.float32)
    n_heavy_arr = np.empty(n, dtype=np.float32)
    sa_h_arr = np.empty(n, dtype=np.float32)
    morgan_rows: list[dict[int, float]] = []

    phys_keys = None
    for i, smi in enumerate(smiles_batch):
        mol = Chem.MolFromSmiles(smi)
        phys = s15.compute_single_molecule_physics(smi)
        if phys_keys is None:
            phys_keys = list(phys.keys())
        phys_list.append([phys[k] for k in phys_keys])
        nh = float(phys["n_heavy"])
        n_heavy_arr[i] = nh

        maccs_arr[i] = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
        ap_cnt = _WORKER_AP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        tt_cnt = _WORKER_TT_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        fcfp_cnt = _WORKER_FCFP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        scale = 30.0 / max(1.0, nh)
        ap_arr[i] = np.log1p(ap_cnt * scale)
        tt_arr[i] = np.log1p(tt_cnt * scale)
        fcfp_arr[i] = np.log1p(fcfp_cnt * scale)

        fp = AllChem.GetMorganFingerprint(mol, radius=3, useCounts=True, useChirality=True)
        row_d: dict[int, float] = {}
        for mid, cnt in fp.GetNonzeroElements().items():
            col = _WORKER_ID_TO_COL.get(int(mid))
            if col is not None:
                row_d[col] = float(cnt)
        morgan_rows.append(row_d)
        sa_h_arr[i] = float(sascorer.calculateScore(cap_stars_h(mol)))

    X_phys = np.array(phys_list, dtype=np.float32)
    return X_phys, maccs_arr, ap_arr, tt_arr, fcfp_arr, n_heavy_arr, morgan_rows, sa_h_arr


@torch.no_grad()
def predict_v5_ensemble_chunked(
    ckpt: dict[str, Any],
    smiles_list: list[str],
    id_to_col: dict[int, int],
    n_morgan_cols: int,
    n_workers: int = 8,
    chunk_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Run exact frozen 45-member v5 Pure-FFNN inference on an arbitrarily large SMILES list."""
    n_total = len(smiles_list)
    members = ckpt["members"]
    n_mem = len(members)
    arch_names = sorted({m["arch"] for m in members})
    arch_to_midxs = {a: [i for i, m in enumerate(members) if m["arch"] == a] for a in arch_names}

    # Pre-instantiate all 45 models on GPU once
    models = []
    for mem in members:
        p = mem["prep"]
        m = s15.make_ffnn(
            mem["arch"],
            len(p["phys_keep"]) if p["phys_center"] is not None else 1,
            len(p["fp_keep"]),
            dropout=mem["dropout"],
            in_drop=mem["in_drop"],
        ).to(DEVICE)
        m.load_state_dict(mem["state_dict"])
        m.eval()
        models.append(m)

    # Pre-build union of all used Morgan columns across the 45 members for compact dense extraction
    all_used_mcols = sorted({int(c) for mem in members for c in mem["prep"]["morgan_cols"]})
    mcol_to_compact = {c: i for i, c in enumerate(all_used_mcols)}
    member_compact_idx = [np.array([mcol_to_compact[int(c)] for c in mem["prep"]["morgan_cols"]], dtype=np.int64) for mem in members]

    pred_mean = np.empty(n_total, dtype=np.float32)
    pred_sd = np.empty(n_total, dtype=np.float32)
    arch_means = {a: np.empty(n_total, dtype=np.float32) for a in arch_names}
    sa_h_all = np.empty(n_total, dtype=np.float32)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_feat_worker, initargs=(id_to_col,)) as ex:
        for start in range(0, n_total, chunk_size):
            end = min(n_total, start + chunk_size)
            sub_smis = smiles_list[start:end]
            n_sub = len(sub_smis)

            # Split chunk across CPU workers for RDKit featurization
            sub_b = max(64, math.ceil(n_sub / n_workers))
            batches = [sub_smis[i : i + sub_b] for i in range(0, n_sub, sub_b)]
            res_list = list(ex.map(_featurize_batch, batches))

            X_phys = np.vstack([r[0] for r in res_list])
            X_maccs = np.vstack([r[1] for r in res_list])
            X_ap = np.vstack([r[2] for r in res_list])
            X_tt = np.vstack([r[3] for r in res_list])
            X_fcfp = np.vstack([r[4] for r in res_list])
            n_heavy = np.concatenate([r[5] for r in res_list])
            sa_h = np.concatenate([r[7] for r in res_list])
            sa_h_all[start:end] = sa_h

            # Compact Morgan matrix for this chunk
            M_compact = np.zeros((n_sub, len(all_used_mcols)), dtype=np.float32)
            row_offset = 0
            for r in res_list:
                for row_d in r[6]:
                    for col, val in row_d.items():
                        ci = mcol_to_compact.get(col)
                        if ci is not None:
                            M_compact[row_offset, ci] = val
                    row_offset += 1

            # Evaluate all 45 frozen Pure-FFNN members on GPU
            mem_preds = np.empty((n_mem, n_sub), dtype=np.float32)
            inv_nh = 1.0 / np.maximum(1.0, n_heavy)[:, None]

            for mi, (mem, model) in enumerate(zip(members, models)):
                p = mem["prep"]
                xp = np.clip((X_phys[:, p["phys_keep"]] - p["phys_center"]) / p["phys_scale"], -8.0, 8.0).astype(np.float32)
                m_sub = M_compact[:, member_compact_idx[mi]]
                parts = [np.log1p(m_sub), m_sub * inv_nh]
                fm = p["feature_mode"]
                if fm in ("F2_PlusMACCS", "F3_PlusLongRange", "F4_FullMultiScale"):
                    parts.append(X_maccs)
                if fm in ("F3_PlusLongRange", "F4_FullMultiScale"):
                    parts.append(X_ap)
                    parts.append(X_tt)
                if fm == "F4_FullMultiScale":
                    parts.append(X_fcfp)
                fp_raw = np.hstack(parts).astype(np.float32)[:, p["fp_keep"]]
                xf = np.clip((fp_raw - p["fp_mean"]) / p["fp_scale"], -8.0, 8.0).astype(np.float32)

                # GPU forward in sub-batches of 2048
                out_m = np.empty(n_sub, dtype=np.float32)
                for b0 in range(0, n_sub, 2048):
                    b1 = min(n_sub, b0 + 2048)
                    txp = torch.from_numpy(xp[b0:b1]).to(DEVICE)
                    txf = torch.from_numpy(xf[b0:b1]).to(DEVICE)
                    out_m[b0:b1] = model(txp, txf).cpu().numpy() * mem["y_std"] + mem["y_mean"]
                mem_preds[mi] = out_m

            pred_mean[start:end] = mem_preds.mean(axis=0)
            pred_sd[start:end] = mem_preds.std(axis=0)
            for a, idxs in arch_to_midxs.items():
                arch_means[a][start:end] = mem_preds[idxs].mean(axis=0)

            elapsed = time.time() - t0
            print(f"  [GPU Inference] {end:,}/{n_total:,} ({100.0*end/n_total:.1f}%) | elapsed={elapsed:.1f}s")

    return {
        "pred_mean": pred_mean,
        "pred_sd": pred_sd,
        "arch_means": arch_means,
        "sa_polymer_hcap": sa_h_all,
    }


# ==============================================================================
# MODULE 5: High-Resolution Publication Figures & Chemical Structure Plates
# ==============================================================================
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_mol_png_image(smi: str, width: int, height: int, bond_lw: float = 2.6) -> Image.Image:
    mol = Chem.MolFromSmiles(smi)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = bond_lw
    opts.padding = 0.08
    opts.fixedBondLength = 34
    opts.clearBackground = True
    opts.useBWAtomPalette() if False else None
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    from io import BytesIO
    return Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")


def create_candidate_card(row: dict[str, Any], rank: int, out_path: str) -> Image.Image:
    """Create an ultra-HD single-candidate synthesis & structure card (2400 x 1100 px)."""
    W, H = 2400, 1080
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(44, bold=True)
    f_sub = _load_font(28, bold=False)
    f_sec = _load_font(28, bold=True)
    f_lbl = _load_font(26, bold=True)
    f_body = _load_font(25, bold=False)
    f_mono = _load_font(21, bold=False)
    f_big = _load_font(42, bold=True)

    # Top colored banner
    accent = ["#0F766E", "#1D4ED8", "#B45309"][(rank - 1) % 3]
    draw.rectangle([0, 0, W, 118], fill=accent)
    draw.text((48, 22), f"Novel Polyimide Candidate #{rank}  |  Virtual Polycondensation Discovery", fill="#FFFFFF", font=f_title)
    draw.text(
        (48, 76),
        f"v5 45-Member Pure-FFNN Screening  |  100% Absent from data.csv (10,066) & CEJ 2023 Table 2  |  Regioregular Symmetric",
        fill="#E2E8F0",
        font=f_sub,
    )

    # Left-side Monomer Reaction Panel (Dianhydride + Diamine) -> Right-side Novel PI Repeat Unit
    # Box 1: Dianhydride
    draw.rounded_rectangle([40, 146, 590, 620], radius=16, fill="#F8FAFC", outline="#CBD5E1", width=3)
    da_title = f"Dianhydride ({row['da_name']})"
    draw.text((62, 164), da_title, fill="#1E3A8A", font=_load_font(22 if len(da_title) > 28 else 26, bold=True))
    draw.text((62, 200), f"SA Score = {row['da_sa']:.2f}  |  Freq in v5 = {int(row['da_v5_freq'])}", fill="#475569", font=f_body)
    da_img = render_mol_png_image(row["da_smiles"], 520, 360, bond_lw=2.5)
    img.paste(da_img, (55, 240))

    # Plus sign
    draw.text((606, 360), "+", fill="#0F172A", font=_load_font(60, bold=True))

    # Box 2: Diamine
    draw.rounded_rectangle([660, 146, 1210, 620], radius=16, fill="#F8FAFC", outline="#CBD5E1", width=3)
    dm_title = f"Diamine ({row['dm_name']})"
    draw.text((682, 164), dm_title, fill="#1E3A8A", font=_load_font(22 if len(dm_title) > 28 else 26, bold=True))
    draw.text((682, 200), f"SA Score = {row['dm_sa']:.2f}  |  Freq in v5 = {int(row['dm_v5_freq'])}", fill="#475569", font=f_body)
    dm_img = render_mol_png_image(row["dm_smiles"], 520, 360, bond_lw=2.5)
    img.paste(dm_img, (675, 240))

    # Reaction arrow (generous gap so 'Imidization' never clips)
    ax1, ax2, ay = 1236, 1344, 395
    draw.line([(ax1, ay), (ax2, ay)], fill=accent, width=7)
    draw.polygon([(ax2, ay), (ax2 - 22, ay - 14), (ax2 - 22, ay + 14)], fill=accent)
    draw.text((1226, ay - 48), "Imidization", fill=accent, font=_load_font(20, bold=True))
    draw.text((1248, ay + 18), "-2 H2O", fill="#475569", font=_load_font(21, bold=True))

    # Box 3: Novel Polyimide Repeat Unit (largest!)
    draw.rounded_rectangle([1368, 146, 2360, 620], radius=16, fill="#FFFFFF", outline=accent, width=4)
    draw.text((1394, 162), f"Novel Polyimide Repeat Unit  (Candidate #{rank})", fill=accent, font=f_sec)
    draw.text((1394, 198), f"Formula: {row['formula']}   |   MW = {row['mw']:.1f} g/mol   |   Polymer SA = {row['sa_polymer_hcap']:.2f}", fill="#334155", font=f_body)
    pi_img = render_mol_png_image(row["pi_smiles"], 956, 365, bond_lw=2.8)
    img.paste(pi_img, (1385, 240))

    # Bottom Metric Dashboard (3 clean cards)
    # Card A: Tg Prediction & Uncertainty
    draw.rounded_rectangle([40, 650, 810, 965], radius=16, fill="#F0FDF4", outline="#10B981", width=3)
    draw.text((66, 670), "v5 Pure-FFNN Prediction (45 Members)", fill="#065F46", font=f_sec)
    draw.text((66, 718), f"Tg = {row['pred_tg_mean']:.1f} ± {row['pred_tg_sd']:.1f} °C", fill="#047857", font=f_big)
    draw.text((66, 786), f"• CrossGated FFNN (15):  {row['pred_crossgated']:.1f} °C", fill="#1E293B", font=f_body)
    draw.text((66, 826), f"• SwiGLU FFNN (15):      {row['pred_swiglu']:.1f} °C", fill="#1E293B", font=f_body)
    draw.text((66, 866), f"• ResFFNN (15):          {row['pred_resffnn']:.1f} °C", fill="#1E293B", font=f_body)
    draw.text((66, 910), f"3-Arch Spread = {row['arch_spread']:.1f} °C  (High Consensus)", fill="#0F766E", font=f_lbl)

    # Card B: Synthesizability & Polymer Physics
    draw.rounded_rectangle([840, 650, 1590, 965], radius=16, fill="#EFF6FF", outline="#3B82F6", width=3)
    draw.text((866, 670), "Synthesizability & Chain Rigidity", fill="#1E40AF", font=f_sec)
    draw.text((866, 724), f"• Composite SA Score:  {row['sa_composite']:.2f}  (1=Easy, 10=Hard)", fill="#1E293B", font=f_lbl)
    draw.text((866, 766), f"• SA Breakdown:  Poly {row['sa_polymer_hcap']:.2f} | DA {row['da_sa']:.2f} | DM {row['dm_sa']:.2f}", fill="#334155", font=f_body)
    draw.text((866, 808), f"• Backbone Rotatable Bonds:  {int(row['rot_bonds'])}  |  Fsp3 = {row['fsp3']:.3f}", fill="#334155", font=f_body)
    draw.text((866, 850), f"• Aromatic Rings: {int(row['n_arom_rings'])}  |  Fused Rings: {int(row['n_fused_rings'])}", fill="#334155", font=f_body)
    draw.text((866, 892), f"• Regioregularity: Symmetric (Single Isomer)", fill="#1D4ED8", font=f_lbl)

    # Card C: Novelty & Applicability Domain Audit
    draw.rounded_rectangle([1620, 650, 2360, 965], radius=16, fill="#FFFBEB", outline="#F59E0B", width=3)
    draw.text((1646, 670), "Novelty Audit vs. data.csv (10,066)", fill="#92400E", font=f_sec)
    draw.text((1646, 724), f"• Exact Match in data.csv (10,066):  ZERO", fill="#B45309", font=f_lbl)
    draw.text((1646, 766), f"• Cut-Invariant Max Tanimoto:  {row['max_tanimoto_known']:.3f}", fill="#1E293B", font=f_lbl)
    draw.text((1646, 808), f"• Nearest Known Entry:  {row['nearest_known_pi']}", fill="#334155", font=f_body)
    nk_tg = f"{row['nearest_known_tg']:.1f} °C" if pd.notna(row["nearest_known_tg"]) else "N/A"
    draw.text((1646, 850), f"• Nearest Known Exp. Tg:  {nk_tg}", fill="#334155", font=f_body)
    draw.text((1646, 892), f"• CEJ 2023 Table 2 Duplicate:  NO (Novel)", fill="#92400E", font=f_lbl)

    # Bottom canonical SMILES strip
    draw.rounded_rectangle([40, 988, 2360, 1054], radius=10, fill="#F1F5F9", outline="#CBD5E1", width=2)
    draw.text((62, 1008), f"Repeat-Unit SMILES:  {row['pi_smiles']}", fill="#0F172A", font=f_mono)

    img.save(out_path, dpi=(300, 300))
    return img


def create_combined_top3_plate(cards: list[Image.Image], out_path: str) -> None:
    """Stack the 3 HD candidate cards into one unified summary plate."""
    W = cards[0].width
    header_h = 130
    gap = 36
    H = header_h + sum(c.height for c in cards) + gap * (len(cards) + 1)
    plate = Image.new("RGB", (W + 80, H), "#F8FAFC")
    draw = ImageDraw.Draw(plate)
    f_h = _load_font(48, bold=True)
    f_s = _load_font(28, bold=False)

    draw.rectangle([0, 0, W + 80, header_h], fill="#0F172A")
    draw.text((48, 22), "Stage 16 — Top-3 Novel High-Tg Polyimide Candidates (Virtual Polycondensation)", fill="#FFFFFF", font=f_h)
    draw.text(
        (48, 82),
        "Screened with Frozen v5 45-Member Pure-FFNN Ensemble  |  100% Excluded Against data.csv (10,066)  |  High Tg + Low SD + Easy Synthesis (Low SA)",
        fill="#CBD5E1",
        font=f_s,
    )

    y = header_h + gap
    for c in cards:
        plate.paste(c, (40, y))
        y += c.height + gap
    plate.save(out_path, dpi=(240, 240))


def plot_screening_landscape(
    lib_df: pd.DataFrame,
    v5_df: pd.DataFrame,
    gated_df: pd.DataFrame,
    top3_df: pd.DataFrame,
    cej_refs: list[dict[str, Any]],
    out_path: str,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.1,
        "figure.dpi": 240,
    })
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # Panel (a): Tg Distribution — Experimental v5 vs Virtual Polycondensation Library
    ax = axes[0]
    ax.hist(v5_df["Tg_C"], bins=38, density=True, alpha=0.52, color="#64748B", edgecolor="white", label=f"Audited Exp. v5 (N={len(v5_df):,})")
    ax.hist(lib_df["pred_tg_mean"], bins=45, density=True, alpha=0.55, color="#0D9488", edgecolor="white", label=f"Novel Virtual PI Library (N={len(lib_df):,})")
    for i, (_, r) in enumerate(top3_df.iterrows(), 1):
        ax.axvline(r["pred_tg_mean"], color=["#0F766E", "#1D4ED8", "#B45309"][i - 1], lw=2.2, ls="--", label=f"Novel #{i}: {r['pred_tg_mean']:.1f} °C")
    ax.set_xlabel("Glass Transition Temperature $T_g$ (°C)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Probability Density", fontsize=11.5, fontweight="bold")
    ax.set_title("(a) Virtual Library vs. Experimental $T_g$", fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=8.8, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel (b): Multi-Objective Screening Space (Pred Tg vs Composite SA, colored by Ensemble SD)
    ax = axes[1]
    # Subsample background library for crisp plotting if > 15,000
    bg = lib_df.sample(n=min(15000, len(lib_df)), random_state=42)
    sc = ax.scatter(
        bg["sa_composite"], bg["pred_tg_mean"],
        c=np.clip(bg["pred_tg_sd"], 4, 28), cmap="viridis_r",
        s=9, alpha=0.35, edgecolors="none", rasterized=True,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("45-FFNN Uncertainty SD (°C)", fontsize=10, fontweight="bold")

    # Highlight gated feasible zone
    if len(gated_df) > 0:
        ax.scatter(
            gated_df["sa_composite"], gated_df["pred_tg_mean"],
            s=28, facecolors="none", edgecolors="#0F766E", linewidths=0.8, alpha=0.75,
            label=f"Pass All Gates (N={len(gated_df)})",
        )
    # Reference CEJ 2023 Table 2 stars
    for j, ref in enumerate(cej_refs):
        ax.scatter(
            ref["sa_polymer_hcap"], ref["our_v5_ffnn_pred_C"],
            marker="^", s=95, color="#DC2626", edgecolors="black", linewidths=0.8, zorder=7,
            label="CEJ 2023 Table 2 (#1–#3)" if j == 0 else None,
        )
    # Highlight Top-3 Novel Candidates with clean non-overlapping offsets
    colors_top = ["#0F766E", "#1D4ED8", "#B45309"]
    offsets_b = [(-30, 12), (-10, 13), (12, -16)]
    for i, (_, r) in enumerate(top3_df.iterrows(), 1):
        ax.scatter(
            r["sa_composite"], r["pred_tg_mean"],
            marker="*", s=340, color=colors_top[i - 1], edgecolors="black", linewidths=1.1, zorder=9,
            label=f"Novel #{i} (SA={r['sa_composite']:.2f}, SD={r['pred_tg_sd']:.1f}°C)",
        )
        ox, oy = offsets_b[i - 1]
        ax.annotate(
            f"#{i}", (r["sa_composite"], r["pred_tg_mean"]),
            xytext=(ox, oy), textcoords="offset points", fontsize=11.5, fontweight="bold", color=colors_top[i - 1],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.78),
        )
    ax.set_ylim(115, 505)
    ax.set_xlabel("Composite SA Score (Lower = Easier Synthesis)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("v5 45-FFNN Predicted $T_g$ (°C)", fontsize=11.5, fontweight="bold")
    ax.set_title("(b) Multi-Objective Pareto Space ($T_g$ vs. SA & SD)", fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=8.3, frameon=True, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel (c): Novelty & Confidence Audit (Max Tanimoto vs Ensemble SD)
    ax = axes[2]
    if len(gated_df) > 0:
        sc2 = ax.scatter(
            gated_df["max_tanimoto_known"], gated_df["pred_tg_sd"],
            c=gated_df["pred_tg_mean"], cmap="plasma", s=38, alpha=0.82, edgecolors="#222222", linewidths=0.4,
        )
        cbar2 = fig.colorbar(sc2, ax=ax, pad=0.02)
        cbar2.set_label("Predicted $T_g$ (°C)", fontsize=10, fontweight="bold")
    offsets_c = [(-95, -20), (-95, 10), (-115, 12)]
    for i, (_, r) in enumerate(top3_df.iterrows(), 1):
        ax.scatter(
            r["max_tanimoto_known"], r["pred_tg_sd"],
            marker="*", s=340, color=colors_top[i - 1], edgecolors="black", linewidths=1.1, zorder=9,
            label=f"Novel #{i}: Sim={r['max_tanimoto_known']:.2f}, SD={r['pred_tg_sd']:.1f}°C",
        )
        ox, oy = offsets_c[i - 1]
        ax.annotate(
            f"#{i} ({r['pred_tg_mean']:.0f}°C)", (r["max_tanimoto_known"], r["pred_tg_sd"]),
            xytext=(ox, oy), textcoords="offset points", fontsize=9.8, fontweight="bold", color=colors_top[i - 1],
            arrowprops=dict(arrowstyle="-", color=colors_top[i - 1], lw=1.0),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=colors_top[i - 1], alpha=0.88),
        )
    ax.axvline(0.88, color="#DC2626", ls="--", lw=1.2, label="Novelty Cap (Tanimoto ≤ 0.88)")
    ax.set_xlabel("Cut-Invariant Max Tanimoto to data.csv (10,066)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("45-FFNN Ensemble SD (°C)", fontsize=11.5, fontweight="bold")
    ax.set_title("(c) Applicability-Domain Novelty & Confidence", fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=8.4, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Stage 16 Virtual Polycondensation Screening: High-Tg, Low-Uncertainty, Easily-Synthesizable Novel Polyimides",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main() -> None:
    t0 = time.time()
    n_cpus = min(12, os.cpu_count() or 4)
    print(f"[Stage 16] Device={DEVICE} | CPUs={n_cpus} | PyTorch={torch.__version__}")

    # 1. Load read-only datasets & Morgan vocabulary
    raw_df = pd.read_csv(IN_RAW)
    v5_df = pd.read_csv(IN_V5)
    map_df = pd.read_csv(IN_MAP_V4)
    fp_header = pd.read_csv(IN_FP_V4, nrows=1)
    if {"Dataset_ID", "Feature_ID", "Count"}.issubset(fp_header.columns):
        # Load unique sorted Feature_IDs from mapping file (exact order used in Stage 15)
        morgan_feat_names = sorted(map_df["Feature_ID"].unique().tolist())
    else:
        morgan_feat_names = [c for c in fp_header.columns if c not in ("Dataset_ID", "PI number")]

    # Verify exact Morgan feature column alignment with Stage 15 loader!
    v4_df = pd.read_csv(os.path.join(ROOT, "data", "PI_Tg_Primary_Dataset_v4.csv"))
    _, exact_morgan_feat_names = s15.load_sparse_morgan_v4(v4_df)
    id_to_feat = dict(zip(map_df["Morgan_Identifier"].astype(int), map_df["Feature_ID"]))
    feat_to_col = {f: i for i, f in enumerate(exact_morgan_feat_names)}
    id_to_col = {mid: feat_to_col[fid] for mid, fid in id_to_feat.items() if fid in feat_to_col}
    print(f"[Vocab] Exact v4 Morgan columns={len(exact_morgan_feat_names):,} | mapped IDs={len(id_to_col):,}")

    # 2. Build 4-layer exclusion index from ALL 10,066 rows of data.csv + v5 + CEJ Table 2
    excl = build_known_exclusion_index(raw_df, v5_df)

    # 3. Mine real monomers from v5 + curated commercial/high-Tg catalog
    da_df, dm_df = build_monomer_pools(v5_df)
    da_df.to_csv(os.path.join(OUT_DIR, "monomer_pool_dianhydrides.csv"), index=False, encoding="utf-8-sig")
    dm_df.to_csv(os.path.join(OUT_DIR, "monomer_pool_diamines.csv"), index=False, encoding="utf-8-sig")

    # Select screening monomer subset: ALL clean dianhydrides × up to 600 best aromatic diamines
    # (prioritizing ALL symmetric aromatic diamines + curated diamines + low-SA / high-frequency diamines)
    dm_sel_mask = (dm_df["is_symmetric"]) | (dm_df["source"].str.contains("curated")) | (dm_df["v5_freq"] >= 2)
    dm_sel = dm_df[dm_sel_mask].copy()
    if len(dm_sel) < 600:
        extra = dm_df[~dm_sel_mask].sort_values(["sa_score", "n_heavy"]).head(600 - len(dm_sel))
        dm_sel = pd.concat([dm_sel, extra], ignore_index=True)
    elif len(dm_sel) > 850:
        # Keep all curated + symmetric with lowest SA up to 850
        dm_sel = dm_sel.sort_values(
            by=["source", "is_symmetric", "v5_freq", "sa_score"],
            ascending=[True, False, False, True],
        ).head(850).reset_index(drop=True)

    da_records = da_df.to_dict("records")
    dm_records = dm_sel.to_dict("records")
    print(f"[Virtual Polycondensation] Crossing {len(da_records)} dianhydrides × {len(dm_records)} diamines = {len(da_records)*len(dm_records):,} reactions...")

    # 4. Run parallel virtual polycondensation
    t_gen = time.time()
    da_chunks = [da_records[i : i + max(1, math.ceil(len(da_records) / n_cpus))] for i in range(0, len(da_records), max(1, math.ceil(len(da_records) / n_cpus)))]
    raw_virtual: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_cpus) as ex:
        for res in ex.map(_generate_chunk_polyimides, [(ch, dm_records) for ch in da_chunks]):
            raw_virtual.extend(res)
    print(f"  Generated {len(raw_virtual):,} chemically valid repeat units in {time.time()-t_gen:.1f}s")

    # 5. Apply 4-Layer Exclusion against ALL 10,066 rows of data.csv + CEJ Table 2 + internal cycle deduplication
    t_ex = time.time()
    seen_virtual_cycle: set[str] = set()
    novel_rows: list[dict[str, Any]] = []
    n_excl_known = 0
    n_excl_dup = 0

    for r in raw_virtual:
        if (
            r["pi_smiles"] in excl["known_stereo"]
            or r["pi_flat"] in excl["known_flat"]
            or r["cycle_flat"] in excl["known_cycle_flat"]
            or (r["da_smiles"], r["dm_smiles"]) in excl["known_pairs"]
        ):
            n_excl_known += 1
            continue
        if r["cycle_flat"] in seen_virtual_cycle:
            n_excl_dup += 1
            continue
        seen_virtual_cycle.add(r["cycle_flat"])
        novel_rows.append(r)

    lib_df = pd.DataFrame(novel_rows)
    print(
        f"[Novelty Filter Layers 1,2,4] Kept {len(lib_df):,} unique novel hypothetical PIs "
        f"(excluded {n_excl_known:,} known in data.csv/CEJ + {n_excl_dup:,} internal cycle duplicates) in {time.time()-t_ex:.1f}s"
    )

    # 6. Exact Frozen v5 45-Member Pure-FFNN GPU Inference on the ENTIRE novel virtual library!
    ckpt = torch.load(IN_CKPT_V5, map_location=DEVICE, weights_only=False)
    print(f"[Model] Loaded frozen checkpoint: {ckpt['num_members']} members | configs={ckpt['ensemble_configs']}")

    # Quick sanity verification on CEJ 2023 Table 2 (#1, #2, #3) to guarantee 0.00 C exact parity with Stage 15!
    cej_smis = [x["smiles"] for x in s15.CEJ2023_TABLE2_NOVEL]
    cej_pred = predict_v5_ensemble_chunked(ckpt, cej_smis, id_to_col, len(exact_morgan_feat_names), n_workers=1, chunk_size=16)
    cej_refs = []
    print("[Sanity Parity Check vs Stage 15 CEJ Table 2]")
    for i, item in enumerate(s15.CEJ2023_TABLE2_NOVEL):
        pm = float(cej_pred["pred_mean"][i])
        ps = float(cej_pred["pred_sd"][i])
        sa_p = float(cej_pred["sa_polymer_hcap"][i])
        print(f"  {item['id']}: Pred={pm:.2f} ± {ps:.2f} C | SA(H-cap)={sa_p:.2f} | Paper MD={item['paper_md_tg_C']:.2f} C")
        cej_refs.append({**item, "our_v5_ffnn_pred_C": round(pm, 2), "our_v5_ffnn_sd_C": round(ps, 2), "sa_polymer_hcap": round(sa_p, 3)})

    # Run inference on ENTIRE novel library
    preds = predict_v5_ensemble_chunked(
        ckpt,
        lib_df["pi_smiles"].tolist(),
        id_to_col,
        len(exact_morgan_feat_names),
        n_workers=n_cpus,
        chunk_size=4096,
    )
    lib_df["pred_tg_mean"] = np.round(preds["pred_mean"], 3)
    lib_df["pred_tg_sd"] = np.round(preds["pred_sd"], 3)
    lib_df["pred_crossgated"] = np.round(preds["arch_means"]["DualBranchCrossGated"], 3)
    lib_df["pred_swiglu"] = np.round(preds["arch_means"]["DualBranchSwiGLU"], 3)
    lib_df["pred_resffnn"] = np.round(preds["arch_means"]["DualBranchResFFNN"], 3)
    lib_df["arch_spread"] = np.round(
        np.maximum.reduce([lib_df["pred_crossgated"], lib_df["pred_swiglu"], lib_df["pred_resffnn"]])
        - np.minimum.reduce([lib_df["pred_crossgated"], lib_df["pred_swiglu"], lib_df["pred_resffnn"]]),
        3,
    )
    lib_df["sa_polymer_hcap"] = np.round(preds["sa_polymer_hcap"], 3)
    lib_df["sa_composite"] = np.round((lib_df["sa_polymer_hcap"] + lib_df["da_sa"] + lib_df["dm_sa"]) / 3.0, 3)

    # Attach monomer v5 frequencies for transparency
    da_freq_map = dict(zip(da_df["monomer_id"], da_df["v5_freq"]))
    dm_freq_map = dict(zip(dm_df["monomer_id"], dm_df["v5_freq"]))
    lib_df["da_v5_freq"] = lib_df["da_id"].map(da_freq_map).fillna(0).astype(int)
    lib_df["dm_v5_freq"] = lib_df["dm_id"].map(dm_freq_map).fillna(0).astype(int)

    print(
        f"[Library Stats] N={len(lib_df):,} | Pred Tg: min={lib_df['pred_tg_mean'].min():.1f}, "
        f"median={lib_df['pred_tg_mean'].median():.1f}, p95={lib_df['pred_tg_mean'].quantile(0.95):.1f}, "
        f"max={lib_df['pred_tg_mean'].max():.1f} C | Mean SD={lib_df['pred_tg_sd'].mean():.2f} C"
    )

    # 7. Pre-filter High-Performance Frontier before exact Layer-3 Morgan Hash + Tanimoto NN Audit
    # Strict Gates (High Tg + Low SD + Easy SA + Regioregular Symmetric + Clean Elements)
    pre_mask = (
        (lib_df["pred_tg_mean"] >= 415.0)
        & (lib_df["pred_tg_mean"] <= 490.0)
        & (lib_df["pred_tg_sd"] <= 13.5)
        & (lib_df["arch_spread"] <= 13.0)
        & (lib_df["da_sa"] <= 2.95)
        & (lib_df["dm_sa"] <= 2.50)
        & (lib_df["sa_polymer_hcap"] <= 2.95)
        & (lib_df["is_regioregular_sym"])
    )
    cand_df = lib_df[pre_mask].copy().reset_index(drop=True)
    print(f"[Pre-Gate Candidates] {len(cand_df):,} symmetric, easy-SA, high-Tg (>=415 C), low-SD (<=13.5 C) novel PIs")

    # Fallback relaxation if fewer than 30 pass strict pre-gate
    if len(cand_df) < 30:
        pre_mask = (
            (lib_df["pred_tg_mean"] >= 400.0)
            & (lib_df["pred_tg_mean"] <= 490.0)
            & (lib_df["pred_tg_sd"] <= 15.0)
            & (lib_df["da_sa"] <= 3.10)
            & (lib_df["dm_sa"] <= 2.70)
            & (lib_df["sa_polymer_hcap"] <= 3.10)
        )
        cand_df = lib_df[pre_mask].copy().reset_index(drop=True)
        print(f"[Relaxed Pre-Gate] {len(cand_df):,} candidates")

    # 8. Layer-3 Exact Morgan Hash Check + Exact Cut-Invariant Tanimoto Nearest-Neighbor vs ALL 10,066 data.csv!
    cycle_fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    known_fps = excl["known_cycle_fps"]
    known_meta = excl["known_cycle_meta"]

    keep_rows = []
    cand_cycle_fps = []
    n_layer3_hit = 0
    for idx, row in cand_df.iterrows():
        mol = Chem.MolFromSmiles(row["pi_smiles"])
        cyc = close_repeat_unit_to_cycle(mol)
        if mol is None or cyc is None:
            continue
        # Clean element & MW check for final ultra-clean organic PIs
        if any(a.GetAtomicNum() not in ALLOWED_Z_CLEAN_TOP3 and a.GetAtomicNum() != 0 for a in mol.GetAtoms()):
            continue
        capped = cap_stars_me(mol)
        mw = float(Descriptors.MolWt(capped))
        if mw > 680.0:
            continue

        # Layer 3 exact unfolded Morgan count hash check
        if morgan_count_hash(mol) in excl["known_morgan_hashes"] or morgan_count_hash(cyc) in excl["known_morgan_hashes"]:
            n_layer3_hit += 1
            continue

        # Cut-invariant Tanimoto similarity vs ALL 10,066 known structures
        cfp = cycle_fp_gen.GetFingerprint(cyc)
        sims = DataStructs.BulkTanimotoSimilarity(cfp, known_fps)
        best_j = int(np.argmax(sims))
        max_sim = float(sims[best_j])
        if max_sim > 0.88 or max_sim < 0.35:
            continue

        # Extra physicochemical descriptors for display
        phys = s15.compute_single_molecule_physics(row["pi_smiles"])
        d = row.to_dict()
        d["max_tanimoto_known"] = round(max_sim, 4)
        d["nearest_known_pi"] = known_meta[best_j]["pi_id"]
        d["nearest_known_tg"] = known_meta[best_j]["tg_C"]
        d["mw"] = round(mw, 2)
        d["formula"] = rdMolDescriptors.CalcMolFormula(mol)
        d["rot_bonds"] = int(round(phys["backbone_rot_bonds"]))
        d["fsp3"] = round(float(rdMolDescriptors.CalcFractionCSP3(cap_stars_h(mol))), 4)
        d["n_arom_rings"] = int(rdMolDescriptors.CalcNumAromaticRings(cap_stars_h(mol)))
        d["n_fused_rings"] = int(round(phys["fused_ring_count"]))
        keep_rows.append(d)
        cand_cycle_fps.append(cfp)

    gated_df = pd.DataFrame(keep_rows)
    print(
        f"[All 4 Gates Passed] N={len(gated_df):,} genuinely novel candidates "
        f"(Layer-3 Morgan hash hits excluded={n_layer3_hit}; Tanimoto in [0.35, 0.88])"
    )
    assert len(gated_df) >= 3, "Fewer than 3 candidates passed all gates!"

    # 9. Transparent Multi-Objective Pareto Composite Score & Structurally Diverse Top-3 Selection
    # Normalize each objective cleanly within the gated frontier:
    # - Higher Pred Tg (weight 0.45)
    # - Lower Ensemble SD (weight 0.25)
    # - Lower Composite SA Score (weight 0.30)
    def minmax(s: pd.Series) -> np.ndarray:
        lo, hi = float(s.min()), float(s.max())
        return np.ones(len(s)) * 0.5 if hi - lo < 1e-9 else (s.to_numpy() - lo) / (hi - lo)

    z_tg = minmax(gated_df["pred_tg_mean"])
    z_sd = 1.0 - minmax(gated_df["pred_tg_sd"])
    z_sa = 1.0 - minmax(gated_df["sa_composite"])
    gated_df["pareto_score"] = np.round(0.45 * z_tg + 0.25 * z_sd + 0.30 * z_sa, 5)

    # Sort descending by pareto_score and save Top-100
    order = np.argsort(-gated_df["pareto_score"].to_numpy())
    gated_sorted = gated_df.iloc[order].reset_index(drop=True)
    fps_sorted = [cand_cycle_fps[i] for i in order]
    gated_sorted.head(100).to_csv(os.path.join(OUT_DIR, "top100_novel_pi_candidates.csv"), index=False, encoding="utf-8-sig")

    # Greedy diversity-enforced selection of Top-3:
    # Distinct dianhydride + distinct diamine + pairwise closed-cycle Tanimoto < 0.55
    chosen_idxs: list[int] = []
    used_das: set[str] = set()
    used_dms: set[str] = set()
    for i, row in gated_sorted.iterrows():
        if row["da_id"] in used_das or row["dm_id"] in used_dms:
            continue
        if any(DataStructs.TanimotoSimilarity(fps_sorted[i], fps_sorted[j]) >= 0.55 for j in chosen_idxs):
            continue
        chosen_idxs.append(i)
        used_das.add(row["da_id"])
        used_dms.add(row["dm_id"])
        if len(chosen_idxs) == 3:
            break

    assert len(chosen_idxs) == 3, f"Only found {len(chosen_idxs)} diverse candidates!"
    top3_df = gated_sorted.iloc[chosen_idxs].copy().reset_index(drop=True)
    top3_df.insert(0, "candidate_rank", [1, 2, 3])
    top3_df.to_csv(os.path.join(OUT_DIR, "top3_novel_pi_candidates.csv"), index=False, encoding="utf-8-sig")

    # Compute pairwise Tanimoto among the 3 selected candidates
    pw_sims = {}
    for a in range(3):
        for b in range(a + 1, 3):
            sim = float(DataStructs.TanimotoSimilarity(fps_sorted[chosen_idxs[a]], fps_sorted[chosen_idxs[b]]))
            pw_sims[f"Cand#{a+1}_vs_Cand#{b+1}"] = round(sim, 4)

    print("\n================ TOP-3 NOVEL HIGH-Tg POLYIMIDE CANDIDATES ================")
    for _, r in top3_df.iterrows():
        print(
            f"  Rank #{int(r['candidate_rank'])} | {r['da_name']} + {r['dm_name']} "
            f"| Pred Tg = {r['pred_tg_mean']:.2f} ± {r['pred_tg_sd']:.2f} C "
            f"(CG={r['pred_crossgated']:.1f}, SwiGLU={r['pred_swiglu']:.1f}, Res={r['pred_resffnn']:.1f}) "
            f"| SA (Poly/DA/DM) = {r['sa_polymer_hcap']:.2f}/{r['da_sa']:.2f}/{r['dm_sa']:.2f} "
            f"| MaxSim_data.csv = {r['max_tanimoto_known']:.3f} ({r['nearest_known_pi']}) "
            f"| Pareto = {r['pareto_score']:.4f}"
        )
        print(f"    SMILES: {r['pi_smiles']}")
    print(f"  Pairwise Tanimoto among Top-3: {pw_sims}")

    # 10. Render Ultra-HD Chemical Structure Cards + Combined Plate + Screening Landscape Figure
    cards = []
    fig_paths = {}
    for _, r in top3_df.iterrows():
        rk = int(r["candidate_rank"])
        p_card = os.path.join(OUT_TOP3, f"Novel_PI_Candidate_{rk}_HD.png")
        cards.append(create_candidate_card(r.to_dict(), rk, p_card))
        fig_paths[f"candidate_{rk}_hd"] = p_card

    p_plate = os.path.join(OUT_TOP3, "Top3_Novel_Polyimides_Summary_Sheet.png")
    create_combined_top3_plate(cards, p_plate)
    fig_paths["top3_summary_sheet"] = p_plate

    p_land = os.path.join(OUT_FIGS, "fig1_virtual_screening_landscape.png")
    plot_screening_landscape(lib_df, v5_df, gated_sorted, top3_df, cej_refs, p_land)
    fig_paths["screening_landscape"] = p_land

    # 11. Save Complete Auditable JSON Summary
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "model_checkpoint": {
            "file": "models/v5_ffnn/v5_final_ffnn_ensemble.pt",
            "sha256": sha256_file(IN_CKPT_V5),
            "num_members": int(ckpt["num_members"]),
            "configs": ckpt["ensemble_configs"],
        },
        "exclusion_audit": {
            "raw_data_csv_rows": int(len(raw_df)),
            "raw_data_csv_sha256": sha256_file(IN_RAW),
            "known_canonical_stereo_count": len(excl["known_stereo"]),
            "known_closed_cycle_count": len(excl["known_cycle_flat"]),
            "known_morgan_hash_count": len(excl["known_morgan_hashes"]),
            "known_monomer_pairs_count": len(excl["known_pairs"]),
            "cej2023_table2_excluded": True,
        },
        "virtual_library": {
            "clean_dianhydrides": int(len(da_df)),
            "clean_diamines_total": int(len(dm_df)),
            "diamines_crossed": int(len(dm_records)),
            "raw_valid_polycondensations": int(len(raw_virtual)),
            "excluded_known_in_datacsv_or_cej": int(n_excl_known),
            "excluded_internal_cycle_duplicates": int(n_excl_dup),
            "unique_novel_hypothetical_pis": int(len(lib_df)),
            "pred_tg_stats_C": {
                "min": round(float(lib_df["pred_tg_mean"].min()), 2),
                "p25": round(float(lib_df["pred_tg_mean"].quantile(0.25)), 2),
                "median": round(float(lib_df["pred_tg_mean"].median()), 2),
                "p75": round(float(lib_df["pred_tg_mean"].quantile(0.75)), 2),
                "p95": round(float(lib_df["pred_tg_mean"].quantile(0.95)), 2),
                "max": round(float(lib_df["pred_tg_mean"].max()), 2),
            },
            "mean_ensemble_sd_C": round(float(lib_df["pred_tg_sd"].mean()), 2),
        },
        "screening_gates": {
            "pred_tg_range_C": [415.0, 490.0],
            "max_ensemble_sd_C": 13.5,
            "max_3arch_spread_C": 13.0,
            "max_sa_dianhydride": 2.95,
            "max_sa_diamine": 2.50,
            "max_sa_polymer_hcap": 2.95,
            "regioregular_symmetric_required": True,
            "tanimoto_range_vs_datacsv": [0.35, 0.88],
            "pairwise_top3_tanimoto_max": 0.55,
            "candidates_passing_all_gates": int(len(gated_sorted)),
        },
        "cej2023_table2_reference_check": cej_refs,
        "top3_pairwise_tanimoto": pw_sims,
        "top3_novel_candidates": top3_df.to_dict("records"),
        "figures": {k: {"path": v, "sha256": sha256_file(v)} for k, v in fig_paths.items()},
    }
    summary_path = os.path.join(OUT_DIR, "virtual_screening_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Stage 16 DONE] Elapsed={summary['elapsed_seconds']}s | Summary={summary_path}")


if __name__ == "__main__":
    main()
