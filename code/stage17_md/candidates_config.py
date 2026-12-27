#!/usr/bin/env python3
"""Shared configuration for Stage 17 All-Atom LAMMPS MD Validation (GAFF2 + AM1-BCC)."""
from __future__ import annotations

import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WS_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
STAGE17_ROOT = os.path.join(WS_ROOT, "Stage17_MD_Validation")

# Configure the executable and tool directory, or use the active environment.
LMP_GPU_BIN = os.environ.get("LMP_GPU_BIN", "lmp")
MD_TOOLS_BIN = os.environ.get("MD_TOOLS_BIN", "")
ANTECHAMBER_BIN = os.path.join(MD_TOOLS_BIN, "antechamber")
PARMCHK2_BIN = os.path.join(MD_TOOLS_BIN, "parmchk2")
TLEAP_BIN = os.path.join(MD_TOOLS_BIN, "tleap")
PACKMOL_BIN = os.path.join(MD_TOOLS_BIN, "packmol")

# Top-3 Novel High-Tg Polyimide Candidates discovered in Stage 16
CANDIDATES = {
    "Novel_PI_1": {
        "rank": 1,
        "short_name": "2,3,6,7-NTDA + 4,4'''-Diamino-p-quaterphenyl",
        "da_name": "2,3,6,7-NTDA",
        "dm_name": "4,4'''-Diamino-p-quaterphenyl",
        "repeat_smiles": "*c1ccc(-c2ccc(-c3ccc(-c4ccc(-n5c(=O)c6cc7cc8c(=O)n(*)c(=O)c8cc7cc6c5=O)cc4)cc3)cc2)cc1",
        "ml_pred_tg_C": 463.29,
        "ml_pred_sd_C": 6.49,
        "sa_composite": 2.001,
        "dp": 12,         # 64 atoms/unit * 12 + 2 = 770 atoms/chain (MW ~ 7,185 amu, Fox-Loshaek saturated & rod-packable)
        "n_chains": 26,   # 20,020 atoms total (~65 A box, matching CEJ 2023 & Novel_PI_2)
    },
    "Novel_PI_2": {
        "rank": 2,
        "short_name": "1,2,5,6-NTDA + 2,7-DAN",
        "da_name": "1,2,5,6-NTDA",
        "dm_name": "2,7-DAN",
        "repeat_smiles": "*c1ccc2ccc(-n3c(=O)c4ccc5c(ccc6c(=O)n(*)c(=O)c65)c4c3=O)cc2c1",
        "ml_pred_tg_C": 474.36,
        "ml_pred_sd_C": 6.79,
        "sa_composite": 2.277,
        "dp": 20,         # 40 atoms/unit * 20 = 802 atoms/chain (MW ~ 7,809 amu, Fox-Loshaek saturated)
        "n_chains": 25,   # 20,050 atoms total (~63 A box, matching CEJ 2023)
    },
    "Novel_PI_3": {
        "rank": 3,
        "short_name": "Fluorenone_DA + 4,4''-Diamino-p-terphenyl",
        "da_name": "Fluorenone_DA",
        "dm_name": "4,4''-Diamino-p-terphenyl",
        "repeat_smiles": "*c1ccc(-c2ccc(-c3ccc(-n4c(=O)c5cc6c(=O)c7cc8c(=O)n(*)c(=O)c8cc7c6cc5c4=O)cc3)cc2)cc1",
        "ml_pred_tg_C": 453.42,
        "ml_pred_sd_C": 8.98,
        "sa_composite": 2.112,
        "dp": 13,         # 58 atoms/unit * 13 + 2 = 756 atoms/chain (MW ~ 7,081 amu, Fox-Loshaek saturated)
        "n_chains": 27,   # 20,412 atoms total (~65 A box, matching CEJ 2023 & Novel_PI_1/2)
    },
}


def get_candidate_dir(cand_key: str) -> str:
    d = os.path.join(STAGE17_ROOT, cand_key)
    os.makedirs(d, exist_ok=True)
    return d
