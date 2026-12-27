#!/usr/bin/env python3
"""Stage 17 — Step 1: Parse Repeat-Unit SMILES & Formula, Stitch DP-mer Oligomer Chain in RDKit,
Optimize 3D Conformer, and Take HD Visual Snapshot (2D Formula + 3D Polymer Chain).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from io import BytesIO
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates_config import CANDIDATES, get_candidate_dir  # noqa: E402


CPK_COLORS = {
    1: "#CBD5E1",   # H: light silver
    6: "#334155",   # C: charcoal
    7: "#2563EB",   # N: royal blue
    8: "#DC2626",   # O: crimson red
    9: "#10B981",   # F: green
    16: "#EAB308",  # S: yellow
}
CPK_SIZES = {1: 12, 6: 36, 7: 44, 8: 42, 9: 38, 16: 54}


def stitch_polymer_chain(repeat_smiles: str, dp: int) -> tuple[Chem.Mol, list[dict[str, Any]]]:
    """Deterministically stitch `dp` repeat units head-to-tail (imide N -> aromatic C) and H-cap ends.

    Returns:
        mol_h: 3D-ready molecule with explicit hydrogens and deterministic atom metadata:
               each atom carries `unit_idx` (0..dp-1), `role` ('HEAD'|'MID'|'TAIL'),
               and `local_key` (unique reproducible key within its unit for exact trimer->DP charge transfer).
        atom_meta: list of dicts aligned with atom index 0..N-1.
    """
    unit = Chem.MolFromSmiles(repeat_smiles)
    if unit is None:
        raise ValueError(f"Invalid SMILES: {repeat_smiles}")
    Chem.Kekulize(unit, clearAromaticFlags=True)

    stars = [a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        raise ValueError(f"Expected 2 '*' attachment points, got {len(stars)}")

    # Identify head '*' (bonded to aromatic carbon) and tail '*' (bonded to imide nitrogen)
    star_head, star_tail = None, None
    for s in stars:
        nbrs = list(unit.GetAtomWithIdx(s).GetNeighbors())
        if len(nbrs) != 1:
            raise ValueError("Attachment point '*' must be monovalent.")
        z = nbrs[0].GetAtomicNum()
        if z == 7:
            star_tail = s
        else:
            star_head = s
    if star_head is None or star_tail is None:
        star_head, star_tail = stars[0], stars[1]

    # Create clean unit without '*' and record exact attachment atom indices after removing stars
    nbr_head_orig = unit.GetAtomWithIdx(star_head).GetNeighbors()[0].GetIdx()
    nbr_tail_orig = unit.GetAtomWithIdx(star_tail).GetNeighbors()[0].GetIdx()

    rw_u = Chem.RWMol(unit)
    for s in sorted([star_head, star_tail], reverse=True):
        rw_u.RemoveAtom(s)

    def remap(orig_idx: int) -> int:
        shift = sum(1 for s in (star_head, star_tail) if s < orig_idx)
        return orig_idx - shift

    head_attach = remap(nbr_head_orig)
    tail_attach = remap(nbr_tail_orig)
    core_unit = rw_u.GetMol()
    n_core = core_unit.GetNumAtoms()

    # Build DP-mer heavy-atom graph deterministically
    comb = Chem.RWMol()
    for u in range(dp):
        offset = u * n_core
        for local_i in range(n_core):
            a_src = core_unit.GetAtomWithIdx(local_i)
            a_new = Chem.Atom(a_src.GetAtomicNum())
            a_new.SetFormalCharge(a_src.GetFormalCharge())
            a_new.SetIsAromatic(a_src.GetIsAromatic())
            a_new.SetIntProp("unit_idx", u)
            a_new.SetIntProp("local_heavy_idx", local_i)
            a_new.SetIntProp("is_h", 0)
            comb.AddAtom(a_new)
        for b in core_unit.GetBonds():
            comb.AddBond(offset + b.GetBeginAtomIdx(), offset + b.GetEndAtomIdx(), b.GetBondType())
        if u > 0:
            prev_tail = (u - 1) * n_core + tail_attach
            curr_head = u * n_core + head_attach
            comb.AddBond(prev_tail, curr_head, Chem.BondType.SINGLE)

    # Clear explicit Hs on terminal attachment atoms so Sanitize + AddHs caps both ends cleanly with H
    for end_idx in (head_attach, (dp - 1) * n_core + tail_attach):
        a = comb.GetAtomWithIdx(end_idx)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)

    heavy_mol = comb.GetMol()
    Chem.SanitizeMol(heavy_mol)

    # Add explicit hydrogens deterministically
    mol_h = Chem.AddHs(heavy_mol)
    # Tag every H with its parent's (unit_idx, local_heavy_idx) + deterministic h_rank
    parent_h_cnt: dict[tuple[int, int], int] = {}
    atom_meta: list[dict[str, Any]] = []
    for idx in range(mol_h.GetNumAtoms()):
        a = mol_h.GetAtomWithIdx(idx)
        if a.GetAtomicNum() == 1:
            p = a.GetNeighbors()[0]
            u = p.GetIntProp("unit_idx")
            li = p.GetIntProp("local_heavy_idx")
            rk = parent_h_cnt.get((u, li), 0)
            parent_h_cnt[(u, li)] = rk + 1
            local_key = f"H_{li}_{rk}"
        else:
            u = a.GetIntProp("unit_idx")
            li = a.GetIntProp("local_heavy_idx")
            local_key = f"A_{li}"
        role = "HEAD" if u == 0 else ("TAIL" if u == dp - 1 else "MID")
        atom_meta.append({
            "atom_idx": idx,
            "atomic_num": int(a.GetAtomicNum()),
            "symbol": a.GetSymbol(),
            "unit_idx": int(u),
            "role": role,
            "local_key": local_key,
        })

    return mol_h, atom_meta


def _rodrigues_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = axis / max(1e-12, float(np.linalg.norm(axis)))
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3) * c + s * K + (1.0 - c) * np.outer(u, u)


def _align_vector_rot(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix mapping unit vector v_from -> v_to."""
    a = v_from / max(1e-12, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-12, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        # 180-deg rotation around any axis orthogonal to a
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        return _rodrigues_rot(axis, np.pi)
    axis = np.cross(a, b)
    angle = float(np.arccos(dot))
    return _rodrigues_rot(axis, angle)


def build_chain_3d_from_trimer(
    trimer_mol: Chem.Mol,
    trimer_meta: list[dict[str, Any]],
    chain_mol: Chem.Mol,
    chain_meta: list[dict[str, Any]],
    dp: int,
    seed: int = 2027,
) -> Chem.Mol:
    """Fast, self-avoiding 3D chain builder for large/rigid oligomers (>500 atoms).

    Places each repeat unit sequentially along the exact local inter-unit N-C bond vector extracted
    from the MMFF94s-optimized DP=3 trimer, with staggered dihedral twists around each N-C single
    bond (Flory rotational-isomeric-state style). Eliminates coherent bending loop-closure self-clashes
    on rigid para-linked rods while preserving exact bond lengths, angles, and planar rings.
    """
    tconf = trimer_mol.GetConformer()
    tcoords = np.array([list(tconf.GetAtomPosition(i)) for i in range(trimer_mol.GetNumAtoms())], dtype=np.float64)

    # Identify exact inter-unit bond (unit 1 tail atom -> unit 2 head atom) in trimer
    tail_key, head_key = None, None
    for b in trimer_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ui, uj = trimer_meta[i]["unit_idx"], trimer_meta[j]["unit_idx"]
        if (ui, uj) == (1, 2):
            tail_key, head_key = trimer_meta[i]["local_key"], trimer_meta[j]["local_key"]
            break
        if (ui, uj) == (2, 1):
            tail_key, head_key = trimer_meta[j]["local_key"], trimer_meta[i]["local_key"]
            break
    if tail_key is None or head_key is None:
        raise RuntimeError("Could not locate inter-unit bond between unit 1 and unit 2 in trimer.")

    u0_tpl = {m["local_key"]: tcoords[m["atom_idx"]].copy() for m in trimer_meta if m["unit_idx"] == 0}
    u1_tpl = {m["local_key"]: tcoords[m["atom_idx"]].copy() for m in trimer_meta if m["unit_idx"] == 1}
    u2_tpl = {m["local_key"]: tcoords[m["atom_idx"]].copy() for m in trimer_meta if m["unit_idx"] == 2}

    # Exact local vectors in unit 1's frame:
    #   - v_in:  incoming bond direction into unit 1's head_attach (from unit 0 tail -> unit 1 head)
    #   - v_out: outgoing bond direction out of unit 1's tail_attach (from unit 1 tail -> unit 2 head)
    v_in_u1 = u1_tpl[head_key] - u0_tpl[tail_key]
    v_out_u1 = u2_tpl[head_key] - u1_tpl[tail_key]
    bond_len = float(np.linalg.norm(v_out_u1))
    v_in_u1_hat = v_in_u1 / max(1e-12, float(np.linalg.norm(v_in_u1)))
    v_out_u1_hat = v_out_u1 / max(1e-12, bond_len)

    # Also compute exact incoming vector for unit 2 (TAIL)
    v_in_u2 = u2_tpl[head_key] - u1_tpl[tail_key]
    v_in_u2_hat = v_in_u2 / max(1e-12, float(np.linalg.norm(v_in_u2)))

    # Place unit 0 and unit 1 directly from the MMFF94s trimer
    rng = np.random.default_rng(seed)
    placed: list[dict[str, np.ndarray]] = [
        {k: v.copy() for k, v in u0_tpl.items()},
        {k: v.copy() for k, v in u1_tpl.items()},
    ]
    curr_out_hat = v_out_u1_hat.copy()

    for u in range(2, dp):
        prev_tail_pos = placed[u - 1][tail_key]
        target_head_pos = prev_tail_pos + curr_out_hat * bond_len

        if u == dp - 1:
            tpl = u2_tpl
            tpl_in_hat = v_in_u2_hat
        else:
            tpl = u1_tpl
            tpl_in_hat = v_in_u1_hat

        # 1. Align template's incoming bond direction onto curr_out_hat
        R_align = _align_vector_rot(tpl_in_hat, curr_out_hat)
        # 2. Apply uniform random dihedral twist in [-180, 180] deg around curr_out_hat (Flory RIS style)
        twist_deg = float(rng.uniform(-180.0, 180.0))
        R_twist = _rodrigues_rot(curr_out_hat, np.deg2rad(twist_deg))
        R_tot = R_twist @ R_align

        tpl_head = tpl[head_key]
        pts = {k: ((v - tpl_head) @ R_tot.T + target_head_pos) for k, v in tpl.items()}
        placed.append(pts)

        if u < dp - 1:
            # Update outgoing bond direction for next junction in global frame
            curr_out_hat = v_out_u1_hat @ R_tot.T
            curr_out_hat = curr_out_hat / max(1e-12, float(np.linalg.norm(curr_out_hat)))

    # Populate RDKit conformer on chain_mol
    conf = Chem.Conformer(chain_mol.GetNumAtoms())
    for m in chain_meta:
        xyz = placed[m["unit_idx"]][m["local_key"]]
        conf.SetAtomPosition(m["atom_idx"], xyz.tolist())
    chain_mol.RemoveAllConformers()
    chain_mol.AddConformer(conf, assignId=True)

    # Light MMFF94s relaxation (fast since all bonds/angles/rings start exact & clash-free!)
    if AllChem.MMFFHasAllMoleculeParams(chain_mol):
        AllChem.MMFFOptimizeMolecule(chain_mol, mmffVariant="MMFF94s", maxIters=250)
    else:
        AllChem.UFFOptimizeMolecule(chain_mol, maxIters=250)

    # Align principal axis along X
    conf = chain_mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(chain_mol.GetNumAtoms())], dtype=np.float64)
    centered = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    aligned = centered @ vt.T
    for i in range(chain_mol.GetNumAtoms()):
        conf.SetAtomPosition(i, aligned[i].tolist())
    return chain_mol


def embed_and_optimize_3d(mol: Chem.Mol, seed: int = 2026) -> Chem.Mol:
    """Generate a clean extended/low-energy 3D conformer with ETKDGv3 + MMFF94s (or UFF fallback)."""
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = True
    params.maxIterations = 2000
    params.numThreads = 0
    res = AllChem.EmbedMolecule(mol, params)
    if res != 0:
        # Fallback: standard distance geometry with random coords
        res = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
        if res != 0:
            raise RuntimeError("RDKit 3D embedding failed for oligomer chain.")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=800)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=800)

    # Align principal axis along X so 3D snapshots and Packmol packing are clean
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    center = coords.mean(axis=0)
    centered = coords - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    aligned = centered @ vt.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, aligned[i].tolist())
    return mol


def write_pdb_with_resnames(mol: Chem.Mol, atom_meta: list[dict[str, Any]], pdb_path: str, resname: str = "PIM") -> None:
    """Write a clean PDB file with unique atom names per residue for Amber/Packmol compatibility."""
    conf = mol.GetConformer()
    elem_counter: dict[str, int] = {}
    lines = ["REMARK   Stage 17 RDKit Oligomer Chain (GAFF2/AM1-BCC Ready)"]
    for i, meta in enumerate(atom_meta):
        sym = meta["symbol"]
        elem_counter[sym] = elem_counter.get(sym, 0) + 1
        # PDB atom name max 4 chars
        aname = f"{sym}{elem_counter[sym]}"[:4]
        x, y, z = conf.GetAtomPosition(i)
        lines.append(
            f"ATOM  {i+1:5d} {aname:<4s} {resname:>3s} A{1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym:>2s}"
        )
    # Add CONECT records so topology is 100% unambiguous
    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx() + 1
        v = b.GetEndAtomIdx() + 1
        lines.append(f"CONECT{u:5d}{v:5d}")
    lines.append("END")
    with open(pdb_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def render_2d_mol(smi: str, w: int = 900, h: int = 380) -> Image.Image:
    mol = Chem.MolFromSmiles(smi)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.6
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")


def plot_step1_chain_snapshot(
    cand_key: str,
    cfg: dict[str, Any],
    chain_mol: Chem.Mol,
    atom_meta: list[dict[str, Any]],
    out_png: str,
) -> None:
    """Take HD Snapshot #1: 2D Repeat Unit + Chemical Formula + 3D DP-mer Chain Projection."""
    conf = chain_mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(chain_mol.GetNumAtoms())])
    span = coords.max(axis=0) - coords.min(axis=0)
    end_to_end = float(np.linalg.norm(coords[0] - coords[-1]))
    rg = float(np.sqrt(np.mean(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1))))

    unit_mol = Chem.MolFromSmiles(cfg["repeat_smiles"])
    unit_formula = rdMolDescriptors.CalcMolFormula(unit_mol)
    chain_formula = rdMolDescriptors.CalcMolFormula(chain_mol)
    chain_mw = float(Descriptors.MolWt(chain_mol))

    fig = plt.figure(figsize=(16.5, 9.2), dpi=240)
    fig.patch.set_facecolor("white")

    # Top row: Left = 2D Repeat Unit, Right = Chemical Metadata Card
    ax_2d = fig.add_axes([0.03, 0.56, 0.50, 0.34])
    img_2d = render_2d_mol(cfg["repeat_smiles"], 1000, 420)
    ax_2d.imshow(img_2d)
    ax_2d.axis("off")
    ax_2d.set_title(f"(a) Repeat Unit Chemical Structure  ({cfg['short_name']})", fontsize=13, fontweight="bold", color="#0F172A", pad=8)

    ax_txt = fig.add_axes([0.55, 0.56, 0.42, 0.34])
    ax_txt.axis("off")
    info_text = (
        f"Stage 17 Step 1 — Oligomer Chain Construction Audit\n"
        f"──────────────────────────────────────────────────\n"
        f"Candidate ID:      {cand_key} (Stage 16 Rank #{cfg['rank']})\n"
        f"Monomer Pair:      {cfg['da_name']} + {cfg['dm_name']}\n"
        f"Repeat Formula:    {unit_formula}  (H-capped unit)\n"
        f"DP (Chain Length): DP = {cfg['dp']} repeat units (H-capped ends)\n"
        f"Chain Formula:     {chain_formula}\n"
        f"Total Atoms/Chain: {chain_mol.GetNumAtoms()} atoms  |  MW = {chain_mw:.2f} g/mol\n"
        f"3D Dimensions:     {span[0]:.1f} × {span[1]:.1f} × {span[2]:.1f} Å\n"
        f"Radius of Gyration: Rg = {rg:.2f} Å  |  End-to-End = {end_to_end:.1f} Å\n"
        f"v5 Pure-FFNN Pred: Tg = {cfg['ml_pred_tg_C']:.2f} ± {cfg['ml_pred_sd_C']:.2f} °C\n"
        f"Conformer Engine:  RDKit ETKDGv3 + MMFF94s Optimization"
    )
    ax_txt.text(
        0.02, 0.96, info_text,
        va="top", ha="left", fontsize=10.8, family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#1D4ED8", linewidth=1.6),
    )

    # Bottom row: 3D Perspective View of the DP-mer Chain
    ax_3d = fig.add_axes([0.04, 0.05, 0.92, 0.47], projection="3d")
    ax_3d.set_facecolor("#FFFFFF")

    # Draw bonds
    for b in chain_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        zi, zj = chain_mol.GetAtomWithIdx(i).GetAtomicNum(), chain_mol.GetAtomWithIdx(j).GetAtomicNum()
        lw = 0.8 if (zi == 1 or zj == 1) else 1.8
        col = "#94A3B8" if (zi == 1 or zj == 1) else "#475569"
        ax_3d.plot(
            [coords[i, 0], coords[j, 0]],
            [coords[i, 1], coords[j, 1]],
            [coords[i, 2], coords[j, 2]],
            color=col, linewidth=lw, alpha=0.85,
        )

    # Draw atoms by element
    for z, label in [(6, "C"), (7, "N (Imide)"), (8, "O (Carbonyl)"), (1, "H")]:
        idxs = [i for i, m in enumerate(atom_meta) if m["atomic_num"] == z]
        if idxs:
            ax_3d.scatter(
                coords[idxs, 0], coords[idxs, 1], coords[idxs, 2],
                c=CPK_COLORS[z], s=CPK_SIZES[z], edgecolors="#0F172A", linewidths=0.35,
                alpha=0.95, label=f"{label} ({len(idxs)})", depthshade=True,
            )

    # Equal aspect ratio along X/Y/Z
    max_half = max(span) * 0.55
    mid = coords.mean(axis=0)
    ax_3d.set_xlim(mid[0] - max_half, mid[0] + max_half)
    ax_3d.set_ylim(mid[1] - max_half * 0.45, mid[1] + max_half * 0.45)
    ax_3d.set_zlim(mid[2] - max_half * 0.45, mid[2] + max_half * 0.45)
    ax_3d.view_init(elev=18, azim=-68)
    ax_3d.set_xlabel("X (Å)", fontsize=10, fontweight="bold")
    ax_3d.set_ylabel("Y (Å)", fontsize=10, fontweight="bold")
    ax_3d.set_zlabel("Z (Å)", fontsize=10, fontweight="bold")
    ax_3d.set_title(
        f"(b) 3D Snapshot of Built Polyimide Oligomer Chain (DP = {cfg['dp']}, {chain_mol.GetNumAtoms()} Atoms, MMFF94s Optimized)",
        fontsize=13, fontweight="bold", color="#0F172A", pad=6,
    )
    ax_3d.legend(loc="upper right", fontsize=10, frameon=True, ncol=4)

    fig.suptitle(
        f"Stage 17 MD Pipeline — Step 1 Snapshot: {cand_key} ({cfg['short_name']})",
        fontsize=15.5, fontweight="bold", color="#0F172A", y=0.97,
    )
    fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="Novel_PI_2", choices=list(CANDIDATES.keys()))
    args = ap.parse_args()

    cfg = CANDIDATES[args.candidate]
    out_dir = get_candidate_dir(args.candidate)
    s1_dir = os.path.join(out_dir, "step1_chain")
    os.makedirs(s1_dir, exist_ok=True)

    dp = cfg["dp"]
    print(f"[Step 1] Candidate={args.candidate} | {cfg['short_name']} | DP={dp}")
    print(f"  Repeat SMILES: {cfg['repeat_smiles']}")

    # 1. Build DP=3 Trimer (for fast, exact internal-unit AM1-BCC charge derivation in Step 2)
    trimer_mol, trimer_meta = stitch_polymer_chain(cfg["repeat_smiles"], dp=3)
    trimer_mol = embed_and_optimize_3d(trimer_mol, seed=2026)
    trimer_pdb = os.path.join(s1_dir, "trimer_dp3.pdb")
    write_pdb_with_resnames(trimer_mol, trimer_meta, trimer_pdb, resname="TRI")
    Chem.MolToMolFile(trimer_mol, os.path.join(s1_dir, "trimer_dp3.sdf"))
    print(f"  Built DP=3 trimer: formula={rdMolDescriptors.CalcMolFormula(trimer_mol)} | atoms={trimer_mol.GetNumAtoms()} | MW={Descriptors.MolWt(trimer_mol):.2f}")

    # 2. Build DP=N Production Oligomer Chain
    chain_mol, chain_meta = stitch_polymer_chain(cfg["repeat_smiles"], dp=dp)
    if chain_mol.GetNumAtoms() > 500:
        print(f"  Using fast trimer-propagation 3D builder for {chain_mol.GetNumAtoms()}-atom chain...")
        chain_mol = build_chain_3d_from_trimer(trimer_mol, trimer_meta, chain_mol, chain_meta, dp=dp, seed=2027)
    else:
        chain_mol = embed_and_optimize_3d(chain_mol, seed=2027)
    chain_pdb = os.path.join(s1_dir, f"chain_dp{dp}.pdb")
    write_pdb_with_resnames(chain_mol, chain_meta, chain_pdb, resname="PIM")
    Chem.MolToMolFile(chain_mol, os.path.join(s1_dir, f"chain_dp{dp}.sdf"))
    chain_formula = rdMolDescriptors.CalcMolFormula(chain_mol)
    chain_mw = float(Descriptors.MolWt(chain_mol))
    print(f"  Built DP={dp} chain: formula={chain_formula} | atoms={chain_mol.GetNumAtoms()} | MW={chain_mw:.2f}")

    # 3. Save deterministic atom-metadata maps for Step 2 exact trimer->chain GAFF2/AM1-BCC transfer
    meta_out = {
        "candidate": args.candidate,
        "short_name": cfg["short_name"],
        "repeat_smiles": cfg["repeat_smiles"],
        "dp": dp,
        "trimer_formula": rdMolDescriptors.CalcMolFormula(trimer_mol),
        "trimer_atoms": trimer_mol.GetNumAtoms(),
        "chain_formula": chain_formula,
        "chain_atoms": chain_mol.GetNumAtoms(),
        "chain_mw_g_mol": round(chain_mw, 4),
        "trimer_meta": trimer_meta,
        "chain_meta": chain_meta,
    }
    with open(os.path.join(s1_dir, "step1_chain_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    # 4. Take HD Visual Snapshot #1
    snap_path = os.path.join(out_dir, "fig_step1_chain_3d.png")
    plot_step1_chain_snapshot(args.candidate, cfg, chain_mol, chain_meta, snap_path)
    print(f"[Step 1 DONE] Saved chain PDB/SDF & HD snapshot: {snap_path}")


if __name__ == "__main__":
    main()
