"""Recalculate test MAE and the three volume-temperature breakpoints. Python 3.10+ and NumPy."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def fit_tg(temperature, volume):
    """Scan continuous two-slope fits on the original 0.25 degree Celsius grid."""
    best = None
    for tg in np.linspace(250, 620, 1481):
        dt = temperature - tg
        if (dt < 0).sum() < 6 or (dt > 0).sum() < 5:
            continue
        design = np.column_stack([np.ones_like(dt), np.minimum(dt, 0), np.maximum(dt, 0)])
        beta = np.linalg.lstsq(design, volume, rcond=None)[0]
        if beta[1] <= 0 or beta[2] <= 1.15 * beta[1]:
            continue
        pred = design @ beta
        sse = np.sum((volume - pred) ** 2)
        if best is None or sse < best[0]:
            best = sse, tg, pred
    if best is None:
        raise ValueError("No admissible breakpoint")
    return best[1:]


def verify():
    with (ROOT / 'results/absolute_errors.csv').open(encoding='utf-8') as f:
        errors = [float(row['abs_error_C']) for row in csv.DictReader(f)]
    mae = np.mean(errors)
    if len(errors) != 620 or min(errors) < 0 or round(mae, 2) != 19.86:
        raise ValueError("Unexpected test errors")
    print(f"Test MAE (n={len(errors)}): {mae:.2f} °C")
    lib = json.loads((ROOT / 'results/screening.json').read_text())['virtual_library']
    total = lib['clean_dianhydrides'] * lib['diamines_crossed']
    count = total - lib['excluded_known_in_datacsv_or_cej'] - lib['excluded_internal_cycle_duplicates']
    if count != lib['unique_novel_hypothetical_pis'] or total != lib['raw_valid_polycondensations']:
        raise ValueError("Screening counts do not reconcile")
    print(f"Library size after exclusions: {count:,}")
    for i in (1, 2, 3):
        folder = ROOT / 'Stage17_MD_Validation' / f'Novel_PI_{i}'
        result = json.loads((folder / 'step6_tg_result.json').read_text(encoding='utf-8'))
        with (folder / 'step5_cooling/cooling_vt_data.csv').open(encoding='utf-8') as f:
            points = sorted((float(r['T_actual_C']), float(r['SpecVol_Mean_cm3_g'])) for r in csv.DictReader(f))
        if len(points) != 33 or not np.isfinite(points).all():
            raise ValueError(f"Check cooling data for PI-{i}")
        tg, _ = fit_tg(*np.array(points).T)
        if tg != result['md_tg_C']:
            raise ValueError(f"Unexpected fit for PI-{i}: {tg}")
        ml = result['ml_pred_tg_C']
        print(f"PI-{i} | ML {ml:.2f} °C | MD {tg:.2f} °C | MD - ML {tg-ml:+.2f} °C")


if __name__ == '__main__':
    verify()
