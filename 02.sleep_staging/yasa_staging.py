"""Batch sleep staging of SWS patients' scalp EEG with YASA, using only the unaffected hemisphere.

Usage (conda env `eeg`):
    python yasa_staging.py --subs sub001            # one or more subjects
    python yasa_staging.py --pilot 8                # stratified pilot (AH side x age)
    python yasa_staging.py --all                    # full batch
    python yasa_staging.py --all --data-dir /path/to/EDFready --out-dir /path/to/YASA_output
"""

import argparse
import logging
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import yasa

ROOT = Path(__file__).resolve().parent
EDF_DIR = ROOT
CLINICAL_XLSX = ROOT / "ForSleepStagingFinal.xlsx"
CLINICAL_SHEET = "sheet1"
OUT_DIR = ROOT / "YASA_output"

UH_CANDIDATES = {"R": ["C4", "F4", "O2"], "L": ["C3", "F3", "O1"]}
SIDE_NAME = {"L": "Left", "R": "Right"}
STAGE_MAP = {"WAKE": "W", "W": "W", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "R", "R": "R"}
STAGE_INT = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
STAGES = list(STAGE_INT)
EPOCH_SEC = 30
TARGET_SF = 100
FLAT_STD_UV = 1.0
LOW_CONF = 0.5
SUMMARY_COLS = ["subID", "lesion_side", "UH_channel_used", "total_duration_min",
                "Wake_min", "Wake_pct", "NREM_min", "NREM_pct", "REM_min", "REM_pct",
                "mean_confidence", "status"]

log = logging.getLogger("yasa_staging")

# YASA's bundled classifier pickles a LabelEncoder from sklearn 0.24; it only stores class labels.
warnings.filterwarnings("ignore", message="Trying to unpickle estimator LabelEncoder")


def clean_ch_name(name):
    """'EEG C3-REF' / 'C3-A2' / 'eeg c3' -> 'C3'."""
    s = re.sub(r"^\s*(EEG|EOG|EMG|ECG)\s*", "", name, flags=re.I)
    s = re.split(r"[-_/:\s]", s.strip())[0]
    return s.upper()


def load_clinical():
    df = pd.read_excel(CLINICAL_XLSX, sheet_name=CLINICAL_SHEET)
    df["subID"] = df["subID"].astype(str).str.strip()
    for c in ["AHside", "UHside"]:
        df[c] = df[c].astype(str).str.strip().str.upper().str[0]
    return df.set_index("subID", drop=False)


def find_edf(row):
    fname = row.get("FileName")
    if isinstance(fname, str) and (EDF_DIR / fname).is_file():
        return EDF_DIR / fname
    hits = sorted(EDF_DIR.glob(f"{row['subID']}*.edf"))
    if not hits:
        raise FileNotFoundError(f"EDF not found for {row['subID']}")
    return hits[0]


def channel_lookup(ch_names):
    lookup = {}
    for ch in ch_names:
        lookup.setdefault(clean_ch_name(ch), ch)
    return lookup


def select_uh_channel(raw, uh_side):
    """Return (channel name, std in uV, fallback log). Never returns an AH-side channel."""
    lookup = channel_lookup(raw.ch_names)
    tried = []
    for cand in UH_CANDIDATES[uh_side]:
        ch = lookup.get(cand)
        if ch is None:
            tried.append(f"{cand}:missing")
            continue
        std_uv = raw.get_data(picks=[ch], units="uV").std()
        if not np.isfinite(std_uv) or std_uv < FLAT_STD_UV:
            tried.append(f"{cand}:flat({std_uv:.2f}uV)")
            continue
        return ch, std_uv, tried
    raise ValueError(f"No usable UH channel ({uh_side}); tried {tried}")


def stage_subject(sub, row, use_metadata=False, plot=False):
    uh_side, ah_side = row["UHside"], row["AHside"]
    if uh_side not in UH_CANDIDATES or ah_side == uh_side:
        raise ValueError(f"Invalid sides AH={ah_side} UH={uh_side}")

    edf = find_edf(row)
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="error")
    sf_orig = raw.info["sfreq"]
    meas_date = raw.info["meas_date"]

    lookup = channel_lookup(raw.ch_names)
    candidates = [lookup[c] for c in UH_CANDIDATES[uh_side] if c in lookup]
    if not candidates:
        raise ValueError(f"No UH channel ({'/'.join(UH_CANDIDATES[uh_side])}) in {edf.name}")
    # Some exports leave the EDF physical-dimension field blank; MNE would then assume volts.
    no_unit = [ch for ch in candidates if raw._orig_units.get(ch) == "n/a"]
    if no_unit:
        raw = mne.io.read_raw_edf(edf, preload=False, units={ch: "uV" for ch in no_unit}, verbose="error")
    raw.pick(candidates).load_data(verbose="error")
    ch_name, std_uv, tried = select_uh_channel(raw, uh_side)
    raw.pick([ch_name])
    raw.set_channel_types({ch_name: "eeg"}, verbose="error")
    if sf_orig != TARGET_SF:
        raw.resample(TARGET_SF, npad="auto", verbose="error")

    metadata = None
    if use_metadata:
        metadata = {"age": max(1, int(round(row["AgeSurg"]))), "male": int(row["Gender"])}

    sls = yasa.SleepStaging(raw, eeg_name=ch_name, metadata=metadata)
    hyp = sls.predict()

    stage = pd.Series(hyp.hypno.to_numpy()).astype(str).map(STAGE_MAP)
    proba = hyp.proba.rename(columns=lambda c: STAGE_MAP.get(str(c).upper(), c))
    proba = proba.reindex(columns=STAGES, fill_value=0.0).reset_index(drop=True)

    n = len(stage)
    start = np.arange(n, dtype=float) * EPOCH_SEC
    out = pd.DataFrame(
        {
            "epoch_idx": np.arange(n),
            "start_sec": start,
            "end_sec": start + EPOCH_SEC,
            "stage": stage,
            "stage_int": stage.map(STAGE_INT).astype(int),
            "mask_Wake": (stage == "W").astype(int),
            "mask_NREM": stage.isin(["N1", "N2", "N3"]).astype(int),
            "mask_N2N3": stage.isin(["N2", "N3"]).astype(int),
            "mask_REM": (stage == "R").astype(int),
            "confidence": proba.max(axis=1).round(4),
        }
    )
    if meas_date is not None:
        t0 = pd.Timestamp(meas_date).tz_localize(None)
        out.insert(3, "start_time", (t0 + pd.to_timedelta(start, unit="s")).strftime("%Y-%m-%d %H:%M:%S"))
    for s in STAGES:
        out[f"prob_{s}"] = proba[s].round(4)

    export = pd.DataFrame({"init_sec": out["start_sec"], "duration_sec": float(EPOCH_SEC), "stage": out["stage"]})
    export.to_csv(OUT_DIR / f"{sub}_hypno_UH.csv", index=False)
    if plot:
        plot_hypno(sub, ch_name, out, proba)

    minutes = {s: (stage == s).sum() * EPOCH_SEC / 60 for s in STAGES}
    total = n * EPOCH_SEC / 60
    summary = {
        "subID": sub,
        "lesion_side": SIDE_NAME[ah_side],
        "UH_side": SIDE_NAME[uh_side],
        "UH_channel_used": ch_name,
        "channel_fallback": ";".join(tried),
        "signal_std_uV": round(float(std_uv), 2),
        "age_surg": row.get("AgeSurg"),
        "sfreq_orig": sf_orig,
        "edf_unit_missing": bool(no_unit),
        "record_start": None if meas_date is None else str(pd.Timestamp(meas_date).tz_localize(None)),
        "total_duration_min": total,
        "n_epochs": n,
    }
    groups = {"Wake": ["W"], "N1": ["N1"], "N2": ["N2"], "N3": ["N3"], "NREM": ["N1", "N2", "N3"], "REM": ["R"]}
    for g, ss in groups.items():
        m = sum(minutes[s] for s in ss)
        summary[f"{g}_min"] = m
        summary[f"{g}_pct"] = round(100 * m / total, 1) if total else np.nan
    summary["mean_confidence"] = round(float(out["confidence"].mean()), 4)
    summary["low_conf_pct"] = round(100 * float((out["confidence"] < LOW_CONF).mean()), 1)
    summary["metadata_used"] = bool(use_metadata)
    summary["status"] = "Success"
    return summary


def plot_hypno(sub, ch_name, out, proba):
    t_min = out["start_sec"].to_numpy() / 60
    order = {"W": 4, "R": 3, "N1": 2, "N2": 1, "N3": 0}
    y = out["stage"].map(order).to_numpy()
    colors = {"W": "#99d7f1", "N1": "#009DDC", "N2": "#0476D9", "N3": "#00326c", "R": "#ff9b4c"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax1.step(t_min, y, where="post", color="k", lw=1)
    rem = out["stage"] == "R"
    ax1.scatter(t_min[rem], y[rem], color=colors["R"], s=8, zorder=3)
    ax1.set_yticks(list(order.values()), list(order.keys()))
    ax1.set_title(f"{sub}  |  UH channel: {ch_name}  |  mean conf = {out['confidence'].mean():.2f}")
    ax2.stackplot(t_min, *[proba[s].to_numpy() for s in STAGES], labels=STAGES,
                  colors=[colors[s] for s in STAGES], step="post")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Probability")
    ax2.set_xlabel("Time (min)")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{sub}_hypno_UH.png", dpi=120)
    plt.close(fig)


def pick_pilot(clin, n, seed=0):
    """Stratify by AH side x age (above/below median), round-robin across strata."""
    df = clin.copy()
    df["age_grp"] = np.where(df["AgeSurg"] >= df["AgeSurg"].median(), "old", "young")
    rng = np.random.default_rng(seed)
    strata = [g.sample(frac=1, random_state=int(rng.integers(1e9)))["subID"].tolist()
              for _, g in df.groupby(["AHside", "age_grp"])]
    picks = []
    while len(picks) < n and any(strata):
        for s in strata:
            if s and len(picks) < n:
                picks.append(s.pop(0))
    return picks


def main():
    global EDF_DIR, CLINICAL_XLSX, OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--subs", nargs="+", help="subject IDs, e.g. sub001 sub003")
    g.add_argument("--pilot", type=int, help="number of stratified pilot subjects")
    g.add_argument("--all", action="store_true", help="process every subject in the clinical table")
    ap.add_argument("--use-metadata", action="store_true", help="pass age/sex to YASA (+demo model)")
    ap.add_argument("--plot", action="store_true", help="also save a hypnogram PNG per subject")
    ap.add_argument("--summary-name", default="YASA_staging_summary.csv")
    ap.add_argument("--data-dir", type=Path, default=EDF_DIR, help="folder with EDFs and the clinical xlsx")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    EDF_DIR = args.data_dir.resolve()
    CLINICAL_XLSX = EDF_DIR / CLINICAL_XLSX.name
    OUT_DIR = args.out_dir.resolve()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    mne.set_log_level("ERROR")
    OUT_DIR.mkdir(exist_ok=True)

    clin = load_clinical()
    if args.subs:
        subs = args.subs
    elif args.pilot:
        subs = pick_pilot(clin, args.pilot)
    else:
        subs = clin["subID"].tolist()
    log.info("Processing %d subject(s): %s", len(subs), ", ".join(subs))

    rows = []
    for i, sub in enumerate(subs, 1):
        t0 = time.time()
        try:
            if sub not in clin.index:
                raise KeyError(f"{sub} not in clinical table")
            row = clin.loc[sub]
            res = stage_subject(sub, row, use_metadata=args.use_metadata, plot=args.plot)
            log.info("[%d/%d] %s OK  ch=%s  %.1f min  W/NREM/REM = %.0f/%.0f/%.0f%%  conf=%.2f  (%.1fs)",
                     i, len(subs), sub, res["UH_channel_used"], res["total_duration_min"],
                     res["Wake_pct"], res["NREM_pct"], res["REM_pct"], res["mean_confidence"], time.time() - t0)
        except Exception as e:
            log.error("[%d/%d] %s FAILED: %s", i, len(subs), sub, e)
            log.debug(traceback.format_exc())
            res = {"subID": sub, "status": f"{type(e).__name__}: {e}"}
            if sub in clin.index:
                res["lesion_side"] = SIDE_NAME.get(clin.loc[sub, "AHside"])
                res["UH_side"] = SIDE_NAME.get(clin.loc[sub, "UHside"])
        rows.append(res)

    summary = pd.DataFrame(rows).reindex(columns=SUMMARY_COLS)
    path = OUT_DIR / args.summary_name
    summary.to_csv(path, index=False, encoding="utf-8-sig")
    n_ok = (summary["status"] == "Success").sum()
    log.info("Done: %d/%d success. Summary -> %s", n_ok, len(summary), path)
    return 0 if n_ok == len(summary) else 1


if __name__ == "__main__":
    sys.exit(main())
