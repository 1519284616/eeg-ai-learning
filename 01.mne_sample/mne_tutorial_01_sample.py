"""MNE 官方 sample 数据：读取、波形、滤波、分段、ERP、功率谱。

对应教程思路（sample 数据集，EEG 通道）：
https://mne.tools/stable/auto_tutorials/intro/10_overview.html
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

OUT = Path(__file__).resolve().parent / "tutorial_output"
OUT.mkdir(exist_ok=True)

# 1. 读取
sample_dir = mne.datasets.sample.data_path(download=False)
raw_fif = sample_dir / "MEG" / "sample" / "sample_audvis_raw.fif"
raw_full = mne.io.read_raw_fif(raw_fif, preload=True, verbose=False)
# 事件在刺激通道上，必须在丢掉 STI 014 之前取出来
events = mne.find_events(raw_full, stim_channel="STI 014", verbose=False)
raw = raw_full.copy().pick(["eeg", "eog"])
print(f"raw: {len(raw.ch_names)} ch, sfreq={raw.info['sfreq']:.2f} Hz, "
      f"dur={raw.times[-1]:.1f} s, events={len(events)}")

# 2. 波形（前 10 秒，前 8 个 EEG，静态图）
eeg_preview = raw.copy().pick("eeg")
data, times = eeg_preview[:8, : int(10 * eeg_preview.info["sfreq"])]
data = data * 1e6
fig, ax = plt.subplots(figsize=(8, 4.2))
offset = np.max(np.ptp(data, axis=1)) * 1.1
for i, ch in enumerate(data):
    ax.plot(times, ch - i * offset, color="black", lw=0.4)
ax.set_yticks(-np.arange(8) * offset)
ax.set_yticklabels(eeg_preview.ch_names[:8])
ax.set_xlabel("Time (s)")
ax.set_xlim(0, 10)
ax.set_title("Sample EEG, first 10 s")
fig.tight_layout()
fig.savefig(OUT / "01_raw_waveform.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# 3. 滤波：1–40 Hz 带通 + 60 Hz 陷波（sample 采集于北美，工频 60 Hz）
raw_filt = raw.copy().filter(l_freq=1.0, h_freq=40.0, verbose=False)
raw_filt.notch_filter(freqs=60.0, verbose=False)

# 4. 分段：左/右听觉（1/2）、左/右视觉（3/4）
event_id = {
    "auditory/left": 1,
    "auditory/right": 2,
    "visual/left": 3,
    "visual/right": 4,
}
epochs = mne.Epochs(
    raw_filt,
    events,
    event_id=event_id,
    tmin=-0.2,
    tmax=0.5,
    baseline=(None, 0),
    preload=True,
    reject=dict(eeg=150e-6, eog=250e-6),
    verbose=False,
)
n_drop = sum(len(log) > 0 and log != ("IGNORED",) for log in epochs.drop_log)
print(f"epochs: {len(epochs)} kept, rejected={n_drop}")
print("per condition:", {k: len(epochs[k]) for k in event_id})

fig = epochs.plot(n_epochs=5, n_channels=8, scalings="auto", show=False, block=False)
fig.savefig(OUT / "02_epochs.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 5. ERP：听觉 vs 视觉诱发
evoked_aud = epochs["auditory"].average()
evoked_vis = epochs["visual"].average()
figs = mne.viz.plot_compare_evokeds(
    {"auditory": evoked_aud, "visual": evoked_vis},
    picks="eeg",
    combine="mean",
    show=False,
)
fig = figs[0] if isinstance(figs, list) else figs
fig.savefig(OUT / "03_erp.png", dpi=120, bbox_inches="tight")
plt.close(fig)

times = evoked_aud.times
aud_gfp = evoked_aud.copy().pick("eeg").data.std(axis=0)
vis_gfp = evoked_vis.copy().pick("eeg").data.std(axis=0)
# N100 窗口：刺激后 80–120 ms
n100 = (times >= 0.08) & (times <= 0.12)
print(f"GFP peak auditory {times[np.argmax(aud_gfp)]*1e3:.0f} ms, "
      f"visual {times[np.argmax(vis_gfp)]*1e3:.0f} ms")
print(f"mean GFP 80-120 ms: aud={aud_gfp[n100].mean()*1e6:.2f} uV, "
      f"vis={vis_gfp[n100].mean()*1e6:.2f} uV")

# 6. 功率谱：滤波前 EEG 的 Welch PSD
raw_eeg = raw.copy().pick("eeg")
spectrum = raw_eeg.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
psds, freqs = spectrum.get_data(return_freqs=True)
mean_psd = psds.mean(axis=0)

def band_power(fmin, fmax):
    mask = (freqs >= fmin) & (freqs < fmax)
    # 梯形积分，再开方回到幅度量级（这里只比较相对功率，保留 µV²/Hz 积分）
    return np.trapezoid(mean_psd[mask], freqs[mask])

bands = {
    "delta 1-4": (1, 4),
    "theta 4-8": (4, 8),
    "alpha 8-13": (8, 13),
    "beta 13-30": (13, 30),
    "gamma 30-40": (30, 40),
}
print("band power (mean over EEG, V^2):")
for name, (lo, hi) in bands.items():
    print(f"  {name}: {band_power(lo, hi):.3e}")

fig = spectrum.plot(average=True, amplitude=False, show=False)
fig.savefig(OUT / "04_psd.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 自绘一张带频段着色的平均 PSD，方便笔记引用
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.semilogy(freqs, mean_psd * 1e12, color="black", lw=1.2)
colors = {
    (1, 4): "#9ecae1",
    (4, 8): "#a1d99b",
    (8, 13): "#fdae6b",
    (13, 30): "#bcbddc",
    (30, 40): "#fdd0a2",
}
for (lo, hi), c in colors.items():
    ax.axvspan(lo, hi, color=c, alpha=0.45, lw=0)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("PSD (µV²/Hz)")
ax.set_xlim(1, 40)
ax.set_title("Sample EEG mean Welch PSD")
fig.tight_layout()
fig.savefig(OUT / "05_psd_bands.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print("saved:", OUT)
