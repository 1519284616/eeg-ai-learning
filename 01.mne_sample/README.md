# MNE sample：读取、滤波、分段、ERP、功率谱

## 数据集

MNE 官方 **sample** 数据集（不是 simple）。发布包：

https://osf.io/download/86qa2?version=6

- 文件：`MNE-sample-data-processed.tar.gz`（约 1.5 GB）
- MD5：`e8f30c4516abdc12a0c08e6bae57409c`（与 MNE 1.13.2 中记录一致）
- 本机路径：`~/mne_data/MNE-sample-data`
- 本脚本只读：`MEG/sample/sample_audvis_raw.fif`
- 内容：1 名被试的听觉 + 视觉刺激，EEG 与 MEG 同步。脚本只用 EEG 和 EOG
- 实测：60 EEG + 1 EOG，采样率 600.61 Hz，时长 277.7 s，刺激通道 `STI 014` 上 320 个事件
- 事件码：1 听左、2 听右、3 视左、4 视右

`data_path(download=False)` 不会自动下载。没有本地数据时，先手动下到 `~/mne_data` 并解压。

## 方法

1. 读 fif，在丢通道之前用 `STI 014` 取事件，再只留 EEG 和 EOG。
2. 看前 10 秒、前 8 个 EEG 通道的波形。
3. 带通 1–40 Hz，再陷波 60 Hz。这条数据在北美采集，工频是 60 Hz，不是 50 Hz。
4. 按事件切段：−0.2–0.5 s，基线为刺激前 `(None, 0)`。
5. ERP：听（码 1+2）与视（码 3+4）分别平均，再对 EEG 通道取均值比较。GFP 用各通道电压的标准差。
6. 功率谱：用**滤波前**的 EEG 做 Welch PSD（1–40 Hz），对通道平均后，按 δ 1–4、θ 4–8、α 8–13、β 13–30、γ 30–40 Hz 做梯形积分。

没有训练模型。功率谱故意用滤波前数据，避免 1 Hz 高通先削掉 δ。

## 评估协议

这是处理流程检查，不是分类实验，所以没有训练/测试划分，也没有准确率。

- 数据完整性：通道数、采样率、时长、事件数能读出来。
- 分段：EEG 峰值超过 150 µV，或 EOG 超过 250 µV，整段丢弃。
- ERP：报告 GFP 峰值时刻，以及 80–120 ms（N100 窗口）内的平均 GFP，只比较听觉和视觉。
- 频谱：五段带功率，单位 V²（对 µV²/Hz 积分后再平均通道）。
- 复现：固定上述参数后重跑脚本，数量和峰值时刻应一致。单被试、单次记录，不能外推。

## 结果

| 项目 | 值 |
| --- | --- |
| 事件 / 纳入分段 | 320 个事件；条件内 289 段，剔除 20，保留 269 |
| 各条件保留 | 听左 63，听右 69，视左 72，视右 65 |
| GFP 峰 | 听觉 90 ms，视觉 260 ms |
| 80–120 ms 平均 GFP | 听觉 3.34 µV，视觉 1.63 µV |
| 带功率（V²） | δ 4.87e-11，θ 2.55e-11，α 1.48e-11，β 1.14e-11，γ 3.73e-12 |

听觉在约 100 ms 有负波（N100），视觉的大峰更晚。平均谱呈 1/f，α 段有一个峰。前 10 秒波形在约 0.5 s、2.4 s、3.7 s 有跨通道尖峰，形态像眨眼。

## 代码位置

- 脚本：`01.mne_sample/mne_tutorial_01_sample.py`
- 运行：`/opt/miniconda3/envs/eeg/bin/python 01.mne_sample/mne_tutorial_01_sample.py`（环境 Python 3.12，MNE 1.13.2）
- 图输出到脚本同目录的 `tutorial_output/`（不入库）：`01_raw_waveform.png`、`02_epochs.png`、`03_erp.png`、`04_psd.png`、`05_psd_bands.png`

教程对照：https://mne.tools/stable/auto_tutorials/intro/10_overview.html
