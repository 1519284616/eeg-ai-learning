# SWS 患者头皮 EEG：仅用未受累半球（UH）的 YASA 自动睡眠分期

## 数据集

SWS 患者术前头皮 EEG，内部临床数据，**不入库**。

- EEG：89 例 `subXXXPre.edf`（每例一个文件），共约 9.5 GB
- 临床表：`ForSleepStagingFinal.xlsx`，sheet `sheet1`，用到列 `subID / AHside / UHside / FileName / AgeSurg / Gender`
- 病灶侧（AH）：右 48 例，左 41 例。UH 取对侧
- 手术年龄 `AgeSurg`：0.4–52 岁，中位数 1.8 岁，50/89 例 ≤ 2 岁，2 例 > 18 岁
- 原始采样率：1024 Hz 48 例，512 Hz 33 例，256 Hz 8 例
- 记录时长：5.2–157.9 min，中位数 35.3 min，28 例短于 30 min，3 例约 5 min
- 导联：多为 `EEG XX-REF`，无 EOG；另有 `IBI / Bursts / Suppr` 等非 EEG 通道。sub029、sub055 为双极导联（`C3-P3` / `C4-P4`）
- 44/89 例所选导联在 EDF 文件头里物理单位为空，MNE 默认按伏特读会放大 10⁶ 倍

本地放置：EDF 与 xlsx 放在同一目录（`--data-dir`），默认是脚本所在目录。

## 方法

预训练模型直接推理，不训练、不微调。

1. 按 `UHside` 选导联，严禁 AH 侧导联。原因：AH 侧有大量病理性慢波，会把清醒误判为 N2/N3。
   - UH = 右：`C4 → F4 → O2`
   - UH = 左：`C3 → F3 → O1`
   - 导联名清洗：去 `EEG` 前缀和 `-REF / -A2` 等后缀，统一大写
   - 候选缺失或平直（std < 1 µV）就顺延下一个；全部不可用则在 `status` 里记录原因
2. 单位为空的候选导联按 µV 重新读取。
3. 只加载选中的单导联，重采样到 100 Hz（不改时间零点）。
4. 保持原始 `-REF` 参考。YASA 训练用对侧乳突（如 C4-M1），但对侧乳突在 AH 侧，所以不重参考。
5. `yasa.SleepStaging(raw, eeg_name=ch).predict()`，30 s/epoch，输出 W/N1/N2/N3/R 与各期概率。模型为 YASA 0.8.1 自带的纯 EEG LightGBM（`clf_eeg_lgb_0.5.0`）。
6. 默认**不传**年龄/性别 `metadata`：多数为婴幼儿，YASA 训练集几乎没有这个年龄段，传入年龄属于外推。`--use-metadata` 可开启做对比（本次未跑）。
7. 每个 epoch 的置信度 = 五期概率的最大值。

## 评估协议

**没有人工分期金标准，所以没有准确率、Cohen's κ 或混淆矩阵。** 本次只做处理流程与输出质控：

- 完整性：每例 `status` 为 `Success`，或写明失败原因
- 导联合规：所用导联必须在 UH 侧，脚本校验 `AHside != UHside`
- 置信度：每例 `mean_confidence`；`low_conf_pct` 统计置信度 < 0.5 的 epoch 占比（仅在脚本内部计算，写出的汇总表只保留需求文档要求的列）
- 短记录：用 `total_duration_min` 筛查。YASA 特征包含 7.5 min 滑动平滑和整段稳健标准化，短记录结果可靠性低
- 复现：同一 EDF 重跑，逐 epoch 分期结果一致（sub001、sub029 已核对）

需求文档要求的 Pilot 人工质控（与临床脑电报告里的入睡时间、清醒时段比对）尚未完成。在完成之前，下面的结果只能作为模型输出描述，不能作为分期准确性的证据。

## 结果

全量 `--all`，不传 metadata。

| 项目 | 值 |
| --- | --- |
| 成功例数 | 89/89 |
| 总时长 / epoch 数 | 3321 min（约 55.4 h）/ 6642 个 30 s epoch |
| 所用导联 | `C3-REF` 47，`C4-REF` 40，`C3-P3` 1，`C4-P4` 1；无例需要退到 F/O 导联 |
| 每例占比（均值 ± SD） | Wake 8.9 ± 8.6%，NREM 79.0 ± 11.9%，REM 12.0 ± 9.4% |
| 全部 epoch 合并 | W 9.2%，N1 16.9%，N2 46.7%，N3 14.2%，R 12.9% |
| 每例平均置信度 | 均值 0.64，范围 0.52–0.78；21 例 < 0.6 |

记录以 NREM 为主。平均置信度约 0.64，而模型是在成人和学龄儿童数据上训练的，这批又以婴幼儿为主，所以结果要经过人工比对才能用。

输出（不入库）：

- `{subID}_hypno_UH.csv`：`init_sec, duration_sec, stage`，`init_sec` 相对 EDF 记录开始
- `YASA_staging_summary.csv`：`subID, lesion_side, UH_channel_used, total_duration_min, Wake_min, Wake_pct, NREM_min, NREM_pct, REM_min, REM_pct, mean_confidence, status`
- `--plot` 时另出 `{subID}_hypno_UH.png`（分期图 + 概率堆叠图）

## 代码仓库

- 仓库：https://github.com/1519284616/eeg-ai-learning
- 脚本：`02.sleep_staging/yasa_staging.py`（单文件，无其他依赖模块）
- 环境与运行步骤见下面两节

`.gitignore` 已排除 `*.edf`、`*.xlsx`、`*.csv`、`YASA_output/`，患者数据和分期结果不会进仓库。

## 环境

本次实际运行的环境：

| 项 | 版本 / 说明 |
| --- | --- |
| 系统 | macOS 15.3.1，Apple Silicon（arm64） |
| Python | 3.12.16，conda 环境 `eeg`（`/opt/miniconda3/envs/eeg`） |
| 核心包 | mne 1.13.2，yasa 0.8.1，lightgbm 4.7.0，scikit-learn 1.10.0 |
| YASA 依赖 | antropy 0.2.3，numba 0.68.1 |
| 其他 | numpy 2.5.5，pandas 3.1.2，scipy 1.18.1，matplotlib 3.11.2，openpyxl 3.1.5（读 xlsx） |
| 模型 | YASA 自带 `clf_eeg_lgb_0.5.0.joblib`，随 yasa 安装，无需另外下载 |

搭建：

```bash
conda create -n eeg python=3.12
conda activate eeg
pip install mne==1.13.2 yasa==0.8.1 lightgbm==4.7.0 openpyxl==3.1.5 matplotlib
```

注意事项：

- **OpenMP**：macOS 上 lightgbm 需要 `libomp.dylib`，缺失时 `import lightgbm` 报错。本机做法是把 scikit-learn 自带的那份软链接到环境的 `lib/` 下：

  ```bash
  ln -s "$CONDA_PREFIX/lib/python3.12/site-packages/sklearn/.dylibs/libomp.dylib" "$CONDA_PREFIX/lib/libomp.dylib"
  ```

- **sklearn 版本警告**：YASA 的模型文件里存了一个 sklearn 0.24 的 `LabelEncoder`，新版 sklearn 反序列化时会报 `InconsistentVersionWarning`。它只保存类别标签，不影响预测，脚本里已屏蔽这条警告。
- **自检**：`python -c "import mne, yasa, lightgbm; print(mne.__version__, yasa.__version__)"` 能输出版本即可。

## 流程

### 整体步骤

1. **准备数据**：把 89 个 EDF 和 `ForSleepStagingFinal.xlsx` 放进同一目录，作为 `--data-dir`。EDF 文件名优先取临床表的 `FileName` 列，找不到时按 `{subID}*.edf` 匹配。
2. **单例试跑**：先跑 1–2 例，检查 CSV 和分期图。

   ```bash
   python 02.sleep_staging/yasa_staging.py --subs sub001 --plot --data-dir /path/to/EDFready --out-dir /path/to/YASA_output
   ```

3. **Pilot**：按 AH 侧（L/R）× 手术年龄（中位数上下）分 4 层，随机种子固定为 0，各层轮流抽，共 8 例。

   ```bash
   python 02.sleep_staging/yasa_staging.py --pilot 8 --plot --summary-name YASA_pilot_summary.csv --data-dir ... --out-dir ...
   ```

4. **人工质控**：把 Pilot 分期图与临床脑电报告里的入睡时间、清醒时段比对。**本步尚未完成。**
5. **全量**：对临床表里的全部受试者运行。本次结果即这一步的输出。

   ```bash
   python 02.sleep_staging/yasa_staging.py --all --data-dir ... --out-dir ...
   ```

6. **检查汇总表**：看 `status` 是否全为 `Success`，再按 `total_duration_min`（短记录）和 `mean_confidence`（低置信）筛出需要复核的例。

`--use-metadata` 会把年龄、性别传给 YASA，用于与默认结果对比，本次未使用。同一输出目录下重跑会覆盖已有 CSV，Pilot 和全量最好用不同的 `--summary-name` 或 `--out-dir`。

### 单例处理（`stage_subject`）

```text
临床表一行 ─► 取 UHside，校验 AHside ≠ UHside
          ─► find_edf：定位 EDF
          ─► read_raw_edf(preload=False)：只读文件头
          ─► 清洗导联名，筛出 UH 侧候选（C3/F3/O1 或 C4/F4/O2）
          ─► 候选导联单位为空 → 按 µV 重新读文件头
          ─► 只加载候选导联 → select_uh_channel：按优先级取第一个非平直导联
          ─► 重采样到 100 Hz
          ─► yasa.SleepStaging(...).predict() → 每 30 s 一个分期 + 五期概率
          ─► 写 {subID}_hypno_UH.csv（--plot 时另写 PNG）
          ─► 返回汇总行（各期分钟数与占比、平均置信度）
```

### 批处理与出错处理（`main`）

- 每例单独 `try/except`。某一例出错时，把异常类型和信息写进该例的 `status`，然后继续跑下一例，不会中断整批。
- 全部跑完后写 `YASA_staging_summary.csv`（UTF-8 BOM，Excel 直接打开不乱码）。
- 进程退出码：全部成功为 0，有任意失败为 1，方便在脚本或流水线里判断。
- 耗时：本机实测 sub001（60.5 min 记录）3.5 s，sub029（157.5 min）0.9 s。
