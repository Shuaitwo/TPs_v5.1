# 抗生素转化产物 LC–HRMS 筛查 · V5.1

从质心化、带索引的 mzML 开始，使用修正后的候选库直接筛查。无需旧版批筛表、补筛表或评级结果。四个分析模块沿用 V5.0.0。Notebook 负责组织运行、去重和跨样本汇总。结果为峰面积及结构证据，尚未换算浓度。

## 运行

使用 Python 3.12、可运行的 Java 与 MetFragCommandLine 2.6.11。在项目目录内安装依赖，在 Jupyter 或 VS Code 中选择同一 Python 环境。

```bash
python -m pip install -r requirements.txt
java -version
```

打开 TP_screening_V5_1.ipynb，核对首个代码单元的 DATA、JAR、OUTPUT。将工作目录设为 Notebook 所在目录，选择 Run All。默认 JAR 位于 tools 目录。代码包不含数据、Java 或 MetFrag。只加载可信来源的谱库和检查点。

### 运行模式与样本选择

在 Notebook 第一个代码单元中设置以下变量。首次全量运行使用默认值。

```python
MODE = "full"
SAMPLE_IDS = None
```

| 操作 | MODE | SAMPLE_IDS | OUTPUT |
| --- | --- | --- | --- |
| 全量筛查 | `"full"` | `None`，读取全部 Environmental 采集 | 新目录或空目录 |
| 单次采集试跑 | `"full"` | `["T2_POS"]` | 独立试跑目录 |
| 两个样本试跑 | `"full"` | `["T2_POS", "T3_POS"]` | 独立试跑目录 |
| 中断后继续 | `"resume"` | 与中断前相同 | 原运行目录，须有 `manifest.json` |

示例编号对应下方样本表。实际使用时请替换为 `sample_id`，不带扩展名。即使只有一次采集也要用列表。不要填 `sample`、空白编号或重复编号。正负模式需分别列出采集编号。`None` 不加引号。

续跑复用本次检查点，未完成的采集按已保存的批筛进度继续。输入、脚本或参数不一致时停止，mzML 按大小和修改时间核对。试跑转全量时改用新目录和 `"full"`。不要同时向同一目录启动两个任务。

## 输入

以下路径相对于 DATA。数据库与参考文件使用 V5 的字段格式。

| 文件 | 用途 |
| --- | --- |
| sample_metadata.xlsx | 采集编号、独立样本、极性与空白配对 |
| raw/mzML_CW/采集编号.mzML | 样品及匹配空白，MS1 和 MS2 均质心化 |
| processed/suspect_TPs_corrected.xlsx | 第一张表为筛查结构，来源映射表保留别名及可能母体 |
| processed/suspect_TPs.xlsx | 仅读取 parent_InChIKey，识别与母体重叠的结构 |
| processed/Parent.xlsx | 母体标准品映射 |
| reference/spectral_library_v1.pkl | 实验 MS/MS 谱库 |
| reference/huang2026_S9_reference_fragments.csv | 文献诊断离子 |

### 空白文件与配对

每个环境采集必须指定一个同极性的溶剂空白。过程空白可选，有则同时评估两类空白。当前入口不支持仅有过程空白或完全没有空白的采集。

在 `sample_metadata.xlsx` 首张表中，每次采集各占一行，包括空白。以下为示例，空单元格保持为空。

| sample_id | sample | sample_type | ion_mode | solvent_blank_id | procedural_blank_id |
| --- | --- | --- | --- | --- | --- |
| T2_POS | T2 | Environmental | POS | SOL_POS | PROC_POS |
| T3_POS | T3 | Environmental | POS | SOL_POS | |
| SOL_POS | SOL | Solvent blank | POS | | |
| PROC_POS | PROC | Procedural blank | POS | | |

将上述四个编号对应的 `.mzML` 文件放入 `DATA/raw/mzML_CW/`。例如，选择 `["T2_POS"]` 时自动读取 `T2_POS.mzML`、`SOL_POS.mzML` 和 `PROC_POS.mzML`。选择 `["T3_POS"]` 时只需样品和溶剂空白。允许多个样品引用同一空白。负离子采集使用 NEG 及对应的 NEG 空白。同一独立样本的正负采集使用不同的 `sample_id`，共用同一个 `sample`。

### 空白判定

空白用于判断峰是否保留，输出峰面积不直接减去空白面积。每类空白独立判定。

- 样品峰可解析且匹配到空白峰时，比较样品与空白的匹配峰面积比。达到 10 倍（含）保留，低于 10 倍暂排。若同一 RT 窗口的面积比缺失，或两种比值对 10 倍阈值的判断相反，则转为待复核。
- 样品峰可解析但未匹配到空白峰时，同窗口面积比达到 10 倍，或空白校正面积为零且样品校正面积为正，方可保留。其余未能判定的情况转为待复核。
- 有两类空白时，任一暂排则暂排，均保留才通过，其余待复核。仅有溶剂空白时使用其判定。只有 `retained` 进入自动结构注释。可在 `OUTPUT/samples/<sample_id>/blank.csv` 查看逐峰判定。

## 结果与复核

Summary 按 InChIKey 计数，Status 汇总采集进度。Automatic 展示同峰去重后的自动评级，包括未达到跨样本条件的峰。先比较评级，再比较碎片得分和解释强度，仍并列的峰列入 Ties。Parent 单列母体重叠峰。Peaks 保留 Level 2 和同结构、同极性、同 RT 组内至少两个独立样本检出的 Level 3。已计入 Level 2 的结构对应的其他 Level 3 峰列入 Other_peaks。单样本试跑时 Peaks 中没有 Level 3 属正常现象。没有通过空白评估的候选时仅输出汇总、状态及空峰表。

MS2_consistency 为通过谱对数与可比较谱对数之比，NA 表示无可比较谱对，不用于额外筛除。samples 目录下可查逐采集批筛、空白及候选证据。自动结果尚未经人工复核。

1. 如需逐峰改级，将 UTF-8 CSV 路径填入 PEAK_DECISIONS。表头为 采集、峰编号、InChIKey、决定，分别对应 sample_id、feature_id、结构键及 Level 2 或排除。使用当前运行的编号。用 resume 生成 peak_review.xlsx。
2. 从最新表的 Review 工作表填写判断，取值为保留、暂缓归属、排除。将通过谱对列保留为文本，另存为 UTF-8 CSV。配置 GROUP_DECISIONS，保留已采用的逐峰配置，用 resume 生成 reviewed.xlsx。只纳入明确保留的 Level 3 组。已有复核文件请先另存移走再更新。
3. 没有人工决定时将两项保持为 None。不要直接套用其他批次的峰编号。

## 测试

在项目根目录运行 `python -B -m unittest discover -s tests`。运行筛查时保留 Python 断言。
