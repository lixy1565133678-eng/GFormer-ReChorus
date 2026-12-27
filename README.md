# GFormer 推荐算法的 ReChorus CPU 适配复现

课程作业，李昕祎，24334072。以推荐系统隐式反馈 Top-K 排序为任务，
将 SIGIR 2023 的 GFormer 作者模型接入 ReChorus，与框架内 LightGCN、BUIR 比较。

这是基于作者代码的适配复现。请同时阅读 [IMPLEMENTATION.md](IMPLEMENTATION.md) 中的来源、损失和已知偏差。
GFormer 与两种基线均在两个数据集、三个随机种子上运行，18 次主实验和 2 次探索性消融的真实结果与日志已保存在 `results/`。

## 目录

- `ReChorus/src/models/general/GFormer.py`：框架模型接口、训练目标、图和 anchor 管理。
- `ReChorus/src/models/general/gformer_core.py`：作者核心模块的 CPU 适配。
- `ReChorus/src/helpers/CourseRunner.py`：共享全批量更新预算的 Runner。
- `ReChorus/src/models/general/LightGCN.py`：框架基线，改为可在 CPU 使用的图 buffer。
- `ReChorus/src/models/general/BUIR.py`：框架原基线，保持正例自举与 EMA 目标。
- `run_experiments.py`：数据、种子、模型循环、dev 选轮、最终 test、记录。
- `tests/`：图数据边界、梯度、checkpoint、位置变换、指标和消融检查。
- `data_audit.json`、`source_manifest.json`：数据统计与来源版本。

## 安装

建议使用独立 Python 环境。当前实测是 Windows/Python 3.13.7，CPU PyTorch。
新机器的 PyTorch wheel 是否适配，请以 [PyTorch 官方安装器](https://pytorch.org/get-started/locally/) 为准；不需要 CUDA。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-course.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

实际运行依赖版本见 `environment-lock.txt`。上游 `ReChorus/requirements.txt` 为历史参考，包含 conda/标准库条目，不应直接用作本作业 pip 安装清单。

## 数据

已包含 `ReChorus/data/Grocery_and_Gourmet_Food/` 与 `ReChorus/data/ML_1MTOPK/` 的 train/dev/test。
虽后缀为 csv，分隔符实际为制表符。ID 从1开始，0为占位。请保留 MovieLens 原始说明文件。
不要把两个数据集的训练、验证、测试混合后重新生成图。

## 重跑主实验

在当前 README 所在目录执行：

```powershell
python run_experiments.py --models GFormer LightGCN BUIR --seeds 0 1 2 --epochs 60 --out experiments/reproduce
```

默认使用全部训练正交互、embedding16、GCN2层、lr=.01、每轮一次更新、最多60轮、patience15、4线程。
指标是固定候选 HR@10/20 与 NDCG@10/20；只用验证 NDCG@20 选 checkpoint，再评估测试集。
这与原论文数据、分母和 minibatch 预算不同，请勿把本项目数值与论文原表直接比较。

结果已有且配置相同时会跳过；不同配置请换 `--out`。一次读取一个模型一个种子，不需 GPU。
默认完整命令会运行18次；首次可用 `--models GFormer --datasets Grocery_and_Gourmet_Food --seeds 0 --epochs 2 --out experiments/check` 验证环境。

## 消融

```powershell
python run_experiments.py --models GFormer --ablation random_mask --seeds 0 1 2 --epochs 60 --out experiments/ablation
python run_experiments.py --models GFormer --ablation no_position --seeds 0 1 2 --epochs 60 --out experiments/ablation
```

`random_mask` 用均匀边权替代依据权重；`no_position` 同时移除发现与编码分支的位置注入。
分析应以本地附带的实际运行日志为准，未运行配置不能补造结果。

提交包实际附带的探索性消融为 Amazon、seed=0 的上述两个变体，运行 `python run_ablations.py` 可重跑。
上面的多种子、双数据集命令是扩展验证方案，不表示这些扩展消融已经执行。

## 结果分析与报告

在当前 README 所在目录执行：

```powershell
# 汇总已附带的 18 次主实验和 2 次消融，并重新画图
python analyze_results.py
```

该脚本默认读取本仓库内 `results/main/`、`results/ablation/` 的实验记录，输出
`results_summary.json` 和 `figures/`。已附带日志不含模型权重；训练后产生的 best.pt
保存在你指定的 `--out` 目录中，.gitignore 默认不上传权重。

如重新运行完整实验，请先完成主实验和 Amazon 的两个消融，再统一分析：

```powershell
python run_experiments.py --out experiments/main
python run_ablations.py
python analyze_results.py --input experiments
```

`results/` 是原始作业结果，`experiments/` 是你本地重新运行的结果，两者用途明确。
分析脚本需完整的 18 次主实验和两个消融记录，不能直接分析仅训练两轮的小测试。

可选绘图和报告依赖安装方式：

```powershell
python -m pip install -r requirements-report.txt
```

`python build_report.py` 从本仓库的 `report_content.json` 生成 PDF 和 HTML。
Windows 版本使用系统宋体。上传代码后，可在该 JSON 中填入真实仓库地址再重新生成报告。
仅重新训练或画图不会自动改写报告中的数字；如实验配置改变，应同步更新报告内容。

## 文献与许可证

- Li et al., Graph Transformer for Recommendation, SIGIR 2023, DOI: 10.1145/3539618.3591723。
- He et al., LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation, SIGIR 2020, DOI: 10.1145/3397271.3401063。
- Lee et al., Bootstrapping User and Item Representations for One-Class Collaborative Filtering, SIGIR 2021, DOI: 10.1145/3404835.3462935。
- Li et al., ReChorus2.0: A Modular and Task-Flexible Recommendation Library, RecSys 2024。

ReChorus 原许可证在 `ReChorus/LICENSE`，GFormer 原许可证在 `third_party/GFormer-LICENSE.txt`。
自定义集成文件和更改说明已明确列出。上传时，将本文件所在文件夹的内容作为仓库根目录，
使 README.md、run_experiments.py 和 ReChorus/ 直接出现在仓库首页。
本次只整理本地代码包，没有自动创建或上传远程仓库。
