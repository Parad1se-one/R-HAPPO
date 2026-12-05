# R-HAPPO

[English](README.md) | 简体中文

**Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization**

根森林异构智能体近端策略优化。

论文 **Not Every Predecessor Matters: Ancestor-Conditioned Sequential Policy Optimization** 的官方实现，已被 **AAAI 2027 Main Technical Track（主会技术轨道）**录用。

作者：Linyi Wang、Ziao Qiu、Jia Ma、Yichao Zhang、Jihong Guan、Lingcheng Liu、Lingrui Chen。
共同通讯作者：Yichao Zhang、Jihong Guan（同济大学）。

[中文交互展示](demo/index.html) · [English showcase](demo/index.en.html) · [OpenReview 录用论文页](https://openreview.net/forum?id=HvrqG8mKZY)

在根森林依赖先验下，R-HAPPO 采样合法的拓扑更新顺序，并保留祖先智能体的重要性比率。一般 DAG 工具实现共同影响安全集合（co-influence safe set）。理想局部替代目标的保证、实际裁剪边界及基准实验与代码的对应关系，见[论文—代码映射](docs/PAPER_MAP.md)。

## 交互式研究展示

克隆或下载仓库后，在浏览器中打开 [`demo/index.html`](demo/index.html) 或[英文版本](demo/index.en.html)，即可离线探索更新依赖图、精确边缘化模型和十类实验结果。

展示页的构建器直接读取仓库中的数值证据与图配置。各类结果标明统计口径和来源路径，支持导出本页全部展示数据及 SHA-256 溯源信息。中英文切换会保留当前实验、图更新顺序和控件设置；两个页面内嵌同一份科学数据，均可离线运行。

```bash
python scripts/build_demo.py --check
node demo/verify.mjs
```

查看[展示模块维护与浏览器验收说明](demo/README.md)。独立页面也可嵌入多机器人研究展示平台，或作为静态网页部署。

## 安装与验证

使用 Python 3.10–3.12，通过完整源码仓库安装；发布验收使用 Python 3.12：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m rhappo verify
python -m rhappo list
```

验证器会重建已保存的数值汇总，并核对证据清单。核心测试覆盖图结构逻辑与有限动作空间中的精确恒等式。训练相关测试需要额外安装 `.[training]`；运行模拟器实验还需单独安装对应环境。

发布方式为代码与数据源码包／源码仓库配合可编辑安装。根目录下的 `configs/`、`data/` 和 `external/` 提供实验资源，安装时请使用完整源码包。独立 wheel 包的资源范围不包含这些根目录资源。

## 统一实验接口

```bash
# 查看论文实验及其实际生效的配置。
python -m rhappo show smac27m
python -m rhappo run smac27m --method rhappo --seed 1

# 显式执行训练，并写入新的运行目录。
python -m rhappo run smac27m --method rhappo --seed 1 \
  --cuda --execute --output outputs/smac27m/rhappo_seed1
```

`configs/experiments.json` 是实验索引。共享设置统一继承，任务与优化器的特定参数显式列出。`run` 默认输出运行计划。实际执行时，每次运行记录解析配置、实际生效配置、配置摘要、运行时版本、实际完成步数与终止状态；中断或失败的运行也保留状态回执。

`paper` 配置方案将各项结果绑定到论文实验使用的配置。`unified` 配置方案将主地图 27m 的优化与 rollout 设置应用于 HAPPO/R-HAPPO 的 SMAC 和 MuJoCo 任务，并单独记录新的复现实验：

```bash
python -m rhappo run walker2d --method rhappo --seed 1 --profile unified
```

MA-MuJoCo 保留归档任务别名 `Ant-v2`、`Walker2d-v2` 和 `HalfCheetah-v2`。发布版兼容管线实际执行对应的 Gymnasium v5 环境，运行计划与回执同时记录请求 ID 和实际生效 ID。历史软件栈与新运行的版本信息分别记录。

## 论文结果参考

| SMAC 27m 对照组 | 随机种子 | 基础方法 IQM [95% CI] | 限制版本 IQM [95% CI] |
| --- | --- | --- | --- |
| HAPPO / R-HAPPO | 1–10 | .549 [.409, .598] | .719 [.690, .764] |
| clip-HAPPO / R-clip-HAPPO | 1–5 | .717 [.671, .746] | .679 [.542, .775] |
| A2PO / R-A2PO | 1–5 | .865 [.620, .932] | .911 [.750, .979] |

十种子的描述性汇总保留探索性与冻结队列标签。同顺序对照、边界地图、连续控制轨迹、图结构／顺序消融及补充机制研究分别设置证据条目。足球实验采用原生胜率，分别标记“跨种子均值的时间峰值”和“固定端点”两种指标。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `rhappo/` | 算法、环境适配器、运行器、受控研究与命令行接口 |
| `configs/` | 论文实验索引与共享默认设置 |
| `rhappo/configs/dags/` | 固定的图结构配置 |
| `data/` | 按论文实验分组的数值证据 |
| `demo/` | 离线交互展示、生成数据与可编辑源文件 |
| `scripts/` | 精确审计与主任务结果重建工具 |
| `tests/` | 数值、配置、接口及运行器测试 |
| `docs/` | 复现说明与论文—代码映射 |
| `provenance/` | 来源映射、冻结协议与证据哈希 |
| `external/` | HARL、官方 A2PO，以及固定版本的 GRF_MARL 集成覆盖层，均保留原始许可证 |

[复现说明](docs/REPRODUCING.md) · [论文—代码映射](docs/PAPER_MAP.md) · [命名与接口](docs/NAMING.md) · [维护指南](docs/MAINTAINING.md) · [许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)

## 许可证与论文材料

原创软件、展示页代码和数值材料采用 [MIT 许可证](LICENSE)。第三方组件保留各自的许可证，见[第三方声明](THIRD_PARTY_NOTICES.md)。

首次公开仓库提供算法实现、实验设置、数值证据、复现工具与双语展示。论文 PDF 和 LaTeX 源码单独维护；已签署的版权表及私人事务材料保留在论文发布工作区。相关论文采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，其发布文件将在作者确认后另行添加。录用论文页面见上方 OpenReview 链接。

模拟器资源，以及完整的历史大型任务检查点与 rollout 缓冲区归档，需单独安装或获取。仓库包含验证器使用的数值证据与紧凑受控策略参数。
