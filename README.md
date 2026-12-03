# Model2Hardware

首版目标：KIMI 3 文本 Decode 的层次化语义运算图与体系结构级资源需求分析。

M1-D01～D06 已确认执行，M2 C 已实现逻辑计算量核算，并接入固定权重索引与 96 个分片头部，关联到运算图权重。C 第三批进一步记录运行时布局/物化条件，核算部分显式 FP32 参数容量和必要逻辑读取；可选副本、未选择的后端/精度以及完整读写与临时峰值仍未闭合。契约仍为 `0.1.0-draft.1`，JSON/CSV 保留不完整总量与已知小计；B/C 完整验收、需求计算和 Web 界面尚未完成。

[M1 分析规格与已确认决策](docs/M1_ANALYSIS_SPEC.md)说明场景、公式、契约边界；[本地开发说明](docs/DEVELOPMENT.md)提供安装和测试命令。已有开发环境可先运行：

```bash
.venv/bin/python -m model2hardware validate tests/fixtures/synthetic_decode.json --output outputs/m1/synthetic_decode.json
```

开发检查统一使用 `make check`；M2 前完整离线预检使用 `make preflight`（Python/依赖、测试、静态检查、M0 来源与元数据）。命令固定使用仓库 `.venv`，不受当前 Conda 激活状态影响。

有固定公开来源缓存时，可运行 M2 部分分析；`20` 只是显式演示目标：

```bash
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --output outputs/m2c3/kimi3_decode.json --nodes-csv outputs/m2c3/kimi3_decode.nodes.csv
```

返回 `status=partial` 是预期结果，不是完整模型已验收。新路径避免覆盖已有 M2 A/B/C 产物；权重和运行时布局审计 JSON/CSV 的生成方法见开发说明。[M2 实施规格](docs/M2_MODEL_ANALYSIS_SPEC.md)列出算子表达范围、资源公式、独立数值检查与剩余核验关口。

[首版开发方案与开发条件评估](docs/MVP_DEVELOPMENT_PLAN.md)包含范围、模块设计、实施里程碑、验收标准和待核验事项。

[M3 交互与离线导出规格](docs/M3_INTERACTION_EXPORT_SPEC.md)中的建议已采纳，D01～D06、只读层级图、节点详情、大图加载、离线一致性及验收清单成为执行基线；下一步为 M3 A 数据与导出骨架。当前未实现 Web/HTML，也未改变现有契约或安装新依赖。

[M0 核验与复现](evals/m0/README.md)说明 KIMI 3 固定快照的采集、离线检查与结果路径。[公开来源资料](sources/README.md)存放目录与 `outputs/` 分离：原始缓存和分析产物不入 Git，来源清单和工具入库。
