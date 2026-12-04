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

[M3 B 离线交互](docs/M3B_INTERACTION_SPEC.md)已实现：层级树、层号跳转、全局检索、带方向的依赖图、缩放/平移、浏览历史与分类详情。沿用 M3 A 独立导出脚本，不改变现有产品 CLI 或契约。按用户决定，本次不实现本地 HTTP 服务。

```bash
.venv/bin/python scripts/export_m3.py outputs/m2c3/kimi3_decode.json --output-dir outputs/m3b/kimi3_decode_m3b
```

随后用浏览器打开输出目录中的 `report.html`，远程 SSH 用户可只下载这一文件到本机。无需服务器或网络；可保存完整 HTML、下载原始 JSON/CSV。界面保留 `partial / not_verified`，不代表全模型语义或人工图形验收完成；详见[交互与导出规格](docs/M3_INTERACTION_EXPORT_SPEC.md)。

最新报告为 `outputs/m3b/kimi3_decode_m3b/report.html`。旧 M3 A 报告及中间调试包保留，修改代码后须向新目录重新导出才会更新画面。完整 M3 C 交付核验与人工图审仍待完成。

[M0 核验与复现](evals/m0/README.md)说明 KIMI 3 固定快照的采集、离线检查与结果路径。[公开来源资料](sources/README.md)存放目录与 `outputs/` 分离：原始缓存和分析产物不入 Git，来源清单和工具入库。
