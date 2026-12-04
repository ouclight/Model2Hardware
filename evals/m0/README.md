# KIMI 3 M0 核验工具

本目录仅用于静态基线核验，不是产品快照接口、模型适配器或正式数据 schema。核验结论见 [M0 基线](../../docs/M0_KIMI3_BASELINE.md)。脚本只使用 Python 标准库，网络采集不导入远程源码，不请求权重 payload。

## 本地目录与离线核验

公开来源资料在 `sources/models/moonshotai/Kimi-K3/<commit>/` 和 `sources/runtimes/vllm/<commit>/`；原始收据在 `evals/m0/baselines/kimi3-c7945ea0/manifest.json`。清单中的逻辑路径由 `evidence_layout.py` 解析，清单字节与原始采集记录保持一致，不是新的产品 schema。目录规则见 [公开来源资料](../../sources/README.md)。

在仓库根目录执行以下命令；已有缓存时不需要联网或依赖临时目录：

```bash
.venv/bin/python evals/m0/collect_kimi3.py \
  --directory evals/m0/baselines/kimi3-c7945ea0 --sources-root sources --verify
.venv/bin/python evals/m0/inspect_kimi3.py \
  --directory evals/m0/baselines/kimi3-c7945ea0 --sources-root sources \
  --report-directory outputs/m0/kimi3-c7945ea0
.venv/bin/python -m unittest discover -s evals/m0 -p 'test_*.py' -v
```

核验脚本会重写指定目录下同名的五个分析文件；如需保留先前分析结果，使用新的 `--report-directory`。来源缓存中已核验的小型配置/源码/许可按 `sources/.gitignore` 白名单入库，大体积元数据由 `repro/` 包恢复；`outputs/` 分析产物不提交 Git。来源收据和复现工具入库。允许 AI 读取非敏感分析结果；`outputs/private/`、私有输入和密钥等仍禁止读取。

## 新环境采集与归档

Git clone 带白名单中的小型来源原文件，但不带大索引/头部/API 工作缓存；恢复当前基线时运行 `.venv/bin/python scripts/source_bundle.py restore`，由 `repro/` 公开备份包校验已有文件并补齐资料，见[协同开发与恢复说明](../../docs/REPRODUCIBILITY.md)。这样保留旧 API JSON 与原始收据的字节一致性。

需要新的来源观测而非重放旧基线时，再在新临时目录采集以下固定版本，静态审阅后归档。收据包含获取时间和可能变化的 API 统计字段，新采集应使用新的收据目录，不能覆盖历史收据。

```bash
m0_evidence_dir=$(mktemp -d /tmp/model2hardware-m0-XXXXXX)
.venv/bin/python evals/m0/collect_kimi3.py --directory "$m0_evidence_dir" \
  --revision c7945ea0e737dcaddd22c68ddb7639b1407c081c --headers all
.venv/bin/python evals/m0/collect_kimi3.py --directory "$m0_evidence_dir" \
  --supplement-runtime \
  vllm/transformers_utils/configs/kimi_linear.py \
  vllm/model_executor/layers/mamba/mamba_utils.py \
  vllm/model_executor/layers/activation.py \
  vllm/model_executor/layers/mamba/ops/causal_conv1d.py \
  vllm/third_party/flash_linear_attention/ops/op.py \
  vllm/config/cache.py
.venv/bin/python evals/m0/collect_kimi3.py --directory "$m0_evidence_dir" --verify
mkdir -p evals/m0/baselines
m0_receipt_dir=$(mktemp -d evals/m0/baselines/kimi3-reacquired-XXXXXX)
.venv/bin/python evals/m0/stage_kimi3.py --directory "$m0_evidence_dir" \
  --sources-root sources --receipt-directory "$m0_receipt_dir"
.venv/bin/python evals/m0/inspect_kimi3.py --directory "$m0_receipt_dir" \
  --sources-root sources --report-directory outputs/m0/kimi3-reacquired
```

`--revision main` 用于重新发现版本；重放模型分析须使用上面的完整 SHA。新版本必须重新审阅；脚本中的构造规则只针对已审阅的 KIMI 3 基线，不承诺支持任意新配置。重新采集的收据哈希不一定相同，不应将其误判为模型数值变化；已有完整缓存优先使用离线命令。

`stage_kimi3.py` 仅复制收据登记的文件，拒绝不同内容覆盖和符号链接，不删除原目录，也不复制临时调试文件或旧分析产物。同一缓存重复归档不改写已有相同文件。如果已有缓存的 API 记录与新采集不同，先保留两份收据和临时证据进行审阅，使用另一个空的 `--sources-root` 保存新观测，不直接覆盖原缓存。

采集约 142 MB 公开元数据和源码，其中索引约 60 MB、96 个头部约 76 MB；不下载约 1.56 TB 的权重内容。单次文件大小、头部大小及 HTTP Range 均有上限检查。服务器未返回严格的 206/Content-Range 时，在读取响应 body 前拒绝，不自动退回完整下载。采集缺口写入清单；有缺口或 shape/摘要不符时不得将结果视为完整通过。

`--verify` 只校验已下载文件与收据的一致性；`inspect_kimi3.py` 另外检查上游模型 Git/LFS 摘要、vLLM Git blob、分片索引、Tensor 字节和专家 shape。权重头部没有权重数值，不可验证完整权重 payload 的 LFS 哈希，也不可验证真实生成结果。

## 产物

| 文件 | 用途 |
| --- | --- |
| `evals/m0/baselines/<基线>/manifest.json` | 来源、固定 revision、文件 SHA-256、Range 范围、获取缺口 |
| `sources/models/.../metadata/model_metadata.json` | 官方固定提交的文件摘要与长度信息；API 中的统计字段不参与资源计算 |
| `outputs/m0/<分析>/audit.json` | 检查结果、checkpoint 字节、分层计数、显式存储差异 |
| `outputs/m0/<分析>/parameters.json` | 原始 text_config 字段，不擅自补默认值 |
| `outputs/m0/<分析>/layers.csv` | 源码下标、展示层号、注意力/FFN 类型和 AttnRes 块边界 |
| `outputs/m0/<分析>/tensor_samples.json` | 代表层的原始 shape/dtype/字节；全量检查不只基于样本 |
| `outputs/m0/<分析>/source_symbols.json` | 用 AST 读取的官方类/函数位置；未执行这些源码 |

来源清单可含获取时间，数值产物不含随机数和时间戳；对同一已保存证据重复离线检查，应产生相同的分析文件。新采集的报告会引用新的收据哈希，需要将来源记录变化与数值变化分开比较。

首次 M0 核验使用 Python 3.13.13；2026-11-30 已用项目 `.venv` 的 Python 3.12.14 重跑来源/元数据核验及测试，五个分析文件与原报告逐字节一致。新环境先按 `docs/DEVELOPMENT.md` 建立 `.venv`，也可通过 `make preflight` 统一验证。本目录不安装推理框架、GPU 依赖、模型权重或新的产品依赖。
