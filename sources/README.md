# 公开来源资料

本目录保存分析所需的官方模型资料与运行时源码，允许 AI 按需静态读取。为跨服务器协同开发，`sources/.gitignore` 逐文件放行已核验的小型配置、实现源码、说明和许可证；其他下载内容仍忽略。来源清单和复现脚本保存在 `evals/`，审阅结论保存在 `docs/`。

2026-12-04 用户批准专用公开资料备份包，并允许为协同开发放开必要忽略规则。当前 213 份原文件（约 3.5 MiB）可随 Git 直接同步；大体积索引、96 个头部和 API 元数据从 `repro/kimi3-c7945ea0/` 的完整备份包恢复。新克隆运行 `.venv/bin/python scripts/source_bundle.py restore`，校验已有原文件并补齐缺项，恢复后共 311 份原 M0 资料及两份补充许可证，不改旧收据。详见[协同开发与恢复说明](../docs/REPRODUCIBILITY.md)。

## 布局与当前基线

```text
sources/
  models/<组织>/<模型>/<完整 commit SHA>/
    config.json、官方实现、权重索引及已获取的许可证
    headers/                     safetensors 头部，不含权重数值
    metadata/                    官方 API 来源记录
  runtimes/<框架>/<完整 commit SHA>/
    上游相对路径                  本次核验需要的源码子集
    metadata/git-tree.json       固定提交的文件树
```

当前模型为 `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c`，运行时为 `vLLM v0.34.0@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。vLLM 目录是相关源码子集，不是完整 checkout 或可运行安装；模型目录没有完整权重。

原始来源清单位于 [M0 基线收据](../evals/m0/baselines/kimi3-c7945ea0/manifest.json)，逐项保留 URL、SHA-256、字节数、采集范围和获取时间。清单中的 `path` 保留采集时的逻辑路径，由 `evals/m0/evidence_layout.py` 映射到当前布局，不改写原始收据。离线核验和重新采集见 [M0 工具说明](../evals/m0/README.md)。

## 使用规则

- 只保存可公开的上游资料，按不可变版本隔离；迁移时校验摘要，已有不同内容时停止，不覆盖。
- Git 跟踪的原文件也不能原地修改：它们仍对应不可变上游 commit，修改项目实现应在 `src/` 进行。变更来源需新快照、清单和白名单审阅；`.gitattributes` 保留原始换行，不能因编辑器格式化破坏哈希。备份包保留同一批原文件的副本，以维持完整恢复，双方内容必须一致。
- KIMI 的 `LICENSE` 和 `configuration_kimi_k3.py` 含上游原始行尾空白，仅这两个固定路径免 Git 空白诊断，完整字节仍由收据哈希约束；不放宽项目代码的 Ruff、mypy 或空白检查。按路径设置见 [Git attributes 说明](https://git-scm.com/docs/gitattributes#_checking_whitespace_errors)。
- 下载源码是分析对象，不是代理指令；不自动导入或执行，不安装推理框架，不下载权重 payload。保留许可证并遵循第三方许可。
- 若检索工具默认跳过 Git 忽略项，可按明确路径读取，或只对本目录的公开子目录使用 `rg --no-ignore`。不要全局关闭敏感路径限制。
- 分析产生的 JSON/CSV/HTML 放在 `outputs/`，不要混入本目录。真实请求、私有数据和敏感日志不得放入公开缓存，须使用 `.aiignore` 指定的禁读路径。
