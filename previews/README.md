# KIMI Decode 审阅报告

此目录只交付选定的非敏感报告，供两台服务器通过 GitHub 同步并离线审阅。当前入口为 [kimi3-decode.html](kimi3-decode.html)，是 M3 B 报告的原字节副本，不是自动跟随代码更新的页面。

## 在服务器 A 打开

当前服务器提交并推送后，先保存并处理 A 上的本地修改，再在对应任务分支、仓库根目录执行：

```bash
git pull --ff-only
sha256sum -c previews/SHA256SUMS
```

校验显示 `OK` 后，用浏览器打开 `previews/kimi3-decode.html`。无需 Python、模型缓存、额外 JSON/CSV 或 Web 服务。若 A 无图形桌面，只下载此 HTML 到有浏览器的机器；GitHub 文件页不会直接运行这个交互报告。

HTML 内嵌完整分析数据，支持离线下载原始 JSON/CSV。根目录 `.gitignore` 仅放行本 HTML、本说明和 `SHA256SUMS`；不放行整批输出、私有数据、截图或任意新增报告。

## 当前审阅版本

| 项目 | 值 |
| --- | --- |
| 交付日期 | 2026-12-04 |
| 对应实现版本 | `57546877230da4770156b1903382d6ce5f885dd8`，提交标题 M3 B |
| 原报告 | `outputs/m3b/kimi3_decode_m3b/report.html` |
| 原导出清单 | `outputs/m3b/kimi3_decode_m3b/export_manifest.json`，仅保存在生成端，不是浏览依赖 |
| 原始分析 | `outputs/m2c3/kimi3_decode.json`，C3 部分 Artifact |
| 模型 | `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c` |
| 静态运行时参照 | vLLM v0.34.0，`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| 场景 | 文本 Decode，B=1，单步当前 token=1，历史 S=4096，greedy/argmax |
| 目标速度 | 单请求 20 Token/s，仅本次演示输入，不是产品默认值或实测性能 |
| 分析计划 | `kimi3.decode.vllm_0_34_0.latent_mla` |
| 展示和导出格式 | `m3-view-2-experimental` / `m3-export-2-experimental` |
| 契约和公式 | `0.1.0-draft.1` / `m2-resource-1` |
| HTML 大小 | 17414994 B，约 16.6 MiB |
| HTML SHA-256 | `887352aaeb3d2f656067b94dd3dd25219f2c3f7a852526dd736c0e28bb452179` |
| 原始分析 SHA-256 | `e13f5ef2734d29241e73c09e608fb92046a454806ea225b2075417d5e44dd692` |
| 模板 SHA-256 | `26eb93ec95c56bb0ffbbd8eb4964b8dc5c3128293065441f21c2c5ab277355f7` |

实现版本用于追溯当前 C3 分析及 M3 B 导出代码，不是本次新增预览文件的提交号。实际交接以包含本目录的提交为准。内容迁移没有修改模型数值、布局或渲染源码。

报告保留 `partial / not_verified`、未知容量/流量及未核验算子；不合并 C4 独立审计值，不输出完整硬件选型或预测时延。2026-12-04 的 [M3 C 验收](../docs/M3C_ACCEPTANCE.md)已复验该哈希，重新导出至 `outputs/m3c/kimi3_decode_m3c/` 后字节不变，因此本次不替换 HTML 或校验摘要。请按[人工审阅指南](../docs/M3C_REVIEW_GUIDE.md)查看节点、数值和截图索引；人工图审及模型语义/资源缺口仍未关闭。

## 更新下一份报告

1. 在新的 `outputs/` 目录生成并检查报告，保留旧分析，不让导出器覆盖不同内容。确认报告不含真实请求、私有输入或凭据。
2. 对照该目录的 `export_manifest.json` 核验 HTML 字节数和 SHA-256，完成相应功能检查后，原样复制选定 HTML 到 `previews/kimi3-decode.html`。不要手工编辑内嵌数据或重写 HTML。
3. 同次更新本说明的代码版本、场景、来源、大小、哈希、限制与核验范围。将 `sha256sum previews/kimi3-decode.html` 输出的一行更新到 `previews/SHA256SUMS`，不要沿用旧哈希。
4. 在仓库根目录运行 `sha256sum -c previews/SHA256SUMS` 和 `make check`，审阅差异、记录工作日志后，将 HTML、说明、摘要一并提交并推送至任务分支。A 拉取并校验后查看。

代码更新或执行导出不会自动替换本目录；只有交付审阅版本才更新。不把大 JSON/CSV 另行搬入 Git。固定名称仍会累积历史体积，报告频繁增长时另行评审 Release 附件交付；本流程不自动发布、不改写历史。

## 旧 temp 文件的去向

两份旧预览在移除前已核对 SHA-256，并在本机保留内容完全相同的原始输出：

| 原路径 | 保留副本 | SHA-256 |
| --- | --- | --- |
| `temp/report.html` | `outputs/m3/kimi3_decode_m3a/report.html` | `fff171050e4e315ff8a810148f5b8a0071f8f7801e342dda7ff8e0cd336df105` |
| `temp/kimi3_decode_m3a_arrows.html` | `outputs/m3/kimi3_decode_m3a_arrows.html` | `671f1ea56650254c906d28e0a77fca068039f641a6616ccf4bb66276166b790a` |

这些 `outputs/` 副本不随 Git 同步，但旧文件也仍在已有 Git 历史中，必要时可从旧提交取回。此次只移除 `temp/` 的重复副本，不删除原分析，不清除历史；当前对外交接统一使用上面的 M3 B 入口。
