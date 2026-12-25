# 跨服务器协同开发与环境恢复

C22：`evals/m2/native_boundary_sources.json` 登记 3 份固定源码及复用 LICENSE，白名单 291。CUDA sum/binding 无逐文件 SPDX，按仓库 Apache-2.0 LICENSE 单独核对并保留原字节；其他来源规则不变。恢复旧包后运行 `scripts/native_boundary_sources.py`（用 `.venv/bin/python`），仅缺项显式 `--fetch`；旧包/收据不改。

C21 补充 `evals/m2/reduction_sources.json`：两份固定归约/量化辅助源码及复用 LICENSE，白名单 288 项。恢复旧包后 `.venv/bin/python scripts/reduction_sources.py` 离线核验，缺项才显式 `--fetch`；旧包/收据不改。

C20 补充来源：`evals/m2/prepare_finalize_sources.json` 登记 5 份固定源码与复用 LICENSE，白名单累计 286 项。恢复旧包后运行 `.venv/bin/python scripts/prepare_finalize_sources.py`；缺项时显式 `--fetch`。不安装上游或改旧来源包。

C19 补充来源：`evals/m2/remaining_expert_sources.json` 登记固定 Marlin/Humming 两份源码及复用 LICENSE。白名单共 281 项；旧包不变。恢复旧包后执行 `.venv/bin/python scripts/remaining_expert_sources.py` 离线核验，仅缺失时显式 `--fetch`。不安装或执行上游框架。

目标是两台服务器能以已提交版本为交接点，接续同一开发任务，并复现同一分析链路。同步开发代码、规格与工作日志、非敏感场景/测试基线、依赖版本、固定模型资料及精选审阅 HTML。用户已于 2026-12-04 批准公开资料备份与依赖快照，并批准用受控 `previews/` 交付可在服务器 A 直接查看的报告。

服务器 A 暂按可联网的 Linux x86_64 准备。首次需要 `git clone`，已有克隆才使用 `git pull --ff-only`。只查看精选 HTML 时，拉取后可直接用浏览器打开；接续开发或重算分析时，仍需安装 Python、重建虚拟环境、恢复来源并验收，Git 不会自动安装环境。

这不是整机镜像：不包含操作系统、全局 Conda、CUDA、IDE/AI 工具账号、SSH 凭据或历史输出目录。当前开发不需要 GPU、PyTorch、可运行的 vLLM 或完整模型权重。服务器 A 尚未实机验收；不同 OS、架构或 Python 二进制构建需重新核验。

## 哪些文件进入 GitHub

| 类别 | 提交内容 | 恢复用途 |
| --- | --- | --- |
| 项目代码 | `src/`、`scripts/`、`tests/`、`evals/`、`catalog/` 及已有报告/绘图代码 | 实现、测试、公式与开发入口 |
| 工程与协作 | `pyproject.toml`、`Makefile`、`.vscode/settings.json`、`.gitignore`、`.aiignore`、`.gitattributes`、`AGENTS.md`、`AI_WORKLOG.md`、`README.md`、`docs/` | 安装、检查、已确认决策与交接 |
| 参考资料 | 根目录两份参考 HTML、`sources/README.md`、M0 来源清单、M2 profile | 设计参考和不可变来源身份；参考图不是模型事实依据 |
| 环境快照 | `repro/environment.json`、`repro/requirements-*.txt` | 记录当前系统/工具与全部已安装 Python 包版本 |
| 可直接审阅的上游资料 | `sources/.gitignore` 白名单中的 213 份配置/官方实现/vLLM 源码/说明/许可证 | 约 3.5 MiB，随 Git 原样同步，可直接浏览与比较；不能原地改写固定快照 |
| 公开来源备份 | `repro/kimi3-c7945ea0/sources.zip`、`bundle.json`、`repro/licenses/` | 离线恢复原始配置、官方实现、索引、96 个权重头部、API 元数据及运行时源码子集 |
| 精选审阅报告 | `previews/kimi3-decode.html`、`previews/README.md`、`previews/SHA256SUMS` | 在 A 直接离线浏览；当前 HTML 约 16.6 MiB，不另同步整批输出 |

继续排除 `.venv/`、`.browser-venv/`、`sources/` 中未列入白名单的文件、`outputs/`、`repro/local/`、`.local-tools/`、缓存、wheel 下载、浏览器二进制、完整权重和所有敏感路径。不要用 `git add -f` 绕过规则。完整备份包有意保留已直接同步原文件的副本，以维持原哈希与独立恢复能力；不是两套可各自修改的来源。

报告交接已从 `temp/` 改为受控 `previews/`。移除的两份旧 HTML 均已与本机 `outputs/m3/` 中的副本核对一致，恢复路径见 [预览说明](../previews/README.md)。删除须随本次变更提交后才会在 A 生效；未改写历史，旧提交中的报告仍可恢复。除明确批准的精选报告外，不得把生成物搬到其他目录规避 `outputs/` 规则。

## C7 补充来源恢复

2026-12-07 新增 18 份同一 vLLM commit 的公开源码（549399 B），当前白名单共 231 份；原 Apache-2.0 LICENSE 复用。[补充收据](../evals/m2/kda_producer_sources.json)逐项登记 URL、大小、SHA-256 和 Git blob SHA-1；原字节和版权/SPDX 保留。原 313 项备份包、M0 收据和许可收据不重写，新增文件不在旧 zip 内。

新克隆先运行既有 `scripts/source_bundle.py restore`，再运行 `.venv/bin/python scripts/kda_producer_sources.py`。正常 Git 同步含这 18 份文件，无需联网；仅缺文件时显式加 `--fetch` 从固定 commit 恢复，不覆盖不同内容。校验依赖已恢复的原 Git tree，不接受漂移的 main 或任意路径。不得执行或安装上游文件。本文件原有 213 项/449 项测试等数字为 12 月 4 日历史记录，C7 当前范围以本节为准。

## C8 补充来源恢复

2026-12-08 C8 收尾，在 C7 之上新增 10 份同 commit 的公开源码（319423 B），当前逐文件白名单共 241 份；独立 [activation_sources.json](../evals/m2/activation_sources.json) 共登记 11 项（含原 LICENSE），原 M0/C7 收据和来源包不变。Python 文件保留 Apache-2.0 SPDX；`csrc/kimi_k3/attn_res_kernel.cu` 没有 SPDX，保留其 NVIDIA 版权头，以原仓库 Apache-2.0 LICENSE 为许可依据，收据单独说明，不给原文件补写许可证头。

恢复原来源包后运行 `.venv/bin/python scripts/activation_sources.py`；正常 Git 同步无需联网，仅缺文件时显式加 `--fetch` 从固定 blob 恢复。新资料不在旧 zip 内，不能以只还原旧 zip 就视为 C8 来源已齐全；校验失败不覆盖已有不同内容，不执行或安装下载源码。以下旧 213 项及前节 231 项均为历史批次范围，当前以本节及逐文件白名单为准。

## C9 补充来源恢复

2026-12-08：新增 3 份同 commit 的公开实现（107651 B），独立 [attnres_sources.json](../evals/m2/attnres_sources.json) 含 4 项（含原 LICENSE）；保留 Apache-2.0 SPDX 与原字节。当前逐文件白名单共 244 项，原 213/C7 231/C8 241 项是历史范围，原收据及 zip 均不变。

恢复原来源包并取得 Git 中的补充源码后，运行 `.venv/bin/python scripts/attnres_sources.py` 离线验证；仅缺失时显式 `--fetch` 按固定 Git tree/blob/SHA-256 恢复，不执行上游代码。旧 zip 不包含这 3 份补充实现，单独恢复旧包不代表 C9 来源完整。

## C10 补充来源恢复

2026-12-08：新增 6 份同 commit 的 MoE runner、router 和 MXFP4 分派实现；独立 [mlp_sources.json](../evals/m2/mlp_sources.json) 含 7 项（复用原 LICENSE）。原 Apache-2.0 SPDX、Git blob、SHA-256 与字节保留，当前逐文件白名单 250 项；旧收据及来源包不改。

恢复原包和 C7～C9 来源后用 `.venv/bin/python scripts/mlp_sources.py` 离线验证；缺失时显式 `--fetch` 只恢复白名单固定文件，不覆盖不同内容、不安装或执行上游。旧 zip 不包含本批 6 份源码。

## C11 补充来源恢复

2026-12-09：新增 5 份同 commit 的模型配置规范化、量化方法和加载分发实现，共 348457 B；[loading_sources.json](../evals/m2/loading_sources.json) 登记 6 项（复用 LICENSE）。原始 Apache-2.0 SPDX、Git blob 与 SHA-256 均核验，逐文件白名单现在为 255 项。此前各节数量为历史批次记录，旧收据和 zip 不变。

恢复原包与 C7～C10 资料后，运行 `.venv/bin/python scripts/loading_sources.py` 离线验证；仅缺文件时显式 `--fetch` 恢复白名单固定版本。旧 zip 不含这 5 份源码，不覆盖已有不同内容、不安装或执行上游。

## C12 补充来源恢复

新增 3 份固定 vLLM 的 modular kernel、MoE 输出契约和 MXFP4 oracle 实现，共 164252 B；`evals/m2/expert_sources.json` 登记 4 项（复用 LICENSE），逐文件白名单 258 项。使用 `.venv/bin/python scripts/expert_sources.py` 离线核验；缺失时显式 `--fetch` 恢复固定 blob，不覆盖不同内容、不执行上游。原 zip 与历史收据不变，新资料随 Git 白名单同步。

## C13 补充来源恢复

新增固定 vLLM `ir/op.py` 和 `ir/ops/layernorm.py`，收据 `evals/m2/tail_sources.json` 共 3 项（含复用 LICENSE），白名单 260 项。`.venv/bin/python scripts/tail_sources.py` 离线核验，缺失时显式 `--fetch` 恢复固定 blob；保留原 Apache-2.0 来源，不执行上游、不覆盖异内容，不改旧包/收据。审计还依赖原包及 C7～C12 来源。

## C14 补充来源恢复

新增固定 vLLM 的平台/worker/IR 注册/配置及 MoE oracle 共 11 份源码；`evals/m2/dispatch_sources.json` 含 12 项（复用 LICENSE），白名单 271 项。用 `.venv/bin/python scripts/dispatch_sources.py` 离线校验，缺失时显式 `--fetch` 恢复；不执行上游，不改旧 zip/收据。本批新文件原 SPDX 均为 Apache-2.0。审计还核验 C8/C12/C13 收据，不需恢复或重建大 Artifact。

## C15 补充来源恢复

新增固定 vLLM `experts/trtllm_mxfp4_moe.py`，原 Apache-2.0 SPDX/字节保留。`evals/m2/trtllm_sources.json` 共 2 项（复用 LICENSE），白名单 272 项；用 `.venv/bin/python scripts/trtllm_sources.py` 离线验证，缺失时显式 `--fetch` 恢复固定 blob，不执行上游或改旧包/收据。审计还依赖 C12 来源。

## 日常协同开发

首次到另一台服务器时执行后面的完整环境恢复。完成首次配置后，日常不必重复下载或重建全部环境：

1. 开始工作前检查 `git status --short`，先保存并处理自己的未提交工作，再在对应任务分支执行 `git pull --ff-only`。不能用强制覆盖消除两台机器的差异。
2. 结束开发工作前运行相关检查，将代码、测试、规格和对应的开发日志一起提交到任务分支并 push。单纯提交、推送、认证或同步文件不另写 `AI_WORKLOG.md`。未提交或未 push 的工作不会出现在另一台；AI 对话本身也不会自动同步，开发相关的关键决定和待办须写进文档。
3. 换机后确认所接续任务的 commit 一致。只有代码变化时运行 `make check`；依赖声明/版本快照变化时，按审阅后的清单更新本机 `.venv`，出现多余旧依赖或版本冲突则另建干净环境；来源包/白名单变化时，使用对应版本的恢复工具并运行 `make preflight`。
4. 两台同时开发不同任务时使用独立任务分支，按项目规则审阅合并后接续；不要把某台服务器的目录当成可以直接覆盖另一台的主副本。

需要协作的手写、非敏感场景输入放入 `evals/`，测试夹具与验收基线放入 `tests/` / `evals/`，记录公式、输入参数和结果摘要/哈希。人工审阅结论进入文档或评审记录。准备交付审阅的非敏感 HTML 按下一节同步；其他报告/截图单独分享或备份。代码更新后旧 HTML 不会自动更新，须重新导出。

上游源码只用于静态对照，不能因为进入 Git 就执行、安装或编辑它。新增/更换来源应一并审阅不可变版本、收据、许可、备份包与逐文件白名单；现有恢复工具针对当前固定基线，不是自动更新到最新模型的工具。

## 在服务器 A 查看报告

确认当前服务器已提交并推送预览文件后，在 A 的对应任务分支、无未处理本地修改的仓库根目录执行：

```bash
git pull --ff-only
sha256sum -c previews/SHA256SUMS
```

校验成功后用浏览器打开 `previews/kimi3-decode.html`。若 A 也没有图形桌面，可通过 IDE 文件下载功能将这个 HTML 下载到有浏览器的电脑。无需 Python、模型缓存、额外 JSON/CSV 或 Web 服务；直接在 GitHub 文件页查看并不是运行交互报告。

当前预览为 M3 B 的 C3 部分分析，包含完整内嵌数值和下载功能，仍标为 `partial / not_verified`。查看 [预览说明](../previews/README.md)中的代码版本、B/S/速度目标和哈希，不把共享报告称为完整模型或人工图审已验收。HTML 内含完整分析数据，提交前须确认内容符合仓库读者的访问范围。

发布下一份审阅报告时，先导出到新的 `outputs/` 目录，核对其 `export_manifest.json`，再将选定 HTML 原样复制到固定预览路径，同次更新 README 和 `SHA256SUMS`，运行检查后一起提交。只更新交付版本，不同步每次调试；不自动发布或推送。固定文件名替换仍会累积 Git 历史，不能靠删除 `temp/` 或换名消除历史体积；后续若改用 Release 附件，需另行下载而非普通 pull。

## 环境版本与空间

当前基准为 CPython 3.12.14、Ubuntu 20.04.6 x86_64、glibc 2.31、zlib 1.3.2。直接和传递依赖共 18 个包均按当前 `.venv` 记录，含 pip/构建工具；没有升级任何包或更改 `pyproject.toml`。该记录是精确版本清单，不是带 wheel 哈希的跨平台锁或离线软件仓库。安装方式依据 [pip 可重复安装说明](https://pip.pypa.io/en/stable/topics/repeatable-installs/)。

先提供可用的 Python 3.12.14 和 `venv` 支持；不要求复制旧服务器的 Conda 路径。其他 3.12.x 属项目支持范围，但不等于与本次解释器版本一致。旧 `.venv` 含绝对路径且依赖基础解释器，换机必须重新创建，见 [Python venv 文档](https://docs.python.org/3.12/library/venv.html)。

Git 和 GNU Make 用于日常流程。Node 仅用于若干 JavaScript 单测，缺少时会明确 skip，不阻止产品运行；原机器观察到的 Node 10.19.0 不是建议安装的版本。需要复验全部 JS 用例时在 A 提供受支持的 Node 并重新测试。可选 Playwright 工具单独安装，不加入产品环境。

建议把整个克隆目录建在服务器 A 的持久大容量磁盘，初始预留至少 10 GiB 磁盘及 8 GiB 可用内存作为开发余量，后续按输出保留数量增加；这是运维建议，不是性能保证。来源展开约 135 MiB；当前真实 C3 JSON 为 171445506 B（约 164 MiB），报告另含 CSV/HTML，导出过程曾使用约 1.7 GiB 峰值 RSS。不要把 `sources/` 或输出目录链接到其他盘来绕过检查，相关工具会拒绝符号链接路径。

## 公开来源包与许可

备份包为 8,439,839 B（约 8.05 MiB），展开 141,847,776 B，包含原 M0 清单的 311 个文件和另行登记的两份许可证。每一项按来源清单验证大小和 SHA-256；原始 M0 收据保持不变，补充许可不改变产品模型快照。包不包含 `.safetensors` 权重 payload。

模型固定为 `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c`；运行时固定为 `vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`（v0.34.0）。逐项 URL/范围/哈希在原 M0 清单，包的哈希在 `bundle.json`。保留原始 API JSON 很重要：重新请求 API 即使使用固定模型 SHA，统计字段仍可能变化，不能保证旧收据逐字节一致。

KIMI 原始 `LICENSE` 随模型资料完整保留，是 **Kimi K3 License**，不可标成 MIT；其中商业使用条件应由发布者按实际用途审阅。vLLM 的 Apache-2.0 许可证和其内嵌 flash-linear-attention 的 MIT 许可证保存于 `repro/licenses/` 并随包恢复，来源见 [许可收据](../repro/licenses/provenance.json)。两份文件已与固定 runtime 文件树中的 Git blob SHA-1 比对；原有逐文件版权/许可注释保持原样。备份包只是未修改的源码子集，不是完整上游发布物，也不改变本项目自身许可。

当前压缩包低于 GitHub 普通 Git 的单文件限制，无需 Git LFS。后续增大时须重评估，不把完整权重或浏览器塞入仓库，见 [GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。恢复时须同时保留包、收据和许可证目录，不能只转发 ZIP。

## 服务器 A 的恢复步骤

在新克隆或已拉取本次提交的仓库根目录执行。确认当前版本含 `repro/`，不要回退到 `environment.json` 的 `code_before_recovery_kit`：它仅记录整理前的起点，不含恢复材料。审阅后记录实际 Git commit，后续以该 commit 重放，不依赖移动的分支头。

```bash
git rev-parse HEAD
df -h .
python3.12 --version
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-deps --index-url https://pypi.org/simple -r repro/requirements-dev-py312.txt
.venv/bin/python -m pip --disable-pip-version-check install --no-build-isolation --no-deps -e .
.venv/bin/python -m pip check
.venv/bin/python scripts/source_bundle.py verify
.venv/bin/python scripts/source_bundle.py restore
make preflight
```

只在尚无 `.venv` 的新工作副本执行创建步骤。若已有本地改动或不同环境，先保留它们再使用新的克隆目录，不能直接覆盖。若 PyPI 不可达，使用团队审核的镜像或单独保存的同平台 wheelhouse；不要偷偷取消版本约束或自动升级后仍称为原环境。

`source_bundle.py` 仅依赖标准库，可在安装第三方包之前用 Python 3.12 运行。`verify` 不写 `sources/`；`restore` 拒绝路径穿越、符号链接、额外/重复文件、大小/哈希不符和不同内容覆盖。先验证全部 ZIP 成员和已有目标，再逐文件原子发布；不是跨文件事务，磁盘失败可留下已校验的部分文件，解决容量后原命令可安全重跑。工具不联网、不执行上游源码，退出码 0 成功、1 校验/I/O 失败、2 参数错误；产品 CLI 不变。

`make preflight` 包括测试、Ruff/mypy 和 M0 静态审计。所有 311 个原始来源应核验一致，695 项静态审计应通过；这不表示模型语义、物理访存或 M3 图像验收已完成。VS Code 手动确认解释器为新仓库 `.venv/bin/python`。

重建现有演示链路，使用新目录保留旧输出：

```bash
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --history-tokens 4096 --output outputs/restored/kimi3_decode.json --nodes-csv outputs/restored/kimi3_decode.nodes.csv
.venv/bin/model2hardware validate outputs/restored/kimi3_decode.json
.venv/bin/python scripts/audit_kimi3_baseline.py outputs/restored/kimi3_decode.json --profile evals/m2/kimi3_runtime_baseline.json --output outputs/restored/runtime_baseline_audit.json --csv outputs/restored/runtime_baseline_audit.csv
.venv/bin/python scripts/export_m3.py outputs/restored/kimi3_decode.json --output-dir outputs/restored/kimi3_m3b
```

`20` 是本次演示输入而非产品默认目标；B=1，单步 Decode，历史 S=4096。预期仍为 `partial/not_verified`，C4 独立审计不合入 C3。原 C3 JSON SHA-256 为 `e13f5ef2734d29241e73c09e608fb92046a454806ea225b2075417d5e44dd692`；M3 B HTML 为 `887352aaeb3d2f656067b94dd3dd25219f2c3f7a852526dd736c0e28bb452179`。这些只对相同代码、输入与序列化/压缩条件成立，后续代码升级需重新建立基线。zlib 不同可能只改变压缩后的 HTML 字节，须先独立比较解压后的 JSON/CSV，不能因此篡改数值或旧哈希。

## 可选浏览器功能验收

不迁移临时路径 `/run/user/...`；它可能随重启消失。在 A 另建测试环境，安装已记录的 Playwright 及浏览器：

```bash
python3.12 -m venv .browser-venv
.browser-venv/bin/python -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-deps --index-url https://pypi.org/simple -r repro/requirements-browser-py312.txt
mkdir -p .local-tools/browsers .local-tools/tmp .local-tools/config .local-tools/cache
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.local-tools/browsers"
export TMPDIR="$PWD/.local-tools/tmp"
export XDG_CONFIG_HOME="$PWD/.local-tools/config"
export XDG_CACHE_HOME="$PWD/.local-tools/cache"
.browser-venv/bin/python -m playwright install chromium firefox
.browser-venv/bin/python evals/m3/browser_smoke.py outputs/restored/kimi3_m3b --browser chromium --result-json outputs/restored/browser-smoke-chromium.json
.browser-venv/bin/python evals/m3/browser_smoke.py outputs/restored/kimi3_m3b --browser firefox --result-json outputs/restored/browser-smoke-firefox.json
.browser-venv/bin/python evals/m3/browser_interaction.py outputs/restored/kimi3_m3b --browser chromium --result-json outputs/restored/browser-interaction-chromium.json
.browser-venv/bin/python evals/m3/browser_interaction.py outputs/restored/kimi3_m3b --browser firefox --result-json outputs/restored/browser-interaction-firefox.json
```

上述变量仅在当前测试 shell 生效，不写全局 shell 配置。原验证浏览器版本为 Chromium 141.0.7390.37 / Firefox 142.0.1；安装后须核对实际版本。浏览器下载与 Linux 原生库依赖不在 Git 包内，若提示缺库，由管理员按 A 的发行版处理；不默认执行提权系统安装。浏览器功能通过也不能代替人工图形审阅。

## 上传与后续维护

本轮只准备本地文件，不创建远程仓库、不提交或推送。先审阅差异，再将本轮明确文件及 `repro/` 纳入一个提交；不要使用含私有文件的全目录压缩包，也不要强制添加忽略项。提交前检查 `git diff --cached --stat`、`git diff --cached --check` 和待提交文件清单；涉及公开 GitHub 仓库时同时审阅项目公开范围和第三方许可。

在符合项目分支规范的分支上，审阅后可手动暂存本次文件；以下命令不是自动执行步骤：

```bash
git add .aiignore .gitattributes .gitignore AGENTS.md AI_WORKLOG.md README.md docs/DEVELOPMENT.md docs/REPRODUCIBILITY.md evals/m0/README.md scripts/source_bundle.py tests/test_source_bundle.py tests/test_preview_delivery.py sources repro previews
git add -u -- temp/report.html temp/kimi3_decode_m3a_arrows.html
git diff --cached --stat
git diff --cached --check
```

`git add sources repro` 遵守两级白名单，不会把大索引/头部/API 原文件或 `repro/local/` 临时安装材料加入提交。原文件预期仅 213 项，加 `sources/README.md` 和 `sources/.gitignore`；`previews/` 仅三份白名单文件。`git add -u -- temp/...` 仅用于此次迁移，记录两份旧文件的删除，后续不重复执行。不要漏掉新建的 `sources.zip`、`bundle.json` 或许可证收据；缺任一项都不能用脚本恢复。

在本机完成 commit/push 后，A 从同一分支 clone/pull，再核对 `git rev-parse HEAD` 一致。后续开发可正常 pull 更新代码，但只有在明确更新依赖、来源或恢复基线时才修改相应快照；每次都保留来源哈希与变更原因。

`scripts/source_bundle.py pack` 可从已核验缓存重新打包，默认拒绝覆盖不同内容。变更基线时需新建版本目录并更新明确的 Git 忽略例外、许可收据和测试，不能自动覆盖旧包。ZIP 内成员时间固定、名称排序；同一输入及 zlib 环境下可重复打包。哈希提供完整性校验，不代替对 Git 提交来源的信任。

恢复开发环境不等于保存所有旧报告、浏览器验收截图或未提交草稿。`previews/` 只交付选定的非敏感审阅报告；其余需要原样保留时另做受控数据备份。本方案可重新生成当前分析链路，不能恢复所有历史输出。若 A 完全离线，还需另存 Python 安装介质、同平台 wheels、浏览器及所需系统包，本轮不把它们加入 Git。

## 本机隔离恢复验证

2026-12-04 使用仅含 Git 已跟踪/待提交文件的临时副本验证，未复制原 `.venv`、`sources/` 或 `outputs/`。保留了此前已跟踪的 `temp/` 文件，但恢复与构建命令未使用它们。使用相同基础 Python 新建虚拟环境，从公开 PyPI 下载的固定版本 wheels 安装；随后从 ZIP 离线恢复来源。

- 原工作区 `make check` 与隔离副本 `make preflight` 均通过：445 个测试，Ruff/格式检查及 mypy；新增备份测试 21 项。
- 313 个包成员校验通过；其中原 M0 的 311 项哈希一致，695/695 项静态审计通过。
- 重建真实 C3、执行 C4 独立审计及导出 M3 B 成功；C3 JSON/CSV、M3 B 四文件与既有交付逐字节相同。
- 重新打包的 ZIP 和 `bundle.json` 逐字节相同；18 个依赖版本与原环境一致，原 M0 收据 SHA-256 未改变。
- 未更改产品代码/schema/CLI、`pyproject.toml` 或 CI。没有在服务器 A 实际运行，没有重新执行浏览器功能测试或人工图审，不声称整机或浏览器原生依赖已恢复。

简要验证记录保存在本机 `outputs/repro/2026-12-04/verification.json`（不入库），上述结论与步骤随本文入库。隔离副本和重复打包的临时产物在核验后清理；公开 wheels 保留在忽略的 `repro/local/wheelhouse/`（约 35 MiB），可供另行离线备份，不作为 Git 交付内容。

随后按协同开发需求放开原文件白名单，新增 4 项 Git 规则测试；再次运行 `make preflight`，449 项测试、Ruff/mypy、311 项来源哈希及 695 项静态审计通过。Git 可见的原文件恰为 213 项、3632885 B，逐项与收据一致；大索引/头部/API 与敏感/本机路径继续忽略。补充两份已核验许可证到原目录，未更改已有上游文件、来源包或原收据。本次规则调整未重新执行隔离安装、浏览器测试或图像验收。

## C17 补充来源

`evals/m2/router_sources.json` 登记 5 份固定 vLLM 路由/配置源码及复用 LICENSE，按逐文件白名单同步。原备份 zip 不变；缺失时运行 `.venv/bin/python scripts/router_sources.py --fetch`，日常运行不带 `--fetch` 的离线校验。所有文件核验固定 Git blob 与 SHA-256，不执行上游源码。

## C18 补充来源

`evals/m2/expert_gate_sources.json` 登记 expert_substitution 与 deep_gemm_moe 两份固定 Apache-2.0 源码和复用 LICENSE，共 3 项。原 zip/收据不变；恢复用 `.venv/bin/python scripts/expert_gate_sources.py --fetch`，默认不带 `--fetch` 为离线核验，不执行上游代码。

## F01 普通线性来源补充

第四批还需运行 `.venv/bin/python -m model2hardware.linear_path_sources --lowering` 离线验证编译 pass。若缺文件则追加 `--fetch`。固定收据 `evals/m2/lowering_sources.json` 复用同一 vLLM LICENSE，并记录两份源码的 Git blob 与 SHA-256。逐层类型表使用 C5 显式运行计划的 JSON，命令见 [M2 第四批](M2_MODEL_ANALYSIS_SPEC.md)。无需安装或执行 vLLM 和 PyTorch。

## F03-A MLA 证据

先恢复前述来源，再用 `.venv/bin/python -m model2hardware.linear_path_sources --mla` 校验固定的 6 份 vLLM 实现与 LICENSE。缺文件时可显式追加 `--fetch`。收据为 `evals/m2/mla_sources.json`。按 [F03 规格](M2_F03_MLA_SPEC.md) 从本地生成的 v2 JSON 复跑，无需复制 outputs 或安装 GPU 依赖。

本批无需安装目标 PyTorch。恢复既有来源后，依次运行 `.venv/bin/python -m model2hardware.linear_path_sources` 和 `.venv/bin/python -m model2hardware.torch_linear_sources` 做离线校验；缺少清单文件时显式加 `--fetch`。两份收据位于 `evals/m2/`，分别固定 vLLM 与 PyTorch commit，保留各自许可证。分析入口与局限见 [M2 规格](M2_MODEL_ANALYSIS_SPEC.md) 的 F01 第二批；不改环境锁文件或旧来源包。

### F03-B

先完成 F03-A 资料恢复。新增 6 个 vLLM 文件，缺失时在第一条命令后加 `--fetch`。FlashInfer 仅下载发行包供静态读取，已有固定包可跳过下载。无需安装，离线迁移时单独复制该 wheel，脚本校验收据、包大小、完整哈希及 9 个成员。替换下方输入为本地 F02 v2 分析文件，复跑选择新目录。

```bash
.venv/bin/python -m model2hardware.linear_path_sources --mla-memory
.venv/bin/python -m pip --isolated download --no-deps --only-binary=:all: --dest outputs/m2f03/deps flashinfer-python==0.7.3
.venv/bin/python scripts/audit_kimi3_mla.py outputs/m2f02/regions/kimi3_decode.json --memory-wheel outputs/m2f03/deps/flashinfer_python-0.7.3-py3-none-any.whl --output outputs/m2f03/replay-memory/mla.json --csv outputs/m2f03/replay-memory/mla.csv
.venv/bin/python -m pytest -q tests/test_mla_memory.py tests/test_mla_analysis.py tests/test_source_bundle.py
```

### F03-C1

C2 和 C3 沿用此来源基线，未新增第三方依赖。当前 v3 profile 构建 C3 吸收投影版本。

v3 产品构建需要完整的 F02 来源、C14 的 dispatch_sources.json 对应资料以及 F03-A/B 的两组固定 vLLM 源码。用下列命令离线核验，恢复缺失的公开文件时可分别加 `--fetch`。产品不读取历史 outputs 或 FlashInfer wheel，不安装 vLLM、FlashInfer 或 GPU 依赖。

```bash
.venv/bin/python scripts/dispatch_sources.py
.venv/bin/python -m model2hardware.linear_path_sources --mla
.venv/bin/python -m model2hardware.linear_path_sources --mla-memory
.venv/bin/python -m pytest -q tests/test_f03_configuration.py tests/test_mla_cache.py tests/test_mla_projection.py
```

保留仓库中的 v2 profile、v3 profile 和两份条件清单。v3 对原始文件摘要进行校验，重新排版也会改变摘要。运行步骤见 [开发文档](DEVELOPMENT.md#f03-c3-显式-triton-mla-配置)。

### F04-A 输出门控 Norm

在 v3 来源基础上新增一份固定 FLA 实现。收据 `evals/m2/gated_norm_sources.json` 同时覆盖 vLLM LICENSE 和内置 flash-linear-attention 的 MIT LICENSE。通过 `.venv/bin/python -m model2hardware.linear_path_sources --gated-norm` 离线核验。固定资料缺失时可加 `--fetch` 恢复，需先恢复 M0 的 git-tree 元数据。无需安装或执行上游包。详见 [F04-A 复现步骤](M2_F04_SEMANTICS_SPEC.md#3-复现与核验结果)。

### F04-B 单组专家路由

在 v3 资料基础上运行 `.venv/bin/python -m model2hardware.linear_path_sources --routing-kernel`，核验 `evals/m2/routing_kernel_sources.json` 中的 11 项。缺失时显式加 `--fetch` 恢复固定文件。另复用 C22 的 `native_boundary_sources.json` 核验 C++ 绑定，恢复入口为 `scripts/native_boundary_sources.py --fetch`。无需安装 vLLM 或 CUDA。见 [F04-B 复现](M2_F04_SEMANTICS_SPEC.md#5-f04-b-结果与复现)。

### F04-C 输出与 greedy

先恢复 v3 和 F01 线性来源。运行 `.venv/bin/python -m model2hardware.linear_path_sources --output-chain` 离线核验 `output_sources.json` 的 20 项及 `output_dependencies.json` 的 3 项。缺失时显式加 `--fetch`，仅恢复固定清单。PyTorch 的 CI pin 提供条件化 Triton 对照，无需安装三方运行时。命令与输出摘要见 [F04-C 复现](M2_F04_SEMANTICS_SPEC.md#7-f04-c-复现与结果)。

### F05-A 专家权重布局

恢复 v4 来源后执行 `.venv/bin/python -m model2hardware.linear_path_sources --expert-layout`。默认离线核对三份收据及固定 blob，缺文件时显式加 `--fetch`。保留 vLLM 根目录 Apache-2.0 LICENSE。Marlin 的 gptq_marlin_repack.cu 与 marlin.cuh 没有逐文件 SPDX，核验限定为固定提交和这两个路径。详见 [F05-A 复现](M2_F05_WEIGHT_LAYOUT_SPEC.md#4-复现)。

### F05-B 其余文本权重

在 F05-A 的来源基础上运行 `.venv/bin/python -m model2hardware.linear_path_sources --ordinary-layout`。该命令离线核对 `evals/m2/ordinary_layout_sources.json` 中的 GateLinear 和复用的 LICENSE。仅缺失时追加 `--fetch` 恢复固定提交的文件。随后按 [F05-B](M2_F05_WEIGHT_LAYOUT_SPEC.md#5-f05-b-其余文本基础参数) 重建参数明细。

### F06-B 混合缓存池

恢复显式 v5 所需资料及 F06-A 四场景后，执行 `.venv/bin/python -m model2hardware.linear_path_sources --hybrid-pool`。核对固定 Git 树、8 份新增源码、12 份已有源码和仓库 LICENSE，清单为 `evals/m2/hybrid_pool_sources.json`。若缺失收据内源码，可显式追加 `--fetch` 恢复，已存在且内容冲突的文件不会被覆盖。分组与共享池独立复算见 [F06 规格第 6 节](M2_F06_CACHE_STATE_SPEC.md#6-f06-b-核验结果)。

### F06-C 有效行寻址与状态复制

在 F06-B 的资料基础上运行 `.venv/bin/python -m model2hardware.linear_path_sources --addressing`，离线检查固定 Git 树与 `evals/m2/addressing_sources.json` 中的 16 个条目。显式追加 `--fetch` 仅恢复清单内缺失的源码。复现四场景及增量复算见 [F06 规格第 8 节](M2_F06_CACHE_STATE_SPEC.md#8-f06-c-静态证据与结果)。

### F06-I01 显式 v6 配置

恢复 v5 及 F06-B、C 的公开资料后，通过 `--runtime-profile evals/m2/kimi3_runtime_hybrid.json` 选择 v6。产品从固定来源和条件构建。四场景比对另需 v5 的独立参考产物，详见 [F06 接入规格第 7 节](M2_F06_INTEGRATION_SPEC.md#7-i01-配置与兼容层)。

### F06-I02 请求块余量

I02 历史版显式 v6 已计请求块余量。使用 [接入规格第 8 节](M2_F06_INTEGRATION_SPEC.md#8-i02-请求块余量) 的八场景命令，`--from-v5` 可在无 I01 历史输出时独立核验。第 7 节命令只对应 I01 历史版本。

### F06-I03 有效行寻址生产端

I03 历史版显式 v6 包含寻址生产端小计。按 [接入规格第 9 节](M2_F06_INTEGRATION_SPEC.md#9-i03-有效行寻址生产端) 从 v5 和 v6 生成八组对照。已有 I02 产物时可用 `.venv/bin/python evals/m2/audit_f06_producer.py outputs/m2f06/integration/capacity/verified outputs/m2f06/integration/producer/verified` 直接比对。

### F06-I04 MLA 寻址消费端

当前显式 v6 已计 24 层 MLA 的页号和长度读取。见 [接入规格第 10 节](M2_F06_INTEGRATION_SPEC.md#10-i04-mla-寻址消费端)。用 `evals/m2/audit_f06_consumer.py --from-v5` 可在没有 I03 旧输出时核验。

### F06-I05 离线报告

三份报告、重复基准、双浏览器断网核验及四场景汇总见 [接入规格第 11 节](M2_F06_INTEGRATION_SPEC.md#11-i05-离线交付与人工审阅)。报告单文件可独立浏览。第 10.2 节可直接重建当前分析数据，第 11.3 节的双路径汇总还使用 I03 历史输出。

### F07-A 激活与工作区

复用 F06-I04 四场景及重复基准，按 [F07-A 第 4 节](M2_F07_ACTIVATION_SPEC.md) 生成逐算子清单并独立复核。无需新增来源。

### F07-B AttnRes 跨层激活

沿用 F07-A 核验清单及四份原始输入，按 [F07-B 第 6.3 节](M2_F07_ACTIVATION_SPEC.md) 生成调用账目并反向核对逐叶归属。

### F07-C MoE 激活与归约

按 [F07-C 第 7.4 节](M2_F07_ACTIVATION_SPEC.md) 生成条件账目，并用 F07-A 清单和 F07-B 调用记录交叉核验。无需新增来源或 GPU。

### F07-D KDA 投影与递推复制

按 [F07-D 第 8.5 节](M2_F07_ACTIVATION_SPEC.md) 生成 69 层 KDA 条件账目。复用固定 v6、F07-A 和 F07-B，无需新增来源或 GPU。

### F07-E MLA 激活与分片工作区

按 [F07-E 第 9.4 节](M2_F07_ACTIVATION_SPEC.md) 校验固定归一化源码并生成四场景账目，复用 F07-A 与 F07-B 交叉核验。

### F07-F 剩余边界与算子归属

按 [F07-F 第 10.4 节](M2_F07_ACTIVATION_SPEC.md) 生成剩余 29 个算子的条件账目。保留 F07-A～E 的四场景结果，从仓库根目录执行 `.venv/bin/python evals/m2/audit_f07_remaining.py outputs/m2f07` 核对跨批分区与固定源码，无需新增来源或 GPU。

### F07-G 跨模块交接与存活

按 [F07-G 第 11.4 节](M2_F07_ACTIVATION_SPEC.md) 复用 F06-I04 和 F07-A～F 的固定原始导出。入口 `scripts/audit_kimi3_activation_chain.py` 校验六份输入的组合摘要，独立复核用 `evals/m2/audit_f07_chain.py`。两种门控条件各自汇总，不相加。

### F07-I01 激活访问配置

按 [接入规格第 7 节](M2_F07_INTEGRATION_SPEC.md) 分别选用 `evals/m2/kimi3_runtime_activation_fused.json` 和 `evals/m2/kimi3_runtime_activation_materialized.json`。I01 仅增加条件，逐字段与 F06-I04 对照。产品不读取审计产物。两份 profile 的原始字节与共用条件清单均固定，避免重新格式化。

### F07-I02 跨层与首尾

按 [接入规格第 8 节](M2_F07_INTEGRATION_SPEC.md) 分别生成两份 v7 配置的场景、JSON 和 CSV。独立脚本 `evals/m2/audit_f07_boundaries.py` 可直接对比 I01，也可以用 `--from-v6` 从 F06-I04 重建预期。历史产物只读，复跑时使用新目录。

### F07-I03 MoE 激活

当前 v7 复现见 [接入规格第 9 节](M2_F07_INTEGRATION_SPEC.md)。用 `evals/m2/audit_f07_moe_integration.py` 对比 I02，或用 `--from-v6` 直接从 F06-I04 重建跨层、首尾与 MoE 增量。第 8 节脚本仅适用于历史 I02 产物。

### F07-I04 Attention 激活

当前显式 v7 见 [接入规格第 10 节](M2_F07_INTEGRATION_SPEC.md)。用 `evals/m2/audit_f07_attention_integration.py` 对比 I03，或用 `--from-v6` 从 F06-I04 重建累计增量。另用 `evals/m2/audit_f07_product_chain.py` 对照 F07-G 清单和两案差异。第 9 节比对脚本用于历史 I03。

### F07-I05 离线报告

按 [接入规格第 11 节](M2_F07_INTEGRATION_SPEC.md) 对两案分别导出、验证离线浏览和下载。汇总脚本 `evals/m2/audit_f07_delivery.py` 核对两个历史起点、六份报告、重复基准与浏览器回执。人工审阅只绑定融合基准的完整摘要。

### F08-A/B 算子清单与专家格式

使用 F07-I04 两案原始 Artifact，按 [F08 规格第 4、5 节](M2_F08_OPERATOR_COVERAGE_SPEC.md) 重建。B 复用 F05 专家布局和 F07 激活来源，另用 `.venv/bin/python -m model2hardware.linear_path_sources --expert-compute` 核验固定的 8 份原生实现及 LICENSE。仅在缺失时追加 `--fetch` 恢复。无需编译或运行 vLLM。

### F08-C MLA 格式与缓存读取

复用 F03、F06、F07 的固定来源，无需新增下载。按 [F08 第 6 节](M2_F08_OPERATOR_COVERAGE_SPEC.md#6-f08-c) 从原始 F07-I04 数据重建，再与 F08-A 台账独立对账。

### F08-D 寻址元数据

复用固定 F06、F07 来源，按 [F08 第 7 节](M2_F08_OPERATOR_COVERAGE_SPEC.md#7-f08-d) 重建。独立复核同时需要 F08-A 和 F08-C 的八组台账。

### F08-E 算子计数与 Top-K

使用 F07-I04 原始数据、F08-A 台账与 F04 路由收据。按 [F08 第 8 节](M2_F08_OPERATOR_COVERAGE_SPEC.md#8-f08-e) 执行 50 个小图计数样例、条件选择模拟和八组场景复核，无需执行 CUDA。

### F08-I01 显式计数配置

在 v7 来源链和 F08-B 专家计算收据核验通过后，按 [F08 接入规格第 7 节](M2_F08_INTEGRATION_SPEC.md#7-i01-配置与兼容层) 分别选择两份 v8 profile。I01 保持 v7 公式。对账使用 F07-I04 对应模式的原始导出，禁止用旧版审计修改新产物。

### F08-I02 专家解码与投影精度

复用 I01 两份配置及收据，无新增来源或依赖。I02 构建命令保留在第 8 节。独立差分需要额外保留 I01 的原始 JSON 和 CSV，见 [接入规格第 8 节](M2_F08_INTEGRATION_SPEC.md#8-i02-专家格式与投影精度)。先确认历史输入的公式为第 17 版，I02 输出为第 18 版。

### F08-I03 MLA 同型透传与寻址

使用原有两份 v8 配置及 I01 来源链，无新增依赖。I03 构建方式留在接入规格第 9 节。独立对账还需要第 18 版公式的 I02 原始 JSON、CSV。按 [接入规格第 9 节](M2_F08_INTEGRATION_SPEC.md#9-i03-mla-同型透传与寻址) 核对第 19 版的同型节点、保留占位和跨页字节归属。

### F08-I04 Top-K 与整图覆盖

使用 I01 两份 v8 配置及原有固定来源链，无新增依赖。按 [开发说明](DEVELOPMENT.md#f08-i04-top-k-与整图覆盖) 可直接生成第 20 版 JSON 与 CSV。独立差分和台账导出还需要 I03 留存的第 19 版 JSON 与 CSV，详见 [接入规格第 10 节](M2_F08_INTEGRATION_SPEC.md#10-i04-top-k-与整图覆盖)。F08-A～E 继续使用原有 v7 数据。

### F08-I05 离线报告

单份导出见 [开发说明](DEVELOPMENT.md#f08-i05-离线报告)。[完整离线验收](M2_F08_INTEGRATION_SPEC.md#11-i05-离线验收) 复用 I03、I04 的历史数据与 I04 台账，另用隔离 Playwright 1.56.0 的 Chromium 和 Firefox。无需修改项目依赖。人工审阅仅针对融合 baseline 的单文件 HTML。

### F09-C 合并出口独立核验

在 F01 的固定 PyTorch 版本下新增四份 ATen 原文件，复用同一 LICENSE。五项路径、版本与哈希见 `evals/m2/torch_merge_sources.json`。文件随 Git 同步，缺失时从相同项目提交恢复对应路径。保留旧来源包和旧收据，无需安装 PyTorch。来源专项测试检查每个文件的长度与 SHA-256。

先准备 F01 第四批的 chain.json、F09-B 第 6 节的 16 份 v9 JSON。独立对账另需 F07 留存的 moe 和 attnres 两组 first、baseline、history、rate 历史报告。执行步骤和结果摘要见 [F09-C 第 5 节](M2_F09_MERGE_REVIEW.md#5-复核入口)。这些 outputs 不随 Git 同步。

### F09-D 收缩算子精度核验

复用 F01 线性路径和 F09-C 来源，新增 PyTorch 2.14.0 同提交的 Blas.cpp、CUDABlas.cpp 和 CublasLtUtils.h。路径、URL、大小、Git blob、SHA-256 及原 LICENSE 见 `evals/m2/torch_cuda_mm_sources.json`。三份源码随 Git 同步，缺失时按同提交原路径恢复。只读静态核验，无需 CUDA、PyTorch 或 GPU。旧来源包不变。

先准备 F01 第四批类型表及 F09-C 第 6 节的 v10 分析矩阵。使用 [F09-D 第 5 节](M2_F09_CONTRACTIONS_REVIEW.md#5-复核与交付范围) 的模块入口。输入摘要固定在 `evals/m2/f09d_v10_inputs.json`，历史 outputs 不入库。

### F09-E 剩余 FFN 投影核验

复用 F09-D 的固定线性来源和 F07 激活条件。新增 vLLM 同提交的 `csrc/activation_kernels.cu` 与 `csrc/torch_bindings.cpp`。文件无单独 SPDX 标记，保留原仓库 Apache-2.0 LICENSE。静态资料与收据 `evals/m2/ffn_situ_sources.json` 随 Git 同步，包含来源 URL、Git blob、长度、SHA-256 和采集日期。缺失时从相同项目提交恢复，无需编译或加载 CUDA。

准备 F01 第四批类型表和 v11 两案矩阵。依照 [F09-E 第 5 节](M2_F09_FFN_REVIEW.md#5-复核入口) 从根目录运行模块入口。只接受 `evals/m2/f09e_v11_inputs.json` 记录的 16 份输入。历史 outputs 不入库。
