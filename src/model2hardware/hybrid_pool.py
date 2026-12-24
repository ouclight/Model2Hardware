"""F06-B conditional cache geometry. No selected layout, pool budget or product metrics."""

from pathlib import Path

from model2hardware.cache_state import Row
from model2hardware.cache_state import audit as active_audit
from model2hardware.contracts import Artifact
from model2hardware.hybrid_layout import groups as groups
from model2hardware.hybrid_layout import manager_geometry as manager_geometry
from model2hardware.hybrid_layout import plan as plan
from model2hardware.hybrid_layout import round_up as round_up
from model2hardware.linear_path_sources import hybrid_pool_sources


def audit(artifact: Artifact, root: Path = Path("sources")) -> Row:
    receipt = hybrid_pool_sources(root)
    active = active_audit(artifact, root)
    states = active["states"]
    case = plan(
        active["history_tokens"] + 1,
        [s["layer"] for s in states if s["state"] == "recurrent"],
        [s["layer"] for s in states if s["state"] == "latent_kv"],
    )
    if case["active_bytes"] != active["summary"]["active_bytes"]:
        raise ValueError("active payload mismatch")
    return dict(
        scope="F06-B",
        model_commit=active["model_commit"],
        runtime_commit=active["runtime_commit"],
        profile_sha256=active["profile_sha256"],
        snapshot_files=active["snapshot_files"],
        sources=receipt,
        history_tokens=active["history_tokens"],
        target_tokens_per_second=active["target_tokens_per_second"],
        assumptions=[
            "docs/M2_F06_CACHE_STATE_SPEC.md#5-f06-b-混合页与单设备共享池核算口径",
            "条件样例：普通单设备混合分组，同类按层号登记，无前瞻、额外缓存或步长填充。",
            "KDA none，每组一块。MLA 管理块按平台对齐，未选择部署页长、预算或池规模。",
            "请求块已含有效载荷。null 块属于池内保留，不能对已分配池再次加算。",
        ],
        case=case,
        metadata_access_bytes=None,
        state_copy_bytes=None,
    )
