"""Empty catalog extension point; no fabricated device records or matching scores."""

from model2hardware.contracts import DeviceCatalog, RecommendationResult


def empty_catalog() -> DeviceCatalog:
    return DeviceCatalog(version="empty-0.1.0-draft.1", records=[])


def recommend(catalog: DeviceCatalog) -> RecommendationResult:
    return RecommendationResult(
        status="unavailable",
        catalog_version=catalog.version,
        reason="器件目录尚未填充；暂不提供具体型号适配建议。",
    )
