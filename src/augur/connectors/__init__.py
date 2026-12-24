"""Public perimeter exports for ``augur.connectors`` Capacities REST API 2.0 Dual-Plane adapter."""

from augur.connectors.capacities import (
    DEFAULT_CAPACITIES_API_VERSION,
    DEFAULT_INGEST_RANGE_FROM,
    INGEST_WATERMARK_NAMESPACE,
    BoundedSearchLimit,
    CapacitiesConfigExtras,
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    CapacitiesDraftPublishReceipt,
    CapacitiesJsonMap,
    CapacitiesJsonValue,
    CapacitiesObjectRecord,
    CapacitiesPublishOptions,
    publish_dossier_to_capacities,
)

__all__ = (
    "DEFAULT_CAPACITIES_API_VERSION",
    "DEFAULT_INGEST_RANGE_FROM",
    "INGEST_WATERMARK_NAMESPACE",
    "BoundedSearchLimit",
    "CapacitiesConfigExtras",
    "CapacitiesConnector",
    "CapacitiesConnectorConfig",
    "CapacitiesDraftMode",
    "CapacitiesDraftPublishReceipt",
    "CapacitiesJsonMap",
    "CapacitiesJsonValue",
    "CapacitiesObjectRecord",
    "CapacitiesPublishOptions",
    "publish_dossier_to_capacities",
)
