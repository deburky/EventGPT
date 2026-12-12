"""Features engineered from trained models, reusable outside EventGPT.

They depend only on numpy, pandas and torch; HeadFeatureStore also needs pyarrow to write parquet,
feature_view needs Feast, and put_records
takes any SageMaker Feature Store runtime client (boto3).
"""

from eventgpt.feature_engineering.attention_heads import (
    AttentionRecorder,
    FieldValues,
    HeadFeatures,
    HeadFeatureStore,
    field_attributes,
    flatten_queries,
    group_tokens,
    head_summaries,
    model_fingerprint,
    query_rows,
    sdpa_weights,
    stack_layers,
    to_sql_names,
    token_attributes,
)
from eventgpt.feature_engineering.embeddings import EmbeddingFeatures, OutputRecorder
from eventgpt.feature_engineering.evidence import (
    chain_weights,
    evidence_features,
    evidence_frame,
    last_in_weights,
    shared_evidence,
)
from eventgpt.feature_engineering.feast_views import (
    POSTGRES_MAX_COLUMNS,
    REDSHIFT_MAX_COLUMNS,
    column_groups,
    feature_view,
    meta_tags,
    postgres_table,
    redshift_table,
)
from eventgpt.feature_engineering.interventions import AttentionIntervention, drop_events, grad_rollout, occlusion, rollout
from eventgpt.feature_engineering.sagemaker_features import (
    SAGEMAKER_MAX_FEATURES,
    feature_definitions,
    put_records,
    records,
    sagemaker_names,
)

__all__ = [
    "POSTGRES_MAX_COLUMNS",
    "REDSHIFT_MAX_COLUMNS",
    "SAGEMAKER_MAX_FEATURES",
    "AttentionIntervention",
    "AttentionRecorder",
    "EmbeddingFeatures",
    "FieldValues",
    "HeadFeatureStore",
    "HeadFeatures",
    "chain_weights",
    "column_groups",
    "drop_events",
    "evidence_features",
    "evidence_frame",
    "feature_definitions",
    "feature_view",
    "field_attributes",
    "flatten_queries",
    "grad_rollout",
    "group_tokens",
    "head_summaries",
    "last_in_weights",
    "meta_tags",
    "model_fingerprint",
    "OutputRecorder",
    "occlusion",
    "postgres_table",
    "put_records",
    "query_rows",
    "records",
    "redshift_table",
    "rollout",
    "sagemaker_names",
    "sdpa_weights",
    "shared_evidence",
    "stack_layers",
    "to_sql_names",
    "token_attributes",
]
