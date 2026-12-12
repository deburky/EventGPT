"""A HeadFeatureStore through Feast on AWS: export, S3, COPY into Redshift, a point-in-time join and DynamoDB.

Every column of the store is exported, split by column_groups into Redshift-sized tables, one feature view each. The
training set and the online reads are checked against the store itself; the script exits with status 1 if any differs.
Every name carries a run id, and the run removes only what it created. The defaults point at oblako
(https://github.com/almostly/oblako), a local AWS; on AWS pass your own cluster, role and region.

    AWS_PROFILE=oblako uv run --with 'feast[aws]==0.68.0' python examples/feature_store/feast_redshift.py \
        --store features/ --entities entities.parquet --rows 2000
"""

from __future__ import annotations

import argparse
import time
from datetime import timedelta
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from _common import Checks, Cleanup, as_of, load_entities, new_bucket, run_id, same, wait
from feast import Entity, FeatureStore, RepoConfig, ValueType
from feast.infra.offline_stores.redshift import RedshiftOfflineStoreConfig
from feast.infra.offline_stores.redshift_source import RedshiftSource
from feast.infra.online_stores.dynamodb import DynamoDBOnlineStoreConfig

from eventgpt.feature_engineering import HeadFeatureStore, column_groups, feature_view, redshift_table, to_sql_names


# -------------------------------------------------------------------------------
# Redshift
# -------------------------------------------------------------------------------
class Redshift:
    """SQL through the Redshift Data API, one statement at a time."""

    def __init__(self, cluster: str, database: str, user: str, region: str) -> None:
        """A Data API client for this cluster, database and user."""
        self.client = boto3.client("redshift-data", region_name=region)
        self.target = {"ClusterIdentifier": cluster, "Database": database, "DbUser": user}

    def run(self, sql: str, timeout: float = 600) -> None:
        """Run one statement and wait for it, raising its error if it fails."""
        sid = self.client.execute_statement(Sql=sql, **self.target)["Id"]
        state = wait(
            lambda: self.client.describe_statement(Id=sid),
            lambda s: s["Status"] in ("FINISHED", "FAILED", "ABORTED"),
            f"statement {sid}",
            timeout,
            0.5,
        )
        if state["Status"] != "FINISHED":
            raise RuntimeError(f"statement {sid} {state['Status']}: {state.get('Error')}")


# -------------------------------------------------------------------------------
# Export, load, apply, join and serve
# -------------------------------------------------------------------------------
def main() -> None:
    """Export, load, apply, join and serve; compare with the store; clean up."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="a HeadFeatureStore directory")
    ap.add_argument("--entities", required=True, help="parquet of client_id, event_timestamp and optionally id, one row per stored row")
    ap.add_argument("--rows", type=int, default=2000, help="the first entities to export")
    ap.add_argument("--out", default="feast_export", help="local directory for the export")
    ap.add_argument("--bucket", help="a new bucket for the run (default eventgpt-heads-<run id>)")
    ap.add_argument("--role", default="arn:aws:iam::123456789012:role/redshift-copy")
    ap.add_argument("--cluster", default="analytics")
    ap.add_argument("--database", default="oblako")
    ap.add_argument("--user", default="oblako")
    ap.add_argument("--region", default="us-east-1")
    a = ap.parse_args()
    t0, run = time.time(), run_id()
    bucket = a.bucket or f"eventgpt-heads-{run}"
    entities, ids = load_entities(a.entities, a.rows)
    store = HeadFeatureStore(a.store)
    groups = column_groups(store.columns())
    tables = [f"heads_{k}_{run}" for k in range(len(groups))]
    print(f"run {run}: {len(store.columns()):,} columns in {len(groups)} groups of {[len(g) for g in groups]}; {len(ids):,} rows")
    checks, cleanup = Checks(t0), Cleanup()
    s3 = boto3.client("s3", region_name=a.region)
    sql = Redshift(a.cluster, a.database, a.user, a.region)
    try:
        new_bucket(s3, bucket, a.region, cleanup)
        config = RepoConfig(
            project=f"eventgpt_heads_{run}",
            provider="aws",
            registry=f"s3://{bucket}/feast/registry.db",
            offline_store=RedshiftOfflineStoreConfig(
                cluster_id=a.cluster,
                region=a.region,
                database=a.database,
                user=a.user,
                s3_staging_location=f"s3://{bucket}/feast",
                iam_role=a.role,
            ),
            online_store=DynamoDBOnlineStoreConfig(region=a.region),
            entity_key_serialization_version=3,
        )
        fs = FeatureStore(config=config)
        client = Entity(name="client", join_keys=["client_id"], value_type=ValueType.STRING)
        views = []
        for k, (table, cols) in enumerate(zip(tables, groups, strict=True)):
            out = store.export_feast(Path(a.out) / table, ids, entities, columns=cols, sql_names=True)
            for part in sorted(out.glob("part-*.parquet")):
                s3.upload_file(str(part), bucket, f"{table}/{part.name}")
            sql.run(redshift_table(store, table, {"client_id": "varchar(64)"}, cols, sql_names=True))  # fails if it exists
            cleanup.add(f"table {table}", lambda t=table: sql.run(f'DROP TABLE "{t}"'))
            sql.run(f"COPY \"{table}\" FROM 's3://{bucket}/{table}/' IAM_ROLE '{a.role}' FORMAT AS PARQUET")
            source = RedshiftSource(
                name=f"{table}_source", table=table, timestamp_field="event_timestamp", created_timestamp_column="created_timestamp"
            )
            views.append(
                feature_view(store, f"heads_{k}", [client], source, ttl=timedelta(days=62), columns=cols, online=k == 0, sql_names=True)
            )
            print(f"  {table}: {len(cols):,} columns exported, staged and loaded ({time.time() - t0:.0f}s)")
        fs.apply([client, *views])
        cleanup.add("Feast project", fs.teardown)
        print(f"applied {len(fs.list_feature_views())} views ({time.time() - t0:.0f}s)")

        # training: labels half a month after sampled cuts get each client's latest cut at or before them
        picks = [g[0] for g in groups]
        sample = entities.iloc[:: max(1, len(entities) // 40)].head(40)
        labels = sample.assign(event_timestamp=sample["event_timestamp"] + timedelta(days=15)).reset_index(drop=True)
        hist = fs.get_historical_features(labels, [f"heads_{k}:{to_sql_names([c])[0]}" for k, c in enumerate(picks)]).to_df()
        hist["event_timestamp"] = pd.to_datetime(hist["event_timestamp"], utc=True)  # some offline stores drop the zone
        hist = labels.merge(hist, on=["client_id", "event_timestamp"], how="left")  # back in the labels' order
        want = store.read([ids[i] for i in as_of(entities, labels)], columns=picks)
        checks.check(f"point-in-time join, {len(labels)} labels x {len(picks)} views", same(hist[to_sql_names(picks)], want))

        # serving: the latest state of each client, from DynamoDB; materialize loads every cut, not only the last ttl
        start, end = entities["event_timestamp"].min(), entities["event_timestamp"].max() + timedelta(days=1)
        fs.materialize(start_date=start.to_pydatetime(), end_date=end.to_pydatetime())
        some = list(entities["client_id"].unique()[:5])
        names = to_sql_names(groups[0][:3])
        online = fs.get_online_features([f"heads_0:{n}" for n in names], [{"client_id": c} for c in some]).to_dict()
        latest = (
            entities.reset_index().sort_values("event_timestamp").groupby("client_id").tail(1).set_index("client_id").loc[some, "index"]
        )
        want = store.read([ids[i] for i in latest], columns=groups[0][:3])
        checks.check(
            f"online, {len(some)} clients x {len(names)} features", same(np.array([online[n] for n in names], dtype=float).T, want)
        )
    finally:
        cleanup.run()
        print(f"cleaned up ({time.time() - t0:.0f}s)")
    checks.finish()


if __name__ == "__main__":
    main()
