"""A HeadFeatureStore in SageMaker Feature Store: feature groups, PutRecord, online reads and Athena point in time.

The store's columns are split under SageMaker's 2,500 features per group, and the rows are put in shuffled order with
put_records. The online store (GetRecord, BatchGetRecord) is checked against each client's latest state, including a
late write of an older cut, and the offline store against every row: the Parquet under the group's resolved S3
location, once delivered, and a point-in-time query in Athena on the group's Glue table. The script exits with status 1
if any check differs. Every name carries a run id, and the run removes only what it created.

The defaults point at oblako 0.7.5 or later (https://github.com/almostly/oblako), a local AWS, installed with the
sagemaker extra and started with `oblako up sagemaker` and `oblako up athena`. On AWS pass your own role and region;
offline delivery takes up to about 15 minutes there, which the run waits for.

    AWS_PROFILE=oblako uv run --with boto3 python examples/feature_store/sagemaker_athena.py \
        --store features/ --entities entities.parquet --rows 2000
"""

from __future__ import annotations

import argparse
import io
import time
from typing import Any

import boto3
import numpy as np
import pandas as pd
from _common import Checks, Cleanup, load_entities, new_bucket, run_id, same, wait

from eventgpt.feature_engineering import (
    SAGEMAKER_MAX_FEATURES,
    HeadFeatureStore,
    column_groups,
    feature_definitions,
    put_records,
    sagemaker_names,
)


# -------------------------------------------------------------------------------
# Athena and the offline store
# -------------------------------------------------------------------------------
def athena_rows(athena: Any, sql: str, database: str, output: str, timeout: float = 600) -> list[list[str | None]]:
    """The rows of an Athena query, after waiting for it to finish."""
    qid = athena.start_query_execution(
        QueryString=sql, QueryExecutionContext={"Database": database}, ResultConfiguration={"OutputLocation": output}
    )["QueryExecutionId"]
    state = wait(
        lambda: athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"],
        lambda s: s["State"] not in ("QUEUED", "RUNNING"),
        f"Athena query {qid}",
        timeout,
        0.5,
    )
    if state["State"] != "SUCCEEDED":
        raise RuntimeError(f"Athena query {qid} {state['State']}: {state.get('StateChangeReason')}")
    out = []
    for page in athena.get_paginator("get_query_results").paginate(QueryExecutionId=qid):
        out += [[d.get("VarCharValue") for d in r["Data"]] for r in page["ResultSet"]["Rows"]]
    return out[1:]


class OfflineRows:
    """The rows delivered to a group's offline store so far, each Parquet object read once."""

    def __init__(self, s3: Any, bucket: str, prefix: str) -> None:
        """Nothing read yet from the group's resolved S3 location."""
        self.s3, self.bucket, self.prefix = s3, bucket, prefix
        self.parts: dict[str, pd.DataFrame] = {}

    def read(self) -> pd.DataFrame:
        """Every row delivered so far, reading only the objects not read before."""
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".parquet") and obj["Key"] not in self.parts:
                    body = self.s3.get_object(Bucket=self.bucket, Key=obj["Key"])["Body"].read()
                    self.parts[obj["Key"]] = pd.read_parquet(io.BytesIO(body))
        if not self.parts:
            return pd.DataFrame(columns=["client_id", "event_time"])
        off = pd.concat(self.parts.values(), ignore_index=True)
        off["event_time"] = pd.to_datetime(off["event_time"], utc=True)
        return off


def number(v: str | None) -> float:
    """A feature value as SageMaker or Athena gives it, missing as NaN."""
    return float("nan") if v is None else float(v)


# -------------------------------------------------------------------------------
# Groups, records and reads
# -------------------------------------------------------------------------------
def main() -> None:
    """Create the groups, put the records, read them back online and offline, compare with the store, clean up."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="a HeadFeatureStore directory")
    ap.add_argument("--entities", required=True, help="parquet of client_id, event_timestamp and optionally id, one row per stored row")
    ap.add_argument("--rows", type=int, default=2000, help="the first entities to put")
    ap.add_argument("--bucket", help="a new bucket for the run (default eventgpt-sm-<run id>)")
    ap.add_argument("--role", default="arn:aws:iam::000000000000:role/oblako")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--offline-timeout", type=float, default=1800, help="seconds to wait for offline delivery")
    a = ap.parse_args()
    t0, run = time.time(), run_id()
    bucket = a.bucket or f"eventgpt-sm-{run}"
    entities, ids = load_entities(a.entities, a.rows)
    n_rows = len(entities)
    store = HeadFeatureStore(a.store)
    groups = column_groups(store.columns(), max_columns=SAGEMAKER_MAX_FEATURES - 2)
    names = [f"heads-{k}-{run}" for k in range(len(groups))]
    sizes, n_clients = [len(g) for g in groups], entities["client_id"].nunique()
    print(f"run {run}: {len(store.columns()):,} columns in {len(groups)} groups of {sizes}; {n_clients} clients")
    sm, rt, s3, athena, glue = (
        boto3.client(s, region_name=a.region) for s in ("sagemaker", "sagemaker-featurestore-runtime", "s3", "athena", "glue")
    )
    checks, cleanup = Checks(t0), Cleanup()
    shuffled = np.random.default_rng(0).permutation(n_rows)  # out of time order: put_records orders each id's writes
    try:
        new_bucket(s3, bucket, a.region, cleanup)
        for name, cols in zip(names, groups, strict=True):
            sm.create_feature_group(
                FeatureGroupName=name,
                RecordIdentifierFeatureName="client_id",
                EventTimeFeatureName="event_time",
                FeatureDefinitions=feature_definitions(store, "client_id", "event_time", cols),
                OnlineStoreConfig={"EnableOnlineStore": True},
                OfflineStoreConfig={"S3StorageConfig": {"S3Uri": f"s3://{bucket}/offline"}},
                RoleArn=a.role,
                Description=f"{len(cols)} features of {a.store}",
            )
            cleanup.add(f"feature group {name}", lambda n=name: sm.delete_feature_group(FeatureGroupName=n))
            desc = wait(
                lambda n=name: sm.describe_feature_group(FeatureGroupName=n),
                lambda d: d["FeatureGroupStatus"] != "Creating",
                f"group {name}",
                900,
                2,
            )
            if desc["FeatureGroupStatus"] != "Created":
                raise RuntimeError(f"group {name} {desc['FeatureGroupStatus']}: {desc.get('FailureReason')}")
            cat = desc["OfflineStoreConfig"]["DataCatalogConfig"]  # SageMaker leaves the Glue table behind
            cleanup.add(f"Glue table {cat['TableName']}", lambda c=cat: glue.delete_table(DatabaseName=c["Database"], Name=c["TableName"]))
            table = pd.concat(
                [entities.iloc[shuffled].reset_index(drop=True), store.read([ids[i] for i in shuffled], columns=cols)], axis=1
            )
            n = put_records(rt, name, table, "client_id", "event_timestamp", columns=cols, workers=a.workers)
            print(f"  {name}: {len(cols):,} features, {n:,} records put ({time.time() - t0:.0f}s)")

        # online: each client's latest cut, by GetRecord and BatchGetRecord
        by_time = entities.reset_index().sort_values("event_timestamp")
        clients = list(entities["client_id"].unique()[:10])
        last = by_time.groupby("client_id").tail(1).set_index("client_id").loc[clients, "index"]
        for name, cols in zip(names, groups, strict=True):
            pick = cols[:: max(1, len(cols) // 5)][:5]
            got = []
            for c in clients:
                rec = {
                    f["FeatureName"]: f["ValueAsString"]
                    for f in rt.get_record(FeatureGroupName=name, RecordIdentifierValueAsString=c)["Record"]
                }
                got.append([number(rec.get(s)) for s in sagemaker_names(pick)])  # a missing value is left out of the record
            checks.check(
                f"online {name}, {len(clients)} clients x {len(pick)} features", same(got, store.read([ids[i] for i in last], columns=pick))
            )
        batch = rt.batch_get_record(Identifiers=[{"FeatureGroupName": names[0], "RecordIdentifiersValueAsString": clients}])
        checks.check(f"BatchGetRecord, {len(clients)} clients", len(batch["Records"]) == len(clients))

        # an older cut written after the latest one: the online store keeps the latest event time
        first = by_time.groupby("client_id").head(1).set_index("client_id").loc[clients[0], "index"]
        old = pd.concat([entities.iloc[[first]].reset_index(drop=True), store.read([ids[first]], columns=groups[0])], axis=1)
        put_records(rt, names[0], old, "client_id", "event_timestamp", columns=groups[0])
        rec = {
            f["FeatureName"]: f["ValueAsString"]
            for f in rt.get_record(FeatureGroupName=names[0], RecordIdentifierValueAsString=clients[0])["Record"]
        }
        latest = entities["event_timestamp"].iloc[last.iloc[0]]
        checks.check(
            f"late write of an older cut, online still at {rec['event_time'][:10]}", rec["event_time"][:10] == f"{latest:%Y-%m-%d}"
        )

        # offline: every row once delivered (a retried put may deliver one twice), and point in time through Athena
        for name, cols in zip(names, groups, strict=True):
            desc = sm.describe_feature_group(FeatureGroupName=name)["OfflineStoreConfig"]
            rows = OfflineRows(s3, bucket, desc["S3StorageConfig"]["ResolvedOutputS3Uri"].removeprefix(f"s3://{bucket}/"))
            off = wait(
                rows.read,
                lambda t: len(t[["client_id", "event_time"]].drop_duplicates()) >= n_rows,
                f"offline {name}",
                a.offline_timeout,
                30,
            )
            off = off.drop_duplicates(["client_id", "event_time"], keep="last")
            pick = sagemaker_names(cols[:3])
            mine = pd.concat([entities[["client_id"]], store.read(ids, columns=cols[:3]).set_axis(pick, axis=1)], axis=1)
            mine["event_time"] = entities["event_timestamp"]
            both = mine.merge(off, on=["client_id", "event_time"], how="left", suffixes=("_store", ""))
            checks.check(f"offline {name}, {len(off):,} rows", len(off) == n_rows and same(both[pick], both[[f"{c}_store" for c in pick]]))
            cat = desc["DataCatalogConfig"]
            for cutoff in sorted(mine["event_time"].unique())[1::4][:3]:
                stamp = pd.Timestamp(cutoff).strftime("%Y-%m-%dT%H:%M:%SZ")
                sql = f"""SELECT client_id, {pick[0]} FROM (
                    SELECT *, row_number() OVER (PARTITION BY client_id
                        ORDER BY event_time DESC, api_invocation_time DESC, write_time DESC) AS rn
                    FROM "{cat["Database"]}"."{cat["TableName"]}" WHERE event_time <= '{stamp}'
                ) WHERE rn = 1 AND NOT is_deleted"""
                back = dict(athena_rows(athena, sql, cat["Database"], f"s3://{bucket}/athena/"))
                seen = (
                    mine[mine["event_time"] <= cutoff]
                    .sort_values("event_time")
                    .groupby("client_id")
                    .tail(1)
                    .set_index("client_id")[pick[0]]
                )
                ok = set(back) == set(seen.index) and same([number(back[c]) for c in seen.index], seen)
                checks.check(f"  Athena as of {stamp[:10]}, {len(back)} clients", ok)
    finally:
        cleanup.run()
        print(f"cleaned up ({time.time() - t0:.0f}s)")
    checks.finish()


if __name__ == "__main__":
    main()
