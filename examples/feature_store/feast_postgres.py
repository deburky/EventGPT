"""HeadFeatureStores through Feast on PostgreSQL: one view per store, a feature service, a training set and online reads.

Each --view NAME=STORE exports a store (an EventGPT embedding, engineered tabular features, attention features), loads
it into a PostgreSQL table made by postgres_table, and declares a Feast view of it, split by column_groups when wider
than a table. A feature service joins every view: get_historical_features gives each label every view's state at its
time, and materialize serves the latest state of each client from PostgreSQL as the online store. Every read is checked
against the stores; the script exits with status 1 if any differs. Tables and the Feast project carry a run id, and the
run removes only what it created. The defaults point at the PostgreSQL of oblako (https://github.com/almostly/oblako),
started with `oblako up rds`.

    uv run --with 'feast[postgres]==0.68.0' python examples/feature_store/feast_postgres.py \
        --view eventgpt_embedding=features/embedding --view engineered=features/tabular --entities entities.parquet
"""

from __future__ import annotations

import argparse
import re
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from _common import Checks, Cleanup, as_of, load_entities, run_id, same
from feast import Entity, FeatureService, FeatureStore, RepoConfig, ValueType
from feast.infra.offline_stores.contrib.postgres_offline_store.postgres import PostgreSQLOfflineStoreConfig
from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import PostgreSQLSource
from feast.infra.online_stores.postgres_online_store.postgres import PostgreSQLOnlineStoreConfig
from psycopg import sql

from eventgpt.feature_engineering import POSTGRES_MAX_COLUMNS, HeadFeatureStore, column_groups, feature_view, postgres_table, to_sql_names


# -------------------------------------------------------------------------------
# Loading
# -------------------------------------------------------------------------------
def load(conn: psycopg.Connection, table: str, export: Path) -> int:
    """Copy every part of an export_feast directory into its table; the number of rows copied."""
    n = 0
    for part in sorted(export.glob("part-*.parquet")):
        frame = pd.read_parquet(part)
        copy_sql = sql.SQL("COPY {} ({}) FROM STDIN").format(sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, frame.columns)))
        values = frame.astype(object).where(frame.notna(), None)  # missing values as NULL, not as NaN
        with conn.cursor() as cur, cur.copy(copy_sql) as copy:
            for row in values.itertuples(index=False):
                copy.write_row(row)
        n += len(frame)
    conn.commit()
    return n


def drop(conn: psycopg.Connection, table: str) -> None:
    """Drop a table this run created, after ending any failed transaction."""
    conn.rollback()
    conn.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(table)))
    conn.commit()


# -------------------------------------------------------------------------------
# Export, load, apply, join and serve
# -------------------------------------------------------------------------------
def main() -> None:
    """Export and load each store, apply the views and the service, join and serve; compare with the stores; clean up."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="append", required=True, metavar="NAME=STORE", help="a view name and its HeadFeatureStore directory")
    ap.add_argument("--entities", required=True, help="parquet of client_id, event_timestamp and optionally id, one row per stored row")
    ap.add_argument("--rows", type=int, default=2000, help="the first entities to export")
    ap.add_argument("--labels", type=int, default=200, help="labels in the training set")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=5432)
    ap.add_argument("--database", default="oblako")
    ap.add_argument("--user", default="oblako")
    ap.add_argument("--password", default="oblako")
    ap.add_argument("--sslmode", default="prefer", help="prefer works on oblako, which has no SSL; Feast's own default is require")
    a = ap.parse_args()
    t0, run = time.time(), run_id()
    entities, ids = load_entities(a.entities, a.rows)
    stores = {name: HeadFeatureStore(path) for name, path in (v.split("=", 1) for v in a.view)}
    bad = [n for n in stores if not re.fullmatch(r"[a-z_][a-z0-9_]*", n)]
    assert not bad, f"view names must be lower-case identifiers (letters, digits, _): {bad}"
    checks, cleanup = Checks(t0), Cleanup()
    work = Path(tempfile.mkdtemp(prefix=f"feast_postgres_{run}_"))
    pg = {"host": a.host, "port": a.port, "database": a.database, "user": a.user, "password": a.password, "sslmode": a.sslmode}
    conn = psycopg.connect(dbname=a.database, host=a.host, port=a.port, user=a.user, password=a.password, sslmode=a.sslmode)
    print(f"run {run}: {', '.join(f'{n} ({len(s.columns())} columns)' for n, s in stores.items())}; {len(ids):,} rows")
    try:
        config = RepoConfig(
            project=f"eventgpt_{run}",
            provider="local",
            registry=str(work / "registry.db"),
            offline_store=PostgreSQLOfflineStoreConfig(**pg),
            online_store=PostgreSQLOnlineStoreConfig(**pg),
            entity_key_serialization_version=3,
        )
        fs = FeatureStore(config=config)
        client = Entity(name="client", join_keys=["client_id"], value_type=ValueType.STRING)
        views, parts = [], []  # parts: (view name, store, stored columns)
        for name, store in stores.items():
            groups = column_groups(store.columns(), max_columns=POSTGRES_MAX_COLUMNS - 3)
            for k, cols in enumerate(groups):
                view = name if len(groups) == 1 else f"{name}_{k}"
                table = f"{view}_{run}"
                export = store.export_feast(work / table, ids, entities, columns=cols, sql_names=True)
                with conn.cursor() as cur:
                    cur.execute(postgres_table(store, table, {"client_id": "text"}, cols, sql_names=True))  # fails if it exists
                conn.commit()
                cleanup.add(f"table {table}", lambda t=table: drop(conn, t))
                n = load(conn, table, export)
                source = PostgreSQLSource(
                    name=f"{table}_source", table=table, timestamp_field="event_timestamp", created_timestamp_column="created_timestamp"
                )
                views.append(feature_view(store, view, [client], source, ttl=timedelta(days=62), columns=cols, online=True, sql_names=True))
                parts.append((view, store, cols))
                print(f"  {view}: {len(cols)} columns, {n:,} rows in {table} ({time.time() - t0:.0f}s)")
        service = FeatureService(name="training", features=views, description=f"every view of run {run}")
        fs.apply([client, *views, service])
        cleanup.add("Feast project", fs.teardown)
        for v in fs.list_feature_views():
            print(f"  view {v.name}: {len(v.features)} features, tags {sorted(v.tags)}")

        # training: labels half a month after sampled cuts get every view's latest cut at or before them
        sample = entities.iloc[np.linspace(0, len(entities) - 1, min(a.labels, len(entities))).astype(int)]
        labels = sample.assign(event_timestamp=sample["event_timestamp"] + timedelta(days=15)).reset_index(drop=True)
        hist = fs.get_historical_features(labels, fs.get_feature_service("training")).to_df()
        hist["event_timestamp"] = pd.to_datetime(hist["event_timestamp"], utc=True)  # some offline stores drop the zone
        hist = labels.merge(hist, on=["client_id", "event_timestamp"], how="left")  # back in the labels' order
        at = [ids[i] for i in as_of(entities, labels)]
        print(f"training set: {hist.shape[0]} labels x {hist.shape[1] - 2} features ({time.time() - t0:.0f}s)")
        for view, store, cols in parts:
            checks.check(f"  point in time, {view}", same(hist[to_sql_names(cols)], store.read(at, columns=cols)))

        # serving: each client's latest state from the PostgreSQL online store
        start, end = entities["event_timestamp"].min(), entities["event_timestamp"].max() + timedelta(days=1)
        fs.materialize(start_date=start.to_pydatetime(), end_date=end.to_pydatetime())
        some = list(entities["client_id"].unique()[:10])
        online = fs.get_online_features(fs.get_feature_service("training"), [{"client_id": c} for c in some]).to_df()
        latest = (
            entities.reset_index().sort_values("event_timestamp").groupby("client_id").tail(1).set_index("client_id").loc[some, "index"]
        )
        print(f"online: {len(some)} clients x {online.shape[1] - 1} features ({time.time() - t0:.0f}s)")
        for view, store, cols in parts:
            checks.check(f"  online, {view}", same(online[to_sql_names(cols)], store.read([ids[i] for i in latest], columns=cols)))
    finally:
        cleanup.run()
        conn.close()
        print(f"cleaned up ({time.time() - t0:.0f}s)")
    checks.finish()


if __name__ == "__main__":
    main()
