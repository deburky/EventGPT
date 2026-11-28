# Feature stores

End-to-end runs of a `HeadFeatureStore` from `eventgpt.feature_engineering`, which holds attention features, EventGPT
embeddings or plain tabular features, through a feature store. Each script checks what the feature store returns
against the store itself and exits with status 1 if anything differs.

| Script | Path | Checks |
|---|---|---|
| `feast_postgres.py` | one Feast view per store in PostgreSQL tables (`postgres_table`), a feature service over all of them, PostgreSQL online | point-in-time training set, online reads |
| `feast_redshift.py` | `export_feast`, S3, `COPY` into Redshift, Feast with a `RedshiftSource`, DynamoDB online | point-in-time join, online reads |
| `sagemaker_athena.py` | SageMaker Feature Store groups, `put_records`, the offline store's Glue table | online reads and a late write, offline rows, point-in-time query in Athena |

Every script takes an entities parquet with one row per stored row: `client_id`, `event_timestamp` and optionally
`id`, the row's store id (by default the rows are ids 0, 1, 2, ...). A wide store is split with `column_groups`, under
the 1,600 columns of a PostgreSQL or Redshift table and SageMaker's 2,500 features per group.

Tables, feature groups, buckets and Feast projects carry a run id, and a run removes only what it created. A bucket
passed with `--bucket` must not exist yet. On AWS the SageMaker run waits for each group to be created and for offline
delivery, which takes up to about 15 minutes there.

## Running on oblako

The defaults point at [oblako](https://github.com/almostly/oblako), a local AWS:

```bash
uv tool install 'oblako[sagemaker]>=0.7.5'
oblako up && oblako up redshift-data && oblako up sagemaker && oblako up athena
oblako configure

uv run --with 'feast[postgres]==0.68.0' python examples/feature_store/feast_postgres.py \
    --view eventgpt_embedding=features/embedding --view engineered=features/tabular --entities entities.parquet
AWS_PROFILE=oblako uv run --with 'feast[aws]==0.68.0' python examples/feature_store/feast_redshift.py \
    --store features/heads --entities entities.parquet
AWS_PROFILE=oblako uv run --with boto3 python examples/feature_store/sagemaker_athena.py \
    --store features/heads --entities entities.parquet
```

On AWS, pass your own region and IAM role, for Redshift the cluster, database and user, and for PostgreSQL the RDS
host and credentials (`--sslmode require`).

## Results on MBD-mini

These are 2,000 client-months of 172 clients on oblako 0.7.5, and every comparison matched.

| Script | Stores | Time |
|---|---|---|
| `feast_postgres.py` | 32 principal components of the mean EventGPT history state, and the 114 engineered features | under 5 s |
| `feast_redshift.py` | 4,536 head features in 3 tables | about 30 s |
| `sagemaker_athena.py` | 4,536 head features in 2 groups | about 9 minutes |
