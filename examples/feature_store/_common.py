"""What the feature store examples share: entities, checks, bounded waits, cleanup and run-scoped names."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import pandas as pd

T = TypeVar("T")


# -------------------------------------------------------------------------------
# Entities
# -------------------------------------------------------------------------------
def load_entities(path: str, rows: int) -> tuple[pd.DataFrame, list[Any]]:
    """The first rows of an entities parquet and the store ids they stand for.

    The parquet has client_id and event_timestamp, and optionally id, the store id of each row; without it the rows are
    the store ids 0, 1, 2, ... in order. client_id is read as a string, the entity's type in every example, and the
    timestamp as UTC.
    """
    table = pd.read_parquet(path).iloc[:rows].reset_index(drop=True)
    missing = {"client_id", "event_timestamp"} - set(table.columns)
    assert not missing, f"{path} has no {sorted(missing)} column"
    ids = table["id"].tolist() if "id" in table.columns else list(range(len(table)))
    entities = pd.DataFrame(
        {"client_id": table["client_id"].astype(str), "event_timestamp": pd.to_datetime(table["event_timestamp"], utc=True)}
    )
    return entities, ids


def as_of(entities: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    """For each label (client_id, event_timestamp), the position in entities of the client's latest cut at or before it.

    This is what a point-in-time join returns; -1 where the client has no cut by then.
    """
    cuts = entities.reset_index(names="position").sort_values("event_timestamp")
    asked = labels[["client_id", "event_timestamp"]].reset_index(names="label").sort_values("event_timestamp")
    hit = pd.merge_asof(asked, cuts, on="event_timestamp", by="client_id").sort_values("label")
    return hit["position"].fillna(-1).astype(int).to_numpy()


def numbers(x: Any) -> np.ndarray:
    """A table or array as float64, with None, NaN and pd.NA all as NaN."""
    frame = pd.DataFrame(np.asarray(x, dtype=object))
    return frame.where(frame.notna(), np.nan).astype("float64").to_numpy()


def same(got: Any, want: Any) -> bool:
    """Whether two tables or arrays of numbers match as float32, a missing value matching a missing value."""
    g, w = (numbers(x) for x in (got, want))
    return g.shape == w.shape and bool(np.allclose(g.astype(np.float32), w.astype(np.float32), rtol=1e-6, atol=0, equal_nan=True))


# -------------------------------------------------------------------------------
# Checks, waits and cleanup
# -------------------------------------------------------------------------------
class Checks:
    """Comparisons with the store, printed as they run; finish() exits with status 1 if any failed."""

    def __init__(self, t0: float) -> None:
        """No checks yet; times are printed from t0."""
        self.t0 = t0
        self.failed: list[str] = []

    def check(self, what: str, ok: bool) -> None:
        """Print one comparison and remember it if it failed."""
        print(f"{what}: {'equal to the store' if ok else 'DIFFERENT from the store'} ({time.time() - self.t0:.0f}s)", flush=True)
        if not ok:
            self.failed.append(what)

    def finish(self) -> None:
        """Exit with status 1, naming the failed checks, if there are any."""
        if self.failed:
            raise SystemExit(f"{len(self.failed)} checks failed: {self.failed}")
        print("every check matched the store")


def wait(poll: Callable[[], T], done: Callable[[T], bool], what: str, timeout: float = 900, every: float = 1.0) -> T:  # noqa: UP047  pydocstyle cannot parse def wait[T]
    """Call poll until done(result), or raise TimeoutError with the last result after timeout seconds."""
    deadline = time.time() + timeout
    while not done(result := poll()):
        if time.time() > deadline:
            raise TimeoutError(f"{what} not done after {timeout:.0f}s, last: {result}")
        time.sleep(every)
    return result


class Cleanup:
    """Undo steps, registered as each resource is created and run newest first; a failing step does not stop the rest."""

    def __init__(self) -> None:
        """Nothing to undo yet."""
        self.steps: list[tuple[str, Callable[[], Any]]] = []

    def add(self, what: str, undo: Callable[[], Any]) -> None:
        """Register the undoing of a resource this run created."""
        self.steps.append((what, undo))

    def run(self) -> None:
        """Run every step, newest first, printing the ones that fail."""
        for what, undo in reversed(self.steps):
            try:
                undo()
            except Exception as e:  # noqa: BLE001  report it and go on with the rest
                print(f"  cleanup of {what} failed: {type(e).__name__}: {e}")
        self.steps = []


def run_id() -> str:
    """A short id for this run, so its tables, groups and projects never take the name of existing ones."""
    return uuid.uuid4().hex[:8]


# -------------------------------------------------------------------------------
# S3
# -------------------------------------------------------------------------------
def new_bucket(s3: Any, bucket: str, region: str, cleanup: Cleanup) -> None:
    """Create a bucket for this run and register its removal; an existing bucket is refused, never emptied."""
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        pass
    else:
        raise SystemExit(f"bucket {bucket} exists: pass --bucket with a new name, the run removes the bucket it creates")
    config = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
    s3.create_bucket(Bucket=bucket, **config)

    def remove() -> None:
        """Delete every object of the run's bucket, then the bucket."""
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
            for obj in page.get("Contents", []):
                s3.delete_object(Bucket=bucket, Key=obj["Key"])
        s3.delete_bucket(Bucket=bucket)

    cleanup.add(f"bucket {bucket}", remove)
