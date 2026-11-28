"""Stanford SNAP MOOC loader using the shared pre-event user protocol."""
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from src.data.wikipedia import build_pre_event_bundle

SOURCE = "https://snap.stanford.edu/data/act-mooc.html"
FEATURE_COLUMNS = tuple(f"FEATURE{i}" for i in range(4))


def load_mooc_causal(archive, output_dir, dataset_name="mooc",
                     split_ratio=(0.70, 0.15, 0.15), export_labels=False, causal_block_rows=None):
    archive = Path(archive)
    with tarfile.open(archive, "r:gz") as tar:
        def read_table(name):
            wanted = f"act-mooc/{name}.tsv"
            entries = [item for item in tar.getmembers() if item.name == wanted]
            if len(entries) != 1 or not entries[0].isfile():
                raise ValueError(f"Expected a unique regular MOOC table: {name}")
            with tar.extractfile(entries[0]) as stream:
                table = pd.read_csv(stream, sep="\t").set_index("ACTIONID", verify_integrity=True)
                if not pd.api.types.is_integer_dtype(table.index) or (table.index < 0).any():
                    raise ValueError(f"Invalid ACTIONID in {name}")
                return table

        actions = read_table("mooc_actions")
        features = read_table("mooc_action_features")
        labels = read_table("mooc_action_labels") if export_labels else None

    for table in [features] + ([labels] if labels is not None else []):
        if len(table) != len(actions) or not actions.index.difference(table.index).empty:
            raise ValueError("MOOC ACTIONID sets differ across tables")
    if set(actions.columns) != {"USERID", "TARGETID", "TIMESTAMP"} or set(features.columns) != set(FEATURE_COLUMNS):
        raise ValueError("Unexpected official MOOC action or feature schema")
    if actions.isna().any().any() or features.isna().any().any():
        raise ValueError("Missing MOOC action or attribute")
    if not actions["TIMESTAMP"].is_monotonic_increasing:
        raise ValueError("MOOC action timestamps are out of order")
    for column in ("USERID", "TARGETID"):
        if not pd.api.types.is_integer_dtype(actions[column]) or (actions[column] < 0).any():
            raise ValueError(f"Invalid MOOC {column}")
    state = labels["LABEL"].reindex(actions.index).to_numpy() if labels is not None else None
    if state is not None and not np.isin(state, [0, 1]).all():
        raise ValueError("MOOC labels must be binary")
    return build_pre_event_bundle(
        actions["USERID"].to_numpy(), actions["TARGETID"].to_numpy(),
        actions["TIMESTAMP"].to_numpy(), actions.index.to_numpy(dtype=np.int64),
        features.loc[actions.index, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32), state, output_dir,
        dataset_name, split_ratio, True, archive, SOURCE, "post-action course dropout", causal_block_rows,
    )


def write_synthetic_mooc(jodie_csv, archive):
    """Encode controlled synthetic events in the official three-table schema."""
    import io

    d = pd.read_csv(jodie_csv)
    d.index.name = "ACTIONID"
    tables = {
        "mooc_actions": d[["user_id", "item_id", "timestamp"]].rename(
            columns={"user_id":"USERID", "item_id":"TARGETID", "timestamp":"TIMESTAMP"}),
        "mooc_action_features": d[[f"f{i}" for i in range(4)]].set_axis(FEATURE_COLUMNS, axis=1),
        "mooc_action_labels": d[["state_label"]].rename(columns={"state_label":"LABEL"}),
    }
    with tarfile.open(archive, "w:gz") as tar:
        for name, table in tables.items():
            payload = table.to_csv(sep="\t").encode("utf-8")
            entry = tarfile.TarInfo(f"act-mooc/{name}.tsv")
            entry.size = len(payload)
            tar.addfile(entry, io.BytesIO(payload))
    return archive
