"""Typed event interchange and validation-only endpoints for Phase-2 candidates."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def protocol():
    path = Path(__file__).resolve().parents[2] / "configs/phase2_validation_protocol.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def model_fields(events, spec):
    fields = spec["event_fields"]
    if set(events.columns) != set(fields):
        raise ValueError("Unexpected model-input columns")
    if (events.isna().any().any() or events.event_id.duplicated().any()
            or not np.isfinite(events.timestamp).all() or not events.timestamp.is_monotonic_increasing):
        raise ValueError("Invalid event identity or chronology")
    return events.loc[:,fields]


def topology_events(dataset, source, cutoff):
    """Project identity and time only. Preserve original row ID before stable chronology sort."""
    if dataset == "bitcoin_otc":
        data = pd.read_csv(source, header=None, usecols=[0,1,3])
    elif dataset == "uci_message":
        data = pd.read_csv(source, header=None, sep=r"\s+")
    else:
        raise ValueError(dataset)
    data.columns = ["user_id","item_id","timestamp"]
    data["event_id"] = np.arange(len(data))
    return model_fields(data.loc[data.timestamp<=cutoff].sort_values(["timestamp","event_id"]),protocol())


def validation_targets(dataset, events, spec, *, observed=None, split_end):
    """Build isolated outcomes on a single locked validation split; never pass them to the model."""
    events = model_fields(events,spec)
    if events.empty or events.timestamp.max()>split_end:
        raise ValueError("Invalid validation horizon")
    rule = spec["datasets"][dataset]["label"]
    if rule == "next_strictly_later_source_timestamp_within_60_seconds":
        times = events[["user_id","timestamp"]].drop_duplicates().copy()
        times["next_time"] = times.groupby("user_id").timestamp.shift(-1)
        values = events.merge(times,on=["user_id","timestamp"],validate="many_to_one")
        values["y_true"] = ((values.next_time-values.timestamp)<=60).astype(int)
        return values.loc[values.timestamp+60<=split_end,["event_id","y_true"]]
    col = {"rating_less_than_zero":"rating","published_binary_state":"state_label"}[rule]
    if observed is None or set(observed.columns)!={"event_id",col}:
        raise ValueError("Invalid independent outcome schema")
    values = events[["event_id"]].merge(observed,on="event_id",how="outer",indicator=True,validate="one_to_one")
    if (values._merge!="both").any() or values[col].isna().any():
        raise ValueError("Incomplete outcome alignment")
    if rule=="published_binary_state":
        if not values[col].isin([0,1]).all(): raise ValueError("Invalid state label")
        values["y_true"]=values[col].astype(int)
    else:
        if not values[col].isin(range(-10,11)).all(): raise ValueError("Invalid trust rating")
        values["y_true"]=(values[col]<0).astype(int)
    return values[["event_id","y_true"]]
