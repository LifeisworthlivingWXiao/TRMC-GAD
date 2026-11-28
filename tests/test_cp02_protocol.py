"""CP-02 tests for prepared events, causal state and Windows file isolation."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts.audit_mvp import audit_single_run
from scripts.evaluate_cp02 import freeze_run, verify_frozen_run
from scripts.run_mvp import _run_neural_epoch, run_single_experiment
from scripts.windows_appcontainer import launch_worker
from src.data.base_temporal import SparseTemporalGraphIndex
from src.data.mooc import load_mooc_causal, write_synthetic_mooc
from src.data.prepared_events import SPLITS, read_prepared_bundle, write_prepared_bundle
from src.data.synthetic_factory import generate_synthetic_jodie_csv
from src.data.wikipedia import load_jodie_wikipedia_causal
from src.models.reliability import HistoryRingBuffer, ReliabilityScaleStats
from src.models.trmc_gad import TRMCGADModel


@pytest.fixture
def events(tmp_path):
    source = generate_synthetic_jodie_csv(tmp_path / "events.csv", num_events=120)
    rows = pd.read_csv(source).drop(columns=["f4", "f5"])
    rows.to_csv(source, index=False)
    archive = write_synthetic_mooc(source, tmp_path / "mooc.tar.gz")
    return source, archive


def rewrite_mooc(source, dest, changes):
    """Change specified tables of a synthetic MOOC fixture."""
    names = ("mooc_actions", "mooc_action_features", "mooc_action_labels")
    with tarfile.open(source) as old, tarfile.open(dest, "w:gz") as new:
        for name in names:
            member = f"act-mooc/{name}.tsv"
            with old.extractfile(member) as stream:
                table = pd.read_csv(stream, sep="\t")
            result = changes[name](table) if name in changes else table
            data = result.to_csv(index=False, sep="\t").encode("utf-8")
            entry = tarfile.TarInfo(member)
            entry.size = len(data)
            new.addfile(entry, BytesIO(data))
    return dest


def assert_same_inputs(a, b, splits=SPLITS):
    assert a.idx_to_id == b.idx_to_id
    for split in splits:
        left, right = a.iter_blocks(split), b.iter_blocks(split)
        assert len(left) == len(right)
        for x, y in zip(left, right):
            assert (x.timestamp, x.stable_ids) == (y.timestamp, y.stable_ids)
            for field in ("event_ids", "node_ids", "features", "feature_valid_mask", "edge_src", "edge_dst",
                          "has_valid_features", "valid_history_mask"):
                np.testing.assert_array_equal(getattr(x, field), getattr(y, field))


def test_mooc_wikipedia_use_the_same_label_free_event_interface(events, tmp_path):
    csv, archive = events
    wiki, _, _ = load_jodie_wikipedia_causal(csv, tmp_path / "wiki", export_labels=False)
    mooc, _, _ = load_mooc_causal(archive, tmp_path / "mooc")
    assert_same_inputs(wiki, mooc)
    for dataset in (wiki, mooc):
        assert dataset.labels_path is None
        assert all(node.startswith("u_") for node in dataset.id_to_idx)
        for block in dataset.train_blocks:
            assert all(dataset.idx_to_id[node].startswith("i_") for node in block.edge_dst)
    path = tmp_path / "worker.npz"
    write_prepared_bundle(mooc, path, synthetic=True)
    loaded = read_prepared_bundle(path, synthetic=True)
    assert loaded.labels_path is None
    assert_same_inputs(mooc, loaded)
    with pytest.raises(ValueError, match="Input class"):
        read_prepared_bundle(path, synthetic=False)


def test_wikipedia_excludes_label_column_even_without_a_vector_header(events, tmp_path):
    path, _ = events
    rows = pd.read_csv(path)
    untouched, original, _ = load_jodie_wikipedia_causal(path, tmp_path / "original", export_labels=False)
    changes = rows.assign(state_label=rows["state_label"].iloc[::-1].to_numpy())
    changed = tmp_path / "permuted.csv"
    # Mirror the publisher header that abbreviates the full numeric vector.
    changed.write_text("u,i,t,y,comma_separated_list_of_features\n", encoding="utf-8")
    changes.to_csv(changed, index=False, header=False, mode="a")
    loaded, manifest, _ = load_jodie_wikipedia_causal(changed, tmp_path / "changed", export_labels=False)
    assert original["raw_edge_feature_dim"] == manifest["raw_edge_feature_dim"] == 4
    assert_same_inputs(untouched, loaded)
    assert loaded.labels_path is None


def test_mooc_label_permutation_cannot_change_published_worker_inputs(events, tmp_path, monkeypatch):
    _, archive = events
    permuted = rewrite_mooc(archive, tmp_path / "permuted.tar.gz", {
        "mooc_action_labels": lambda d: d.assign(LABEL=d["LABEL"].iloc[::-1].to_numpy()),
    })
    original_extract = tarfile.TarFile.extractfile

    def guard(tar, member):
        assert "labels" not in (member if isinstance(member, str) else member.name)
        return original_extract(tar, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", guard)
    a, _, _ = load_mooc_causal(archive, tmp_path / "a")
    b, _, _ = load_mooc_causal(permuted, tmp_path / "b")
    assert_same_inputs(a, b)
    for dataset, name in ((a, "a"), (b, "b")):
        write_prepared_bundle(dataset, tmp_path / f"{name}.npz", synthetic=True)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()


def test_future_mooc_edges_and_features_never_change_strict_prefix(events, tmp_path):
    _, archive = events
    a, meta, _ = load_mooc_causal(archive, tmp_path / "before")
    cutoff = meta["split_metadata"]["val_ts_range"][1]
    with tarfile.open(archive) as tar, tar.extractfile("act-mooc/mooc_actions.tsv") as stream:
        actions = pd.read_csv(stream, sep="\t")
    future_ids = actions.loc[actions["TIMESTAMP"] > cutoff, "ACTIONID"]
    targets = sorted(actions["TARGETID"].unique())
    target_map = dict(zip(targets, targets[1:] + targets[:1]))

    def change_edges(d):
        rows = d["ACTIONID"].isin(future_ids)
        d.loc[rows, "TARGETID"] = d.loc[rows, "TARGETID"].map(target_map)
        return d

    def change_features(d):
        rows = d["ACTIONID"].isin(future_ids)
        d.loc[rows, "FEATURE0"] = 1000.0
        return d

    changed = rewrite_mooc(archive, tmp_path / "changed.tar.gz", {
        "mooc_actions": change_edges, "mooc_action_features": change_features,
    })
    b, _, _ = load_mooc_causal(changed, tmp_path / "after")
    assert_same_inputs(a, b, splits=("train", "val"))
    # The first modified block's scores see the old attributes and topology.
    x, y = a.test_blocks[0], b.test_blocks[0]
    np.testing.assert_array_equal(x.features, y.features)
    np.testing.assert_array_equal(x.valid_history_mask, y.valid_history_mask)


def test_mooc_same_timestamp_and_feature_table_order_are_invariant(events, tmp_path):
    _, archive = events
    moved = rewrite_mooc(archive, tmp_path / "moved.tar.gz", {
        "mooc_actions": lambda d: d.sort_values(["TIMESTAMP","ACTIONID"], ascending=[True,False]),
        "mooc_action_features": lambda d: d.iloc[::-1],
    })
    a, ma, _ = load_mooc_causal(archive, tmp_path / "a")
    b, mb, _ = load_mooc_causal(moved, tmp_path / "b")
    assert ma["split_hash_sha256"] == mb["split_hash_sha256"]
    assert_same_inputs(a, b)


@pytest.mark.parametrize(
    ("member", "change", "pattern"),
    [
        ("mooc_actions", lambda d: pd.concat([d, d.iloc[[0]]]), "duplicate"),
        ("mooc_action_features", lambda d: d.iloc[1:], "ACTIONID sets"),
        ("mooc_actions", lambda d: d.iloc[::-1], "out of order"),
        ("mooc_actions", lambda d: d.assign(USERID=-1), "Invalid MOOC USERID"),
    ],
)
def test_mooc_rejects_inconsistent_source_rows(events, tmp_path, member, change, pattern):
    _, archive = events
    corrupt = rewrite_mooc(archive, tmp_path / "bad.tar.gz", {member: change})
    with pytest.raises(ValueError, match=pattern):
        load_mooc_causal(corrupt, tmp_path / "bad")


def test_pre_event_model_scores_all_rows_before_adding_edges_and_history(events, tmp_path, monkeypatch):
    _, archive = events
    dataset, _, _ = load_mooc_causal(archive, tmp_path / "mooc")
    sampled = next(block for block in dataset.train_blocks if len(block.event_ids) >= 2)
    dataset = replace(dataset, train_blocks=[sampled])
    config = yaml.safe_load(Path("configs/mvp_4060_v1.2.yaml").read_text(encoding="utf-8"))
    config["data"]["batch_size"] = 1
    graph = SparseTemporalGraphIndex(dataset.num_nodes, undirected=True)
    history = HistoryRingBuffer(dataset.num_nodes, 64, 8)
    model = TRMCGADModel(in_dim=dataset.feature_dim, mode="M4")
    events_seen = []
    real_forward, real_add, real_commit = model.forward_microbatch, graph.add_edges, history.commit_atomic_block

    def score(**kwargs):
        events_seen.append("score")
        assert kwargs["edge_index"].numel() == 0
        assert not kwargs["hist_lengths"].any()
        return real_forward(**kwargs)

    def add(*args, **kwargs):
        events_seen.append("graph_commit")
        return real_add(*args, **kwargs)

    def commit(*args, **kwargs):
        events_seen.append("history_commit")
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(model, "forward_microbatch", score)
    monkeypatch.setattr(graph, "add_edges", add)
    monkeypatch.setattr(history, "commit_atomic_block", commit)
    _run_neural_epoch(model, dataset, "train", ReliabilityScaleStats(k0=4.0, tau_d=2.0, d0=3.0),
                      config, torch.device("cpu"), None, 42, 0, 0, history_buf=history,
                      graph_idx=graph, score_repeats=2, collect_raw_scores=True)
    assert events_seen == ["score"] * (2 * len(sampled.event_ids)) + ["graph_commit", "history_commit"]


def test_scores_are_frozen_before_using_synthetic_labels(events, tmp_path):
    _, archive = events
    bundle, _, _ = load_mooc_causal(archive, tmp_path / "prep", dataset_name="mooc_synth", export_labels=True)
    path = tmp_path / "prepared.npz"
    write_prepared_bundle(bundle, path, synthetic=True)
    worker_bundle = read_prepared_bundle(path, synthetic=True)
    config = yaml.safe_load(Path("configs/mvp_4060_v1.2.yaml").read_text(encoding="utf-8"))
    run = tmp_path / "run"
    run_single_experiment(worker_bundle, "M0", config, run, force_cpu=True)
    frozen = freeze_run(run, "M0")
    verify_frozen_run(run, "M0", frozen)
    audit = audit_single_run(run, bundle.labels_path, "M0", recompute_atol=1e-6)["audit"]
    assert audit["passed"]
    assert audit["max_final_score_recompute_abs_diff"] == 0
    with (run / "scores.parquet").open("ab") as stream:
        stream.write(b"tampered after freeze")
    with pytest.raises(ValueError, match="Frozen scores"):
        verify_frozen_run(run, "M0", frozen)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows AppContainer")
def test_windows_kernel_denies_direct_label_file_access(tmp_path):
    root = Path.cwd()
    stage = root / "outputs/mvp_v1.2/acl_tests" / uuid4().hex
    stage.mkdir(parents=True)
    label_file = tmp_path / "synthetic_labels.txt"
    label_file.write_text("synthetic canary", encoding="utf-8")
    assert label_file.read_text(encoding="utf-8") == "synthetic canary"
    (stage / "public.txt").write_text("unlabeled input", encoding="utf-8")
    entry = stage / "entry.py"
    entry.write_text(
        f"import json, sys\nfrom pathlib import Path\nsys.path.insert(0, {str(root)!r})\n"
        "from scripts.windows_appcontainer import worker_appcontainer_sid\n"
        "public = Path(__file__).with_name('public.txt').read_text(encoding='utf-8')\n"
        f"protected = Path({str(label_file)!r})\n"
        "try:\n    with protected.open('rb'):\n        access = 'allowed'\n"
        "except PermissionError:\n    access = 'access_denied'\n"
        "Path('result.json').write_text(json.dumps({'denial':access,'public':public,'sid':worker_appcontainer_sid()}))\n",
        encoding="utf-8",
    )
    launch = launch_worker(root, stage, entry, timeout_ms=30_000)
    scratch = Path(launch["work_dir"])
    assert launch["exit_code"] == 0, (scratch / "worker_stderr.log").read_text(encoding="utf-8")
    witness = json.loads((scratch / "result.json").read_text(encoding="utf-8"))
    assert witness == {"denial":"access_denied", "public":"unlabeled input",
                       "sid":launch["expected_appcontainer_sid"]}
