import io
import tarfile

import pandas as pd
import pytest

from scripts.evaluate_cp02_real import _join_labels, _raw_mooc_labels


def test_mooc_archive_join_uses_actionid(tmp_path):
    path = tmp_path / "synthetic.tar.gz"
    data = b"ACTIONID\tLABEL\n8\t0\n4\t1\n"
    with tarfile.open(path, "w:gz") as archive:
        entry = tarfile.TarInfo("act-mooc/mooc_action_labels.tsv")
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
    result = _join_labels("mooc", pd.DataFrame({"event_id": [4, 8]}), _raw_mooc_labels(path))
    assert result.y_true.tolist() == [1, 0]


def test_mooc_integrity_reports_all_independent_errors():
    keys = pd.DataFrame({"event_id": [1, 2, 3]})
    labels = pd.DataFrame({"event_id": [1, 1, None, 4], "y_true": [0, 2, None, 1]})
    with pytest.raises(ValueError) as exc:
        _join_labels("mooc", keys, labels)
    for reason in ["missing_event_id_rows=1", "duplicate_event_id_rows=2",
                   "missing_label_rows=1", "non_binary_label_rows=1",
                   "missing_frozen_ids=2", "unexpected_source_ids=1"]:
        assert reason in str(exc.value)


def test_wikipedia_checks_event_identity():
    keys = pd.DataFrame({"event_id": [1], "node_id": ["u_1"], "timestamp": [1.]})
    labels = keys.assign(timestamp=2., y_true=0)
    with pytest.raises(ValueError, match="unmatched_rows=1"):
        _join_labels("wikipedia", keys, labels)
