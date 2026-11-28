"""Prepare Gate A inputs without giving the worker raw datasets or labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.mooc import load_mooc_causal, write_synthetic_mooc
from src.data.prepared_events import write_prepared_bundle
from src.data.synthetic_factory import generate_synthetic_jodie_csv
from src.data.wikipedia import load_jodie_wikipedia_causal


def prepare(root: Path, config: Path, *, synthetic: bool) -> None:
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    if settings["data"]["datasets"] != ["wikipedia", "mooc"]:
        raise ValueError("CP-02 preparation requires Wikipedia and MOOC")
    ratio = tuple(settings["data"]["split_ratio"])
    seed = int(settings["seed"])
    core = root / ("synthetic" if synthetic else "real")
    stage = core / "worker_input"
    stage.mkdir(parents=True, exist_ok=True)
    prepare_dir = core / "preparation"
    prepare_dir.mkdir(exist_ok=True)
    manifests = {}
    for name in ("wikipedia", "mooc"):
        if synthetic:
            source = generate_synthetic_jodie_csv(
                prepare_dir / f"{name}_synthetic_events.csv", seed=seed,
                num_events=1280 if settings["data"].get("causal_block_rows") else 320,
            )
            if name == "mooc":
                source = write_synthetic_mooc(source, prepare_dir / "mooc_synthetic.tar.gz")
        else:
            source = Path("data/wikipedia/wikipedia.csv") if name == "wikipedia" else Path("data/mooc_candidate/act-mooc.tar.gz")
        loader = load_jodie_wikipedia_causal if name == "wikipedia" else load_mooc_causal
        dataset = f"{name}_synth" if synthetic else name
        bundle, manifest, _ = loader(source, prepare_dir, dataset_name=dataset, split_ratio=ratio,
                                     export_labels=synthetic,
                                     causal_block_rows=settings["data"].get("causal_block_rows"))
        write_prepared_bundle(bundle, stage / f"{name}.npz", synthetic=synthetic)
        # Only numeric coverage/source metadata are published to the worker.
        manifests[name] = {key: value for key, value in manifest.items()
                           if key not in ("source_file", "labels_parquet")}
    (stage / "config.yaml").write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "datasets.json").write_text(json.dumps(manifests, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {list(manifests)} for {stage}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.config, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
