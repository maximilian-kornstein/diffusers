import csv
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def publish(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import push_results

    monkeypatch.chdir(tmp_path)
    previous = tmp_path / "previous.csv"
    current = tmp_path / "collated_results.csv"
    monkeypatch.setattr(push_results, "hf_hub_download", lambda **kwargs: previous)
    monkeypatch.setattr(push_results, "upload_file", Mock())

    def run(previous_csv, current_csv):
        previous.write_text(previous_csv)
        current.write_text(current_csv)
        push_results.push_to_hf_dataset()
        with current.open() as f:
            return list(csv.DictReader(f))

    return run


def test_benchmark_history_matches_scenarios(publish):
    header = "scenario,model_cls,time_plain_s,fullgraph,mode\n"
    rows = publish(
        header
        + "removed,Flux,2.0,,\n"
        + "bf16,Flux,7.0 (8.0),True,default\n"
        + "bf16,Wan,10.4 (10.5),True,default\n"
        + "offload,Wan,12.0,,\n"
        + "duplicate,Flux,1.0,,\n"
        + "duplicate,Flux,2.0,,\n",
        header
        + "bf16,Wan,10.2,True,default\n"
        + "offload,Wan,11.8,,\n"
        + "bf16,Flux,7.5,True,reduce-overhead\n"
        + "new,Flux,8.8,,\n"
        + "duplicate,Flux,1.5,,\n"
        + "offload,Wan,12.1,,\n",
    )
    assert [(row["scenario"], row["model_cls"], row["time_plain_s"]) for row in rows] == [
        ("bf16", "Wan", "10.2 (10.4)"),
        ("offload", "Wan", "11.8 (12.0)"),
        ("bf16", "Flux", "7.5"),
        ("new", "Flux", "8.8"),
        ("duplicate", "Flux", "1.5"),
        ("offload", "Wan", "12.1 (12.0)"),
    ]


def test_benchmark_history_skips_legacy_pipeline_results(publish):
    rows = publish(
        "pipeline_cls,ckpt_id,time (secs)\nFluxPipeline,flux,1.0\n",
        "scenario,model_cls,time_plain_s,fullgraph,mode\nbf16,Flux,0.25,True,default\n",
    )
    assert rows[0]["time_plain_s"] == "0.25"
