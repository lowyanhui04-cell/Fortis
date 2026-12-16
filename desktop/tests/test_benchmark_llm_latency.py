"""Unit tests for the automated LLM latency benchmark."""

import hashlib
import json

from types import SimpleNamespace

import pytest

from evaluation import benchmark_llm_latency as benchmark


def test_sha256_file(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_bytes(b"Fortis benchmark")

    expected = hashlib.sha256(
        b"Fortis benchmark"
    ).hexdigest().upper()

    assert benchmark.sha256_file(file) == expected


def test_summarise_statistics():
    result = benchmark.summarise([10.0, 20.0, 30.0])

    assert result["count"] == 3
    assert result["minimum"] == 10.0
    assert result["maximum"] == 30.0
    assert result["mean"] == 20.0
    assert result["median"] == 20.0
    assert result["standard_deviation"] == 10.0


def test_summarise_empty_values():
    assert benchmark.summarise([]) is None


def test_summarise_single_value():
    result = benchmark.summarise([12.5])

    assert result["count"] == 1
    assert result["mean"] == 12.5
    assert result["standard_deviation"] is None


def test_load_security_evaluation_cases():
    cases = benchmark.load_cases()

    assert {case["id"] for case in cases} == {
        "TC-001",
        "TC-002",
    }

    for case in cases:
        assert case["question"]
        assert (
            benchmark.ROOT_DIR / case["source_file"]
        ).is_file()


@pytest.mark.parametrize(
    "mode,expected_layers",
    [
        ("cpu", "0"),
        ("gpu", "999"),
    ],
)
def test_configure_isolated_environment(
    tmp_path, monkeypatch, mode, expected_layers
):
    model = tmp_path / "test.gguf"
    model.write_bytes(b"test model")

    monkeypatch.setattr(
        benchmark,
        "EXPECTED_MODEL_HASH",
        benchmark.sha256_file(model),
    )

    # Preserve environment variables after the test.
    monkeypatch.setattr(
        benchmark.os,
        "environ",
        benchmark.os.environ.copy(),
    )

    workspace = tmp_path / "isolated"

    args = SimpleNamespace(
        model=model,
        mode=mode,
        threads=4,
    )

    result = benchmark.configure_environment(
        args, workspace
    )

    env = result["environment"]

    assert env["FORTIS_LLM_BACKEND"] == "llama"
    assert env["FORTIS_N_GPU_LAYERS"] == expected_layers
    assert env["FORTIS_N_THREADS"] == "4"
    assert env["FORTIS_N_CTX"] == "8192"

    assert env["FORTIS_DATA_DIR"] == str(workspace)
    assert env["DB_PATH"] == str(
        workspace / "engagements.sqlite3"
    )
    assert env["CHROMA_PERSIST_DIR"] == str(
        workspace / "chroma"
    )
    assert env["UPLOAD_DIR"] == str(
        workspace / "uploads"
    )
    assert env["REPORT_DIR"] == str(
        workspace / "reports"
    )

    assert env["EMBEDDING_BACKEND"] == (
        "sentence-transformers"
    )
    assert env["RAG_LEVEL"] == "standard"


def test_reject_incorrect_model_hash(tmp_path):
    model = tmp_path / "incorrect.gguf"
    model.write_bytes(b"incorrect model")

    args = SimpleNamespace(
        model=model,
        mode="cpu",
        threads=4,
    )

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        benchmark.configure_environment(
            args, tmp_path / "isolated"
        )


def test_reject_missing_model(tmp_path):
    args = SimpleNamespace(
        model=tmp_path / "missing.gguf",
        mode="cpu",
        threads=4,
    )

    with pytest.raises(FileNotFoundError):
        benchmark.configure_environment(
            args, tmp_path / "isolated"
        )


def test_reject_invalid_thread_count(tmp_path):
    model = tmp_path / "test.gguf"
    model.write_bytes(b"test model")

    args = SimpleNamespace(
        model=model,
        mode="cpu",
        threads=0,
    )

    with pytest.raises(ValueError, match="Threads"):
        benchmark.configure_environment(
            args, tmp_path / "isolated"
        )


def test_model_selection_preservation(tmp_path):
    file = tmp_path / "active_model.json"
    file.write_text('{"model": "original"}', encoding="utf-8")

    before = benchmark.get_file_fingerprint(file)
    after = benchmark.get_file_fingerprint(file)

    assert benchmark.verify_file_preservation(
        before, after
    ) is True


def test_detect_modified_model_selection(tmp_path):
    file = tmp_path / "active_model.json"
    file.write_text('{"model": "original"}', encoding="utf-8")

    before = benchmark.get_file_fingerprint(file)

    file.write_text('{"model": "modified"}', encoding="utf-8")

    after = benchmark.get_file_fingerprint(file)

    with pytest.raises(
        RuntimeError,
        match="Protected application configuration changed",
    ):
        benchmark.verify_file_preservation(before, after)


def test_finish_reason_capture():
    import logging

    handler = benchmark.FinishReasonHandler()

    record = logging.LogRecord(
        name="engine.llama_engine",
        level=logging.INFO,
        pathname="llama_engine.py",
        lineno=1,
        msg="Chat streaming: finish_reason=%s, max_tokens=%s",
        args=("stop", 4096),
        exc_info=None,
    )

    handler.emit(record)

    assert handler.finish_reason == "stop"


def test_summary_excludes_warmup_runs():
    def make_run(seconds, warmup, truncated=False):
        return {
            "case_id": "TC-001",
            "warmup": warmup,
            "retrieval_seconds": 1.0,
            "first_visible_output_seconds": 2.0,
            "end_to_end_first_visible_seconds": 3.0,
            "generation_seconds": seconds - 1.0,
            "total_response_seconds": seconds,
            "visible_output_tokens": 100,
            "visible_tokens_per_second": 10.0,
            "response_characters": 500,
            "finish_reason": "length" if truncated else "stop",
            "output_truncated": truncated,
        }

    runs = [
        make_run(100.0, True),
        make_run(10.0, False),
        make_run(20.0, False, True),
        make_run(30.0, False),
    ]

    summary = benchmark.summarise_results(runs)["TC-001"]

    assert summary["measured_runs"] == 3
    assert summary["truncated_runs"] == 1

    assert summary["metrics"][
        "total_response_seconds"
    ]["mean"] == 20.0


def test_save_results_json(tmp_path):
    output = tmp_path / "results.json"

    results = {
        "status": "completed",
        "runs": [{"total_response_seconds": 12.5}],
    }

    benchmark.save_results(output, results)

    assert output.is_file()

    assert json.loads(
        output.read_text(encoding="utf-8")
    ) == results

    assert not output.with_suffix(".json.tmp").exists()
