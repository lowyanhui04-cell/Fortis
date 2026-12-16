"""Automated LLM inference performance evaluation for Fortis."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

BASE_DIR = ROOT_DIR / "evaluation"
DATASET_FILE = BASE_DIR / "security_dataset.json"

TEMPERATURE = 0.2
CONTEXT_WINDOW = 8192
MAX_OUTPUT_TOKENS = 4096

WARMUP_RUNS = 1
MEASURED_RUNS = 3

EXPECTED_MODEL_HASH = (
    "AAF42C8B7C3CAB2BF3D69C355048D4A0"
    "EE9973D48F16C731C0520EE914699223"
)


def sha256_file(path):
    """Calculate SHA-256 without loading the entire file into memory."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest().upper()


def get_git_commit():
    """Record the source revision used during evaluation."""

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        text=True,
    ).strip()


def summarise(values):
    """Calculate descriptive statistics for measured runs."""

    if not values:
        return None

    return {
        "count": len(values),
        "minimum": round(min(values), 4),
        "maximum": round(max(values), 4),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "standard_deviation": round(
            statistics.stdev(values), 4
        ) if len(values) > 1 else None,
    }


def load_cases():
    """Reuse the existing security evaluation dataset."""

    dataset = json.loads(
        DATASET_FILE.read_text(encoding="utf-8")
    )

    cases = dataset["cases"]

    if not cases:
        raise ValueError("Security evaluation dataset is empty.")

    for case in cases:
        source = ROOT_DIR / case["source_file"]

        if not source.is_file():
            raise FileNotFoundError(source)

    return cases


def parse_args():
    """Configure a reproducible benchmark execution."""

    parser = argparse.ArgumentParser(
        description="Fortis automated LLM latency benchmark"
    )

    parser.add_argument(
        "--device",
        choices=["device-a", "device-b"],
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=["cpu", "gpu"],
        required=True,
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a preliminary single-case validation.",
    )

    return parser.parse_args()

def configure_environment(args, workspace):
    """Configure isolated storage and controlled inference settings."""

    workspace = Path(workspace).resolve()
    model_path = args.model.expanduser().resolve()

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    if args.threads != -1 and args.threads < 1:
        raise ValueError(
            "Threads must be -1 or a positive integer."
        )

    actual_hash = sha256_file(model_path)

    if actual_hash != EXPECTED_MODEL_HASH:
        raise RuntimeError(
            "Model SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_MODEL_HASH}\n"
            f"Actual:   {actual_hash}"
        )

    environment = {
        # Isolated application storage
        "FORTIS_DATA_DIR": str(workspace),
        "FORTIS_MODELS_DIR": str(workspace / "models"),
        "DB_PATH": str(workspace / "engagements.sqlite3"),
        "CHROMA_PERSIST_DIR": str(workspace / "chroma"),
        "UPLOAD_DIR": str(workspace / "uploads"),
        "REPORT_DIR": str(workspace / "reports"),

        # Real LLM inference
        "FORTIS_LLM_BACKEND": "llama",
        "FORTIS_MODEL_PATH": str(model_path),
        "FORTIS_N_CTX": str(CONTEXT_WINDOW),
        "FORTIS_N_GPU_LAYERS": (
            "0" if args.mode == "cpu" else "999"
        ),
        "FORTIS_N_THREADS": str(args.threads),
        "FORTIS_N_BATCH": "512",

        # Controlled retrieval configuration
        "EMBEDDING_BACKEND": "sentence-transformers",
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "RAG_LEVEL": "standard",
        "RERANK_BACKEND": "sentence-transformers",
        "RERANK_MODEL": "BAAI/bge-reranker-base",
        "TOP_K_USER_DOC": "6",
        "TOP_K_FRAMEWORK": "4",
        "MAX_CONTEXT_TOKENS": "6000",
        "CHUNK_SIZE_TOKENS": "500",
        "CHUNK_OVERLAP_TOKENS": "75",
        "RERANK_CANDIDATE_MULTIPLIER": "4",
        "RERANK_MIN_RAM_GB": "8",
        "BM25_RRF_K": "60",
    }

    os.environ.update(environment)

    return {
        "model_path": str(model_path),
        "model_sha256": actual_hash,
        "environment": environment,
    }


def configure_embedding_device():
    """Keep embedding inference on CPU across benchmark modes."""

    from core import embeddings

    embeddings._resolved_device = "cpu"

    if embeddings._BACKEND != "sentence-transformers":
        raise RuntimeError(
            "Benchmark requires real sentence-transformer embeddings."
        )

    if embeddings._resolve_device() != "cpu":
        raise RuntimeError(
            "Failed to enforce CPU embeddings."
        )

    return embeddings._resolve_device()


def get_file_fingerprint(path):
    """Capture a file fingerprint for preservation checks."""

    path = Path(path)

    return {
        "exists": path.is_file(),
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def verify_file_preservation(before, after):
    """Ensure benchmark execution did not change a protected file."""

    if before != after:
        raise RuntimeError(
            "Protected application configuration changed "
            "during benchmark execution."
        )

    return True

class FinishReasonHandler(logging.Handler):
    """Capture finish reasons from the existing streaming engine."""

    def __init__(self):
        super().__init__()
        self.finish_reason = None

    def emit(self, record):
        message = record.getMessage()

        if "Chat streaming: finish_reason=" in message:
            self.finish_reason = (
                message.split("finish_reason=", 1)[1]
                .split(",", 1)[0]
                .strip()
            )


def prepare_documents(cases):
    """Index evaluation documents using the existing Fortis pipeline."""

    from core import store, vectorstore
    from core.ingestion import extract_text, chunk_text_enriched
    from core.frameworks import seed_all_frameworks

    store.init_db()

    print("Initialising framework knowledge base...", flush=True)
    seed_all_frameworks()

    prepared = []

    for case in cases:
        source = ROOT_DIR / case["source_file"]

        engagement = store.create_engagement(
            client_name="Benchmark",
            engagement_name=case["id"],
            notes="Isolated LLM performance evaluation",
        )

        engagement_id = engagement["id"]

        text = extract_text(str(source))
        chunks = chunk_text_enriched(text, source.name)

        indexed = vectorstore.add_user_document_chunks(
            engagement_id,
            source.name,
            chunks,
        )

        if not indexed:
            raise RuntimeError(
                f"No document chunks indexed for {case['id']}"
            )

        prepared.append({
            "case_id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "source_file": case["source_file"],
            "source_sha256": sha256_file(source),
            "engagement_id": engagement_id,
            "indexed_chunks": indexed,
        })

        print(
            f"{case['id']}: {indexed} chunks indexed",
            flush=True,
        )

    return prepared


async def measure_run(case, run_number, warmup=False):
    """Measure retrieval and real streaming inference latency."""

    from core.rag import build_chat_messages
    from engine import chat_stream
    from engine import llama_engine

    handler = FinishReasonHandler()
    engine_logger = logging.getLogger("engine.llama_engine")
    engine_logger.addHandler(handler)

    pieces = []
    first_visible = None

    try:
        start = time.perf_counter()

        messages = build_chat_messages(
            engagement_id=case["engagement_id"],
            user_message=case["question"],
            history=[],
            role="general",
        )

        generation_start = time.perf_counter()

        async for piece in chat_stream(
            messages,
            temperature=TEMPERATURE,
        ):
            if first_visible is None and piece.strip():
                first_visible = time.perf_counter()

            pieces.append(piece)

        finished = time.perf_counter()

    finally:
        engine_logger.removeHandler(handler)

    response = "".join(pieces)

    if not response.strip() or first_visible is None:
        raise RuntimeError(
            f"No visible response generated for {case['case_id']}"
        )

    if handler.finish_reason is None:
        raise RuntimeError(
            "Streaming completion reason was not captured."
        )

    model = llama_engine._STATE["model"]

    visible_tokens = len(
        model.tokenize(
            response.encode("utf-8"),
            add_bos=False,
            special=False,
        )
    )

    retrieval_seconds = generation_start - start
    generation_seconds = finished - generation_start
    total_seconds = finished - start

    first_visible_seconds = first_visible - generation_start

    throughput = (
        visible_tokens / generation_seconds
        if generation_seconds > 0 else None
    )

    result = {
        "case_id": case["case_id"],
        "run_number": run_number,
        "warmup": warmup,
        "retrieval_seconds": round(retrieval_seconds, 4),
        "first_visible_output_seconds": round(
            first_visible_seconds, 4
        ),
        "end_to_end_first_visible_seconds": round(
            first_visible - start, 4
        ),
        "generation_seconds": round(generation_seconds, 4),
        "total_response_seconds": round(total_seconds, 4),
        "visible_output_tokens": visible_tokens,
        "visible_tokens_per_second": (
            round(throughput, 4)
            if throughput is not None else None
        ),
        "response_characters": len(response),
        "finish_reason": handler.finish_reason,
        "output_truncated": handler.finish_reason == "length",
        "response": response,
    }

    label = "WARMUP" if warmup else "MEASURED"

    print(
        f"[{label}] {case['case_id']} Run {run_number} | "
        f"First visible: {first_visible_seconds:.2f}s | "
        f"Total: {total_seconds:.2f}s | "
        f"Visible tokens: {visible_tokens} | "
        f"Throughput: {throughput:.2f} tokens/s | "
        f"Finish: {handler.finish_reason}",
        flush=True,
    )

    return result


def summarise_results(results):
    """Summarise measured runs separately for each test case."""

    metrics = [
        "retrieval_seconds",
        "first_visible_output_seconds",
        "end_to_end_first_visible_seconds",
        "generation_seconds",
        "total_response_seconds",
        "visible_output_tokens",
        "visible_tokens_per_second",
        "response_characters",
    ]

    summary = {}

    case_ids = sorted({
        run["case_id"]
        for run in results
        if not run["warmup"]
    })

    for case_id in case_ids:
        runs = [
            run for run in results
            if run["case_id"] == case_id
            and not run["warmup"]
        ]

        summary[case_id] = {
            "measured_runs": len(runs),
            "truncated_runs": sum(
                run["output_truncated"] for run in runs
            ),
            "finish_reasons": [
                run["finish_reason"] for run in runs
            ],
            "metrics": {
                metric: summarise([
                    run[metric]
                    for run in runs
                    if run[metric] is not None
                ])
                for metric in metrics
            },
        }

    return summary


def save_results(path, results):
    """Persist results after every completed run."""

    path = Path(path)
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary.replace(path)


async def run_benchmark(args, configuration, output_path):
    """Execute an isolated CPU or GPU benchmark."""

    from core.config import settings
    from engine import set_backend, get_backend
    from engine import llama_engine
    from core import embeddings
    import llama_cpp

    set_backend("llama")
    embedding_device = configure_embedding_device()

    cases = load_cases()

    if args.smoke:
        cases = cases[:1]

    prepared = prepare_documents(cases)

    print("Loading GGUF model...", flush=True)

    load_start = time.perf_counter()

    llama_engine.load_model(
        path=configuration["model_path"],
        n_ctx=CONTEXT_WINDOW,
    )

    load_seconds = time.perf_counter() - load_start

    hardware = llama_engine.hardware_status()

    if args.mode == "cpu" and hardware["offload_layers"] != 0:
        raise RuntimeError(
            "CPU benchmark did not load in CPU mode."
        )

    if args.mode == "gpu":
        if not hardware["has_nvidia"]:
            raise RuntimeError("NVIDIA GPU not detected.")

        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError(
                "Installed llama.cpp backend lacks GPU offload support."
            )

        if not hardware["offload_layers"]:
            raise RuntimeError(
                "GPU benchmark fell back to CPU."
            )

    print(
        f"Model loading time: {load_seconds:.2f}s",
        flush=True,
    )

    print(json.dumps(hardware, indent=2), flush=True)

    results = {
        "benchmark": "Fortis LLM Inference Performance",
        "status": "running",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "requested_mode": args.mode,
        "smoke_test": args.smoke,
        "git_commit": get_git_commit(),
        "benchmark_script_sha256": sha256_file(__file__),
        "dataset_sha256": sha256_file(DATASET_FILE),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "llama_cpp_version": getattr(
            llama_cpp, "__version__", "unknown"
        ),
        "model": {
            "filename": Path(configuration["model_path"]).name,
            "sha256": configuration["model_sha256"],
            "load_seconds": round(load_seconds, 4),
        },
        "configuration": {
            "llm_backend": get_backend(),
            "embedding_backend": embeddings._BACKEND,
            "embedding_model": settings.embedding_model,
            "embedding_device": embedding_device,
            "rag_level": settings.rag_level,
            "rerank_backend": settings.rerank_backend,
            "temperature": TEMPERATURE,
            "n_ctx": settings.n_ctx,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "n_threads": llama_engine._resolved_threads(),
            "n_batch": settings.n_batch,
            "requested_gpu_layers": settings.n_gpu_layers,
            "top_k_user_doc": settings.top_k_user_doc,
            "top_k_framework": settings.top_k_framework,
            "warmup_runs_per_case": 0 if args.smoke else WARMUP_RUNS,
            "measured_runs_per_case": 1 if args.smoke else MEASURED_RUNS,
        },
        "hardware": hardware,
        "cases": prepared,
        "runs": [],
        "summary": {},
    }

    save_results(output_path, results)

    try:
        for case in prepared:
            if not args.smoke:
                for number in range(1, WARMUP_RUNS + 1):
                    run = await measure_run(
                        case, number, warmup=True
                    )

                    results["runs"].append(run)
                    save_results(output_path, results)

            count = 1 if args.smoke else MEASURED_RUNS

            for number in range(1, count + 1):
                run = await measure_run(case, number)

                results["runs"].append(run)
                results["summary"] = summarise_results(
                    results["runs"]
                )

                save_results(output_path, results)

        results["status"] = "completed"

    except BaseException as error:
        results["status"] = "failed"
        results["error"] = str(error)
        raise

    finally:
        save_results(output_path, results)
        llama_engine.unload()

    return results


def main():
    """Configure and execute the benchmark."""

    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    model_path = args.model.expanduser().resolve()
    protected_file = model_path.parent / "active_model.json"

    before = get_file_fingerprint(protected_file)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    suffix = "_smoke" if args.smoke else ""

    output_path = BASE_DIR / (
        f"llm_latency_{args.device}_{args.mode}"
        f"{suffix}_{timestamp}.json"
    )

    try:
        with tempfile.TemporaryDirectory(
            prefix="fortis_benchmark_",
            ignore_cleanup_errors=True,
        ) as workspace:

            configuration = configure_environment(
                args, workspace
            )

            print("Model SHA-256 verification: PASS")
            print(f"Device: {args.device}")
            print(f"Requested mode: {args.mode}")
            print(f"Smoke test: {args.smoke}")

            results = asyncio.run(
                run_benchmark(
                    args,
                    configuration,
                    output_path,
                )
            )

    finally:
        after = get_file_fingerprint(protected_file)
        preserved = verify_file_preservation(before, after)

        if output_path.is_file():
            recorded = json.loads(
                output_path.read_text(encoding="utf-8")
            )

            recorded["model_selection_preservation"] = {
                "before": before,
                "after": after,
                "unchanged": preserved,
            }

            save_results(output_path, recorded)

        print("Model selection preservation: PASS")

    print("\nBenchmark summary:")
    print(json.dumps(results["summary"], indent=2))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
