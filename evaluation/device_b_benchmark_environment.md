# Device B Benchmark Environment

## Hardware and Software

- Operating system: Windows 11 Pro, 64-bit
- Processor: Intel Core i7-9700K
- Memory: 31.92 GB RAM
- GPU: NVIDIA GeForce RTX 5070 Ti
- GPU memory: 16,303 MiB
- NVIDIA driver: 610.88
- Python: 3.13.17
- Inference package: llama-cpp-python 0.3.37
- Inference backend: Vulkan
- Repository commit: d7cd832effd65afd9b2f67d4613321efb0dac924

## Backend Compatibility

The original CUDA backend encountered a native illegal instruction error (0xc000001d) during CPU and GPU inference initialisation. The precise root cause was not conclusively established.

An alternative Vulkan package was installed in an isolated temporary directory without replacing the existing CUDA installation or modifying the benchmark source code. Both CPU and GPU smoke tests subsequently completed successfully.

## Package Verification

Package filename: `llama_cpp_python-0.3.37-py3-none-win_amd64.whl`

Package index: https://abetlen.github.io/llama-cpp-python/whl/vulkan

SHA-256:

`15F6CD625063DD7AFE3F670B5797D338BDD9A0F763B0C91D836FF69ECAFDAE76`

## Reproduction Commands

Download and install the isolated Vulkan backend:
```powershell
.\.venv\Scripts\python.exe -m pip download --no-deps --only-binary :all: --index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan --dest "$env:TEMP\Fortis-Vulkan" llama-cpp-python==0.3.37
```
```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target "$env:TEMP\Fortis-Vulkan-Backend" "$env:TEMP\Fortis-Vulkan\llama_cpp_python-0.3.37-py3-none-win_amd64.whl"
```

Run the CPU benchmark:
```powershell
.\.venv\Scripts\python.exe -c "import os,sys,runpy; sys.path.insert(0,os.path.join(os.environ['TEMP'],'Fortis-Vulkan-Backend')); import llama_cpp; print('Backend location:',llama_cpp.__file__); print('Backend variant: Vulkan'); runpy.run_path('evaluation/benchmark_llm_latency.py',run_name='__main__')" --device device-b --mode cpu --model "$env:APPDATA\Fortis\models\Qwen3.5-2B-Q4_K_M.gguf" --threads 8
```

Run the GPU benchmark:
```powershell
.\.venv\Scripts\python.exe -c "import os,sys,runpy; sys.path.insert(0,os.path.join(os.environ['TEMP'],'Fortis-Vulkan-Backend')); import llama_cpp; print('Backend location:',llama_cpp.__file__); print('Backend variant: Vulkan'); runpy.run_path('evaluation/benchmark_llm_latency.py',run_name='__main__')" --device device-b --mode gpu --model "$env:APPDATA\Fortis\models\Qwen3.5-2B-Q4_K_M.gguf" --threads 8
```

## Recorded Results

| Test case | CPU mean response time | GPU mean response time | Observed speedup |
|---|---:|---:|---:|
| TC-001 Firewall | 111.11 s | 9.40 s | 11.82x |
| TC-002 IAM Policy | 146.72 s | 19.20 s | 7.64x |

Formal result files:

- `llm_latency_device-b_cpu_20261216T174914987974Z.json`
- `llm_latency_device-b_gpu_20261216T181115545442Z.json`

Both benchmarks used identical model weights, datasets, benchmark scripts and principal inference settings. Each configuration included two warm-up runs and six measured runs.

## Experimental Limitations

- One measured CPU response reached the configured output limit and was retained in the analysis.
- Generated response lengths differed between execution modes.
- The recorded `backend_wheel` field reflects the application's installation marker rather than the independently loaded Vulkan package.
- The requested GPU layer value of 999 does not represent a verified physical layer count.
- NVIDIA-SMI monitoring provided device-wide evidence of GPU activity rather than process-specific profiling.
- The limited number of repetitions supports descriptive comparison rather than broad statistical generalisation.
- Performance improvements do not independently establish improvements in security analysis accuracy.
- The isolated Vulkan configuration validates the benchmark execution path, not a permanent repair of the original CUDA installation.
