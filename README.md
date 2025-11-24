# Julia CPU vs GPU Benchmark Suite

This repository contains a set of Julia simulation scripts (CPU and GPU versions) and Python helper tools to run them, collect timing results, and generate rich visualizations.

Contents
- `simulations/` - Julia simulation scripts grouped by `Standard` and `Exceptions`, each with `CPU/` and `GPU/` subfolders containing `.jl` files. Corresponding CPU and GPU scripts should have the same filename (e.g. `matrix_multiplication.jl`).
- `python_visualization/` - Python utilities:
  - `visualization.py` - visualization functions that produce plots and summary images.
  - `run_benchmarks.py` - functions `discover_simulations`, `run_julia_script`, and `run_benchmarks` to discover and execute the Julia scripts and save results.
  - `run_julia_script.py` - helper to launch a Julia script and parse reported runtime.
- `requirements.txt` - Python packages required for visualization and helpers.

Prerequisites

- Julia installed and available on PATH (tested with `julia --version`).
- Python 3.9+ recommended.
- (Optional but recommended) Miniconda/Conda for environment management.

Quick setup (Conda / PowerShell)

1. Open PowerShell. If Conda is not recognized, ensure Miniconda is installed and added to PATH or run `conda init` and restart PowerShell.

2. Create an environment and install packages:

```powershell
# create and activate
conda create -n julia-bench python=3.9 -y
conda activate julia-bench

# accept channel Terms of Service if prompted (run these if conda reports TOS errors):
# conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
# conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
# conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2

# install packages using conda where possible
conda install numpy pandas matplotlib scipy scikit-learn -y

# or install from the repository requirements
pip install -r "d:\julia-cpu-gpu-benchmark suite\requirements.txt"
```

Notes about Conda / PowerShell issues

- If you see `conda : The term 'conda' is not recognized` make sure Miniconda is installed and either added to PATH or run `conda init` then restart PowerShell.

- If you see `File ...\profile.ps1 cannot be loaded because running scripts is disabled`, change the execution policy (run PowerShell as Administrator):

```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

- If `conda init` claims "No action taken", restart your terminal and then try `conda activate <env>` in the new terminal.

Run the benchmark (dry-run discovery only)

You can test discovery without running Julia using the Python discovery function. From the repository root run:

```powershell
python -c "from python_visualization import run_benchmarks as rb; import os; print(rb.discover_simulations(os.path.join(os.getcwd(),'simulations')))
```

This will print the list of discovered simulation pairs (CPU+GPU) and help verify your `simulations/` folder structure.

Run full benchmark and visualizations

From `python_visualization/` directory:

```powershell
cd "d:\julia-cpu-gpu-benchmark suite\python_visualization"
python visualization.py
```

What the scripts do

- `discover_simulations(simulations_dir)` scans `simulations/` for categories (e.g. `Standard`, `Exceptions`) and pairs `.jl` files in `CPU/` and `GPU/` subfolders by filename. It returns a list of dictionaries with keys: `name`, `description`, `category`, `cpu_script`, `gpu_script`.

- `run_julia_script(script_path)` launches Julia with the script and tries to parse the execution time from the last line of stdout (or the first floating number in that line). Ensure your Julia scripts print a numeric timing at the end.

- `run_benchmarks(simulations, output_dir)` runs the paired scripts, computes speedups, stores results to `results/benchmark_results.csv`, and returns a Pandas DataFrame.

- `visualization.py` produces multiple PNG outputs in the `results` directory: summary comparison, speedup curves, heatmap, and a results table.

Outputs

- `results/benchmark_results.csv` - CSV with columns: `name, description, category, cpu_time, gpu_time, speedup, winner`.
- PNG images saved into the `results/` folder (e.g. `benchmark_comparison.png`, `smooth_speedup_all.png`, `performance_heatmap.png`, `results_table.png`).

Troubleshooting

- If Julia scripts do not print times in a parseable way, `run_julia_script` may fail to collect timings. Standardize your Julia scripts to print the runtime (a single float) on the last line.

- If discovery finds unmatched CPU scripts, it warns and skips them. Ensure CPU and GPU script filenames match exactly.

- If you prefer not to use Conda, you can use your system Python and install packages with pip:

```powershell
python -m pip install -r "d:\julia-cpu-gpu-benchmark suite\requirements.txt"
```

Next steps / Improvements

- Add unit tests to validate `discover_simulations` and parsing behavior.
- Add examples of expected Julia script output format.
- Optionally add a small wrapper script to parallelize benchmark runs.

