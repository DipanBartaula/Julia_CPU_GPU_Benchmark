import os
import subprocess
import pandas as pd
import re
from run_julia_script import run_julia_script


def discover_simulations(simulations_dir: str = "simulations"):
    """Discover matching CPU/GPU Julia scripts under simulations/Standard and simulations/Exceptions.

    Returns a list of dicts with keys: name, description, category, cpu_script, gpu_script
    """
    sims = []

    simulations_dir = os.path.normpath(simulations_dir)
    if not os.path.isdir(simulations_dir):
        print(f"Simulations directory not found: {simulations_dir}")
        return sims

    categories = [d for d in os.listdir(simulations_dir) if os.path.isdir(os.path.join(simulations_dir, d))]
    for category in categories:
        cat_path = os.path.join(simulations_dir, category)

        cpu_dir = os.path.join(cat_path, 'CPU')
        gpu_dir = os.path.join(cat_path, 'GPU')

        if not os.path.isdir(cpu_dir) or not os.path.isdir(gpu_dir):
            # Skip categories that don't follow expected layout
            continue

        cpu_files = [f for f in os.listdir(cpu_dir) if f.endswith('.jl')]
        gpu_files = set([f for f in os.listdir(gpu_dir) if f.endswith('.jl')])

        for cf in cpu_files:
            if cf in gpu_files:
                name = os.path.splitext(cf)[0]
                description = name.replace('_', ' ').replace('-', ' ').title()
                cpu_path = os.path.join(cpu_dir, cf)
                gpu_path = os.path.join(gpu_dir, cf)

                sims.append({
                    'name': name,
                    'description': description,
                    'category': category,
                    'cpu_script': cpu_path,
                    'gpu_script': gpu_path
                })
            else:
                print(f"Warning: GPU counterpart missing for CPU script: {os.path.join(cpu_dir, cf)}")

    sims.sort(key=lambda s: (s['category'], s['name']))
    return sims





def run_benchmarks(simulations, output_dir: str = 'results'):
    """Run all benchmarks and collect results into a DataFrame.

    `simulations` should be the list produced by `discover_simulations`.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("RUNNING JULIA CPU vs GPU BENCHMARKS")
    print("=" * 70)

    results = []
    for sim in simulations:
        name = sim['name']
        description = sim['description']
        category = sim['category']
        cpu_script = sim['cpu_script']
        gpu_script = sim['gpu_script']

        print(f"\n[{description}] - Category: {category}")

        print(f"  Running CPU version...", end=" ", flush=True)
        cpu_time = run_julia_script(cpu_script)
        if cpu_time is not None:
            print(f"✓ {cpu_time:.4f}s")
        else:
            print("✗ Failed")

        print(f"  Running GPU version...", end=" ", flush=True)
        gpu_time = run_julia_script(gpu_script)
        if gpu_time is not None:
            print(f"✓ {gpu_time:.4f}s")
        else:
            print("✗ Failed")

        if cpu_time is not None and gpu_time is not None and gpu_time > 0:
            speedup = cpu_time / gpu_time
            winner = "GPU" if speedup > 1 else "CPU"
            print(f"  Speedup: {speedup:.2f}x (Winner: {winner})")

            results.append({
                'name': name,
                'description': description,
                'category': category,
                'cpu_time': cpu_time,
                'gpu_time': gpu_time,
                'speedup': speedup,
                'winner': winner
            })

    df = pd.DataFrame(results)
    if not df.empty:
        csv_path = os.path.join(output_dir, 'benchmark_results.csv')
        df.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path}")

    print("\n" + "=" * 70)
    print("BENCHMARKS COMPLETE")
    print("=" * 70)

    return df

