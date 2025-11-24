import subprocess
import re
import os





def run_julia_script(script_path, timeout: int = 300):
    """Run a Julia script and capture execution time.

    Returns a float (seconds) or None on failure.
    """
    try:
        result = subprocess.run(
            ["julia", script_path],
            capture_output=True,
            text=True,
            timeout=timeout
        )

        if result.returncode != 0:
            print(f"Error running {script_path}: {result.stderr.strip()}")
            return None

        out = result.stdout.strip()
        if not out:
            print(f"No output from {script_path}")
            return None

        last_line = out.splitlines()[-1].strip()
        try:
            return float(last_line)
        except ValueError:
            m = re.search(r"([0-9]+\.?[0-9]*(?:e[-+]?[0-9]+)?)", last_line, re.IGNORECASE)
            if m:
                return float(m.group(1))
            print(f"Could not parse time from Julia output for {script_path}: '{last_line}'")
            return None

    except subprocess.TimeoutExpired:
        print(f"Timeout running {script_path}")
        return None
    except FileNotFoundError:
        print("'julia' executable not found. Ensure Julia is installed and in PATH.")
        return None
    except Exception as e:
        print(f"Exception running {script_path}: {e}")
        return None
    





    