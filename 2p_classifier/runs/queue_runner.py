"""Run the shell commands in runs/queue.txt one after another; lines can be appended while it runs.
Each command's output goes to runs/logs/<n>.log; finished line numbers are recorded in runs/done.txt."""
import subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
(HERE / "logs").mkdir(exist_ok=True)
done_file = HERE / "done.txt"
done_file.touch()
while True:
    lines = [l.strip() for l in (HERE / "queue.txt").read_text().splitlines()]
    done = set(done_file.read_text().split())
    todo = [(i, l) for i, l in enumerate(lines) if l and not l.startswith("#") and str(i) not in done]
    if not todo:
        print(time.strftime("%H:%M:%S"), "queue empty", flush=True)
        break
    i, cmd = todo[0]
    t = time.time()
    print(time.strftime("%H:%M:%S"), f"START [{i}] {cmd}", flush=True)
    with open(HERE / "logs" / f"{i:02d}.log", "w") as log:
        rc = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parent).returncode
    with open(done_file, "a") as f:
        f.write(f"{i}\n")
    print(time.strftime("%H:%M:%S"), f"END   [{i}] exit {rc} after {(time.time() - t) / 60:.1f} min", flush=True)
