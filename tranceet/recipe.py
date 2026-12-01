import datetime as dt
import itertools
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing import Manager
from pathlib import Path

import numpy as np
import yaml

from .mcmc import run_chain
from .stats import NAMES, expand

BAR_WIDTH = 24


def run_one(spec, data_path, out_dir, queue=None, algo=None):
    def report(message):
        if queue is None:
            print(f"{spec['name']:24s} {message}")
        else:
            queue.put((spec["name"], message))

    report("started")
    start = time.time()
    sampler = run_chain(spec, data_path, report, algo)
    path = Path(out_dir) / f"chain_{spec['name']}.npz"
    chain = expand(sampler.get_chain(thin=spec["thin"]), spec.get("frozen"))
    np.savez(path,
             chain=chain.astype(np.float32),
             log_prob=sampler.get_log_prob(thin=spec["thin"]),
             acc=sampler.acceptance_fraction,
             seconds=time.time() - start,
             names=np.array(NAMES),
             spec=json.dumps(spec),
             data=data_path)
    return str(path)


def _bar(done, total):
    filled = int(BAR_WIDTH * done / total) if total else 0
    return "[" + "#" * filled + "-" * (BAR_WIDTH - filled) + "]"


def _line(name, message, width):
    phase, _, counts = message.rpartition(" ")
    done, _, total = counts.partition("/")
    if phase and done.isdigit() and total.isdigit():
        done, total = int(done), int(total)
        pct = 100 * done / total if total else 0
        return f"{name:<{width}}  {phase:<8}  {_bar(done, total)} {pct:3.0f}%  {done}/{total}"
    return f"{name:<{width}}  {message}"


class _Screen: # redraws n status lines in place (notebook or terminal)
    def __init__(self, n):
        self.n, self.handle, self.drawn = n, None, False
        try:
            from IPython import get_ipython
            from IPython.display import display
            if get_ipython() is not None:
                self.handle = display({"text/plain": ""}, raw=True, display_id=True)
        except Exception:
            self.handle = None

    def draw(self, lines):
        if self.handle is not None:
            self.handle.update({"text/plain": "\n".join(lines)}, raw=True)
            return
        if self.drawn:
            sys.stdout.write(f"\x1b[{self.n}A")
        sys.stdout.write("".join(f"\x1b[2K{line}\n" for line in lines))
        sys.stdout.flush()
        self.drawn = True


def run(recipe_path, data_path, output_path, max_workers=None, algo=None, recipe_selection=None):
    recipe_path = Path(recipe_path)
    data_path = Path(data_path).resolve()
    output_path = Path(output_path)
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    defined = [spec["name"] for spec in recipe["chains"]]
    if len(set(defined)) != len(defined):
        raise ValueError("chain names must be unique")

    if recipe_selection is None:
        chains = list(recipe["chains"])
    else:
        if isinstance(recipe_selection, str):
            recipe_selection = [recipe_selection]
        wanted = list(dict.fromkeys(recipe_selection))
        unknown = [name for name in wanted if name not in defined]
        if unknown:
            raise KeyError(f"unknown chain(s) {unknown}")
        by_name = {spec["name"]: spec for spec in recipe["chains"]}
        chains = [by_name[name] for name in wanted]
    if not chains:
        raise ValueError("recipe_selection is empty")
    names = [spec["name"] for spec in chains]

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir = output_path / f"{stamp}_{recipe['notes']}"
    for n in itertools.count(2):
        try:
            out_dir.mkdir(parents=True)
            break
        except FileExistsError:
            out_dir = output_path / f"{stamp}_{recipe['notes']}_{n}"
    shutil.copy(recipe_path, out_dir / recipe_path.name)

    workers = min(len(names), max_workers or os.cpu_count())
    selected = "" if recipe_selection is None else f" of {len(defined)}"
    print(f"{len(names)}{selected} chains on {workers} processes -> {out_dir}")
    start = time.time()

    width = max(len(name) for name in names)
    state = dict.fromkeys(names, "queued")
    screen = _Screen(len(names))

    def draw():
        screen.draw([_line(name, state[name], width) for name in names])

    draw()
    with Manager() as manager, ProcessPoolExecutor(workers) as pool:
        queue = manager.Queue()
        futures = {pool.submit(run_one, spec, str(data_path), out_dir, queue, algo): spec["name"]
                   for spec in chains}
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=0.2)
            dirty = bool(done)
            while not queue.empty():
                name, message = queue.get()
                state[name], dirty = message, True
            for future in done:
                state[futures[future]] = f"saved {Path(future.result()).name}"
            if dirty:
                draw()
    draw()
    print(f"run finished in {(time.time() - start) / 60:.1f} min")
    return sorted(future.result() for future in futures)


def load(path):
    with np.load(path) as f:
        out = {key: f[key] for key in f.files}
    out["spec"] = json.loads(str(out["spec"]))
    out["data"] = str(out["data"])
    return out
