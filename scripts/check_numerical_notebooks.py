"""Smoke-test the four lessons from issue #62 with the shared notebook assets."""

import argparse
import os
import sys
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from textwrap import dedent

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SEED = """\
import random as _smoke_random
import numpy as _smoke_np
_smoke_random.seed(0)
_smoke_np.random.seed(0)
"""
LESSONS = {
    "notes/3_First_order_methods/3_2_First.ipynb": (
        ("chapter_3_library",),
        """\
        _smoke_np.testing.assert_allclose(weight_history[-1], [-0.5, 0.25])
        _smoke_np.testing.assert_allclose(cost_history[-1], 20.375)
        """,
    ),
    "notes/5_Linear_regression/5_7_Probabilistic.ipynb": (
        ("chapter_5_datasets", "chapter_5_library"),
        """\
        _design = _smoke_np.column_stack((_smoke_np.ones(len(demo.x)), demo.x))
        _expected = _smoke_np.linalg.lstsq(_design, demo.y, rcond=None)[0]
        _smoke_np.testing.assert_allclose(
            demo.w_hist[-1].ravel(), _expected, rtol=1e-6, atol=1e-7
        )
        _starting_weights = _smoke_np.array([[0.5], [0.8]])
        demo.run_algo(algo="newtons_method", w_init=_starting_weights, max_its=1)
        _starting_weights.fill(0)
        _smoke_np.testing.assert_allclose(demo.w_hist[0].ravel(), [0.5, 0.8])
        """,
    ),
    "notes/6_Linear_twoclass_classification/6_5_SVMs.ipynb": (
        ("chapter_6_datasets", "chapter_6_images", "chapter_6_library"),
        """\
        assert _smoke_np.isfinite(_smoke_np.asarray(demo5.big_whist)).all()
        """,
    ),
    "notes/7_Linear_multiclass_classification/7_4_Comparison.ipynb": (
        ("chapter_7_datasets", "chapter_7_images", "chapter_7_library"),
        """\
        assert _smoke_np.isfinite(_smoke_np.asarray(weight_history)).all()
        assert all(_smoke_np.isfinite(multiclass_softmax(w)) for w in weight_history)
        """,
    ),
}


def check_lesson(path, directories, checks, assets):
    print(f"Running {path}", flush=True)
    notebook = nbformat.read(ROOT / path, as_version=nbformat.NO_CONVERT)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
    notebook.cells.insert(0, nbformat.v4.new_code_cell(SEED))
    notebook.cells.append(nbformat.v4.new_code_cell(dedent(checks)))

    env = {
        **os.environ,
        "PATH": os.pathsep.join(
            (str(Path(sys.executable).parent), os.environ.get("PATH", ""))
        ),
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    with TemporaryDirectory() as cwd:
        for name in directories:
            source = assets / Path(path).parent / name
            copytree(source, Path(cwd) / name)
        NotebookClient(notebook, kernel_name="python3", timeout=60).execute(
            cwd=cwd, env=env
        )

    outputs = [
        output
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.outputs
    ]
    if not any("image/png" in output.get("data", {}) for output in outputs):
        raise SystemExit(f"{path} did not render a PNG in the fresh kernel.")
    if any(
        "ERROR:" in output.get("text", "")
        for output in outputs
        if output.output_type == "stream"
    ):
        raise SystemExit(f"{path} reported an error while running its setup commands.")
    print(f"Passed {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Path to a notes-assets checkout")
    args = parser.parse_args()
    for path, (directories, checks) in LESSONS.items():
        check_lesson(path, directories, checks, args.assets)


if __name__ == "__main__":
    main()
