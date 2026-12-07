"""Run the existing Chapter 13 activation functions notebook from a clean kernel."""

import os
import sys
from base64 import b64encode
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
LESSON = ROOT / "notes/13_Multilayer_perceptrons/13_5_Activation.ipynb"
FIXTURE = ROOT / "tests/fixtures/chapter_13_images/maxout.png"


def main():
    notebook = nbformat.read(LESSON, as_version=nbformat.NO_CONVERT)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
    env = {
        **os.environ,
        "PATH": os.pathsep.join(
            (str(Path(sys.executable).parent), os.environ.get("PATH", ""))
        ),
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }
    with TemporaryDirectory() as cwd:
        image_dir = Path(cwd) / "chapter_13_images"
        image_dir.mkdir()
        copyfile(FIXTURE, image_dir / FIXTURE.name)
        NotebookClient(notebook, kernel_name="python3", timeout=60).execute(
            cwd=cwd, env=env
        )

    outputs = [
        output
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.outputs
    ]
    images = [
        output.data["image/png"]
        for output in outputs
        if "image/png" in output.get("data", {})
    ]
    reference = b64encode(FIXTURE.read_bytes()).decode("ascii")
    if reference not in images or not any(image != reference for image in images):
        raise SystemExit(
            "Chapter 13 did not render both the activation plots and reference image."
        )
    if any(
        "ERROR:" in output.get("text", "")
        for output in outputs
        if output.output_type == "stream"
    ):
        raise SystemExit(
            "Chapter 13 reported an error while running its setup commands."
        )
    print(
        "Chapter 13 ran every code cell and rendered the activation plots and reference image."
    )


if __name__ == "__main__":
    main()
