"""Check notebook schemas, README links, and the local Jupyter kernel."""

import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from urllib.parse import unquote, urlsplit

import mistune
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
MAIN_LINK = re.compile(r"/neonwatty/machine-learning-refined/(?:blob|tree)/main/(.+)")
parse_markdown = mistune.create_markdown(renderer="ast", plugins=["table"])


def markdown_links(tokens):
    for token in tokens:
        if token["type"] in {"image", "link"}:
            yield token["attrs"]["url"]
        yield from markdown_links(token.get("children", ()))


def local_target(readme, link):
    url = urlsplit(link)
    if url.hostname in {"github.com", "colab.research.google.com"}:
        path = (
            url.path.removeprefix("/github")
            if url.hostname == "colab.research.google.com"
            else url.path
        )
        match = MAIN_LINK.fullmatch(path)
        if match:
            return ROOT / unquote(match[1])
    if not (url.scheme or url.netloc) and url.path and not url.path.startswith("/"):
        return readme.parent / unquote(url.path)
    return None


def check_files():
    paths = (
        subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
        .decode("utf-8")
        .split("\0")
    )
    notebooks = readmes = 0
    errors = []
    for path in filter(None, paths):
        file = ROOT / path
        if file.suffix == ".ipynb":
            notebooks += 1
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    errors.append(f"{path}: notebook JSON must be an object")
                    continue
                nbformat.validate(nbformat.from_dict(data))
            except json.JSONDecodeError as error:
                errors.append(f"{path}: {error}")
            except nbformat.ValidationError as error:
                errors.append(f"{path}: {error.message}")
        elif file.name.lower() == "readme.md":
            readmes += 1
            links = dict.fromkeys(
                markdown_links(parse_markdown(file.read_text(encoding="utf-8")))
            )
            for link in links:
                target = local_target(file, link)
                if target is not None and not target.exists():
                    errors.append(f"{path}: missing link target {link}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"Validated {notebooks} notebooks and checked local links in {readmes} READMEs."
    )


def smoke_test_kernel():
    source = dedent("""\
        import autograd.numpy as np
        from autograd import grad
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        assert np.isclose(grad(lambda x: x**2)(3.0), 6.0)
        figure, axes = plt.subplots()
        axes.plot([0, 1], [0, 1])
        figure.canvas.draw()
        plt.close(figure)
        """)
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    with TemporaryDirectory() as cwd:
        NotebookClient(notebook, kernel_name="python3", timeout=30).execute(cwd=cwd)
    print("A fresh Python kernel ran automatic differentiation and headless plotting.")


if __name__ == "__main__":
    check_files()
    smoke_test_kernel()
