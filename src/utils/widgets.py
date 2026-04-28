
import nbformat

nb = nbformat.read("notebooks/localizer_experiments.ipynb", as_version=nbformat.NO_CONVERT)
if "widgets" in nb.metadata and "state" not in nb.metadata.widgets:
    nb.metadata["widgets"] = {"state": {}}
    nbformat.write(nb, "notebooks/localizer_experiments.ipynb")

