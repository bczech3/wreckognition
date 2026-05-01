
import nbformat

input_file = "notebooks/localizer_experiments.ipynb"
output_file = "notebooks/localizer_experiments.ipynb"

with open(input_file, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=nbformat.NO_CONVERT)
    
if 'widgets' in nb.metadata:
    del nb.metadata['widgets']
    print("Successfully removed 'widgets' metadata.")
else:
    print("No 'widgets' metadata found.")
    
with open(output_file, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

# nb = nbformat.read("notebooks/localizer_experiments.ipynb", as_version=nbformat.NO_CONVERT)
# if "widgets" in nb.metadata and "state" not in nb.metadata.widgets:
#     nb.metadata["widgets"] = {"state": {}}
#     nbformat.write(nb, "notebooks/notebook_fixed.ipynb")

