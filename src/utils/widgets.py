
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
