import nbformat as nbf, re, sys, os
os.makedirs('build', exist_ok=True)
src = open('sim.py').read() + "\n" + open('tail_cells.py').read()
parts = re.split(r'^# %%', src, flags=re.M)
nb = nbf.v4.new_notebook()
for p in parts:
    if not p.strip(): continue
    if p.startswith(' [markdown]'):
        body = p[len(' [markdown]'):].strip('\n')
        nb.cells.append(nbf.v4.new_markdown_cell("\n".join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))))
    else:
        nb.cells.append(nbf.v4.new_code_cell(p.strip('\n')))
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, 'build/privacy_diagnosis_tradeoff.ipynb')
print(len(nb.cells), 'cells')
