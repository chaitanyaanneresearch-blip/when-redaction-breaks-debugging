import nbformat, base64, time
from nbclient import NotebookClient
t=time.time()
nb = nbformat.read('build/privacy_diagnosis_tradeoff.ipynb', as_version=4)
NotebookClient(nb, timeout=3600, kernel_name='python3', resources={'metadata': {'path': 'build'}}).execute()
nbformat.write(nb, 'build/privacy_diagnosis_tradeoff.ipynb')
out = open('nb_out.txt','w')
for i,c in enumerate(nb.cells):
    if c.cell_type=='code':
        for o in c.outputs:
            if o.output_type=='stream': out.write(f"--- cell {i}\n{o.text}\n")
            elif o.output_type=='error': print('ERR', i, o.ename, o.evalue)
            elif o.output_type=='display_data' and 'image/png' in o.data:
                open('build/fig_preview.png','wb').write(base64.b64decode(o.data['image/png']))
out.close()
print('executed in', round(time.time()-t), 's;', len(nb.cells), 'cells')
