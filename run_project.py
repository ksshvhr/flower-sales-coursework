"""Rebuild the three notebooks and the dashboard from the local source files."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    os.environ.update(PYTHONUTF8='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                      MPLBACKEND='module://matplotlib_inline.backend_inline', PYDEVD_DISABLE_FILE_VALIDATION='1')
    (ROOT/'results').mkdir(exist_ok=True)
    report_file = ROOT/'results'/'execution_report.json'
    report = []
    report_file.write_text('[]', encoding='utf-8')
    for stage in ('2.3','2.4','2.5'):
        filename, = ROOT.glob(f'Вахрушева_{stage}_*.ipynb')
        print(f'Выполняется {filename.name}', flush=True)
        book = nbformat.read(filename, as_version=4)
        for cell in book.cells:
            if cell.cell_type == 'code':
                cell.outputs = []
                cell.execution_count = None
        start = perf_counter()
        client = NotebookClient(book, kernel_name='python3', timeout=900, allow_errors=False,
                                resources={'metadata':{'path':str(ROOT)}}, record_timing=False)
        client.execute()
        code = [cell for cell in book.cells if cell.cell_type == 'code' and cell.source.strip()]
        if not all(cell.execution_count for cell in code):
            raise RuntimeError(f'Часть ячеек не выполнена в {filename.name}')
        nbformat.validate(book)
        staged = filename.with_suffix('.next.ipynb')
        nbformat.write(book, staged)
        staged.replace(filename)
        report.append({'file':filename.name,'executed_code_cells':len(code),'errors':0,
                       'seconds':round(perf_counter()-start,2),'engine':'Jupyter / nbclient'})
        report_file.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Готово: {len(code)} ячеек', flush=True)
    subprocess.run([sys.executable,str(ROOT/'make_dashboard.py')],cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
