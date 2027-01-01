from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIGURES = {
    'Fig01': ('Fig01/plot_fig1.py', 'Fig1.pdf'),
    'Fig02': ('Fig02/plot_fig2.py', 'Fig2.pdf'),
    'Fig03': ('Fig03/plot_fig3.py', 'Fig3.pdf'),
    'Fig04': ('Fig04/plot_fig4.py', 'Fig4.pdf'),
    'FigS01': ('SM/relaxation/parity.py', 'parity.pdf'),
    'FigS02': ('SM/relaxation/confinement.py', 'confinement.pdf'),
}


def main():
    parser = ArgumentParser(description='Render figures from the supplied CSVs without solving the model again.')
    parser.add_argument('--out', type=Path, default=Path('rendered'))
    parser.add_argument('--figures', nargs='+', choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / (key + '.pdf')).exists() for key in args.figures):
        parser.error('Use a new output directory or select other figures.')
    with TemporaryDirectory() as td:
        work = Path(td)
        shutil.copytree(ROOT / 'Plots', work / 'Plots')
        for folder in ['Main', 'SM']:
            for src in (ROOT / folder).glob('*/data/*.csv'):
                dst = work / src.relative_to(ROOT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        for key in args.figures:
            script, pdf = FIGURES[key]
            entry = work / 'Plots' / script
            subprocess.run([sys.executable, '-B', str(entry)], cwd=entry.parent, check=True)
            dest = args.out / (key + '.pdf')
            shutil.copyfile(entry.with_name(pdf), dest)
            print(dest, flush=True)


if __name__ == '__main__':
    main()
