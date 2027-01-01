"""Generate the equilibrium map, interpolated inset and A/P/B cut."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'SM/Phase/code'))
from model import mp, np, cep, sections, save, matter, X


def main():
    boundary, _, mid, _ = sections()
    curves, spectra = [], []
    for m, n, q, d, s, _ in boundary:
        a = cep(3+2*n)
        curves.append([n, a[0], m, mp.sqrt(a[2])/2, mp.sqrt(q)/2, mp.sqrt(q*s)])
        for label, row in [('CEP', a), ('SP', (m, n, q, d, s, s))]:
            mu, nu, w, depth, _, y = row
            x = mp.sqrt(w*y)
            levels = (matter(mu, nu)+float(x)*X).eigenenergies()
            spectra.append([label, mu, nu, x, y, -depth, *levels])
    save(__file__, 'boundaries', 'lambda3 lambda2_CEP lambda2_SP gamma_CEP gamma_SP x_SP_abs', curves)
    save(__file__, 'boundary_spectra', 'branch lambda2 lambda3 x density V_min E0 E1 E2 E3 E4 E5 E6 E7', spectra)
    abscissa, _, sp = np.array(curves, float).T[:3]
    ns = np.linspace(-.9-.055, -.9+.055, 141)
    save(__file__, 'inset', 'lambda3 lambda2_CEP lambda2_SP',
         ([n, cep(3+2*mp.mpf(str(n)))[0], np.interp(n, abscissa, sp)] for n in ns))
    cut = []
    for key, (m, n, q, d, s, y) in zip('APB', mid[::140]):
        cut.append([key, m, n, mp.sqrt((1-4*m+2*n)/12), mp.sqrt(q)/2, s, y])
    save(__file__, 'cut', 'point lambda2 lambda3 gamma_onset gamma_event n_before n_after', cut)
    save(__file__, 'straight_lines', 'feature lambda2 lambda3', [
        ('tricritical', -.5, 0), ('tricritical', .5, .5), ('continuation', -1.64, -.57),
        ('continuation', -.5, 0), ('E3_zero', -1.64, -1.5), ('E3_zero', -.5, -1.5),
        ('E1_zero', -.5, -1.5), ('E1_zero', .5, .5), ('E2_zero', .5, .5), ('E2_zero', .5, .56)])
    save(__file__, 'markers', 'point lambda2 lambda3 gamma_c',
         [(name, m, n, mp.sqrt((1-4*m+2*n)/mp.mpf(12)))
          for name, m, n in [('C4', 0, 0), ('C6', 0, .25), ('C8', -.5, 0)]])


if __name__ == '__main__':
    main()
