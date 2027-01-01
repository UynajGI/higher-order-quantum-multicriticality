"""Reproduce Fig. 3 using the six supplied plot tables."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / 'Main' / 'Fig03' / 'data'
INK = '#25303B'
STYLES = {4: ('#3167A7', 'o', '1/2'), 6: ('#B8580A', 's', '2/3'), 8: ('#09775C', '^', '3/4')}
ETAS = (128, 256, 512, 1024)
SYMBOLS = ('o', 's', 'D', '^')
LINES = {4: '-', 6: (0, (3.4, 1.4)), 8: (0, (4.5, 1.3, 1, 1.3))}
MARKS = (0., .000025, .00005, .0001, .0002, .00039, .0007, .001, .002, .0039, .007, .015, .025, .05, .1)
RATE = r'$\kappa_{\mathrm{col}}/\omega_{\mathrm{c}}$'


def main():
    try:
        font_manager.findfont('Times New Roman', fallback_to_default=False)
    except ValueError:
        print('Times New Roman unavailable. Using the Matplotlib STIXGeneral fallback.')
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 11, 'axes.labelsize': 13.2, 'axes.labelpad': 2,
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': .66,
        'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
        'text.color': INK, 'legend.frameon': False, 'lines.solid_capstyle': 'round',
        'path.simplify': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'svg.hashsalt': 'fig3-c5', 'axes.grid': False,
    })
    fig = plt.figure(figsize=(7, 418 / 72), dpi=360)
    axes = []
    for x, y, tag in [(38, 235, 'a'), (286, 235, 'b'), (38, 36, 'c'), (286, 36, 'd')]:
        ax = fig.add_axes([x / 504, y / 418, 191 / 504, 140 / 418], label=tag)
        ax.text(-32 / 191, 1.1, f'({tag})', fontsize=13.6, fontweight='bold', va='center', transform=ax.transAxes)
        ax.tick_params(length=2.8, pad=2, width=.65)
        axes.append(ax)
    phases = [Line2D([], [], color=color, ls=LINES[p], lw=1.45, label=rf'$\phi^{p}$')
              for p, (color, _, _) in STYLES.items()]
    ratios = [Line2D([], [], ls='none', marker=m, ms=6.1, mfc='none', mec=INK, mew=1.15,
                     label=rf'$\eta=2^{{{i}}}$') for i, m in enumerate(SYMBOLS, 7)]
    fig.legend(handles=ratios, loc='center', bbox_to_anchor=(.28, .966), ncol=4,
               handlelength=.72, handletextpad=.27, columnspacing=.87, fontsize=11.8, borderpad=0)
    fig.legend(handles=phases, loc='center', bbox_to_anchor=(.772, .966), ncol=3,
               handlelength=1.95, handletextpad=.36, columnspacing=1.12, fontsize=12, borderpad=0)
    single_branch(axes[0])
    potentials(axes[1])
    steady_state(axes[2])
    recovery(axes[3])
    fig.savefig(OUT / 'Fig3.png', dpi=360)
    fig.savefig(OUT / 'Fig3.pdf', metadata={'CreationDate': None})
    fig.savefig(OUT / 'Fig3.svg', metadata={'Date': None})
    plt.close(fig)
    print(f'Saved Fig3.pdf, Fig3.png and Fig3.svg in {OUT}')


def data(name):
    return np.genfromtxt(ROOT / name, names=True, delimiter=',', dtype=None, encoding='utf-8')


def power_guide(ax, order, start, end, height, offset):
    eta = np.array([start, end])
    y = height * (eta / start) ** (1 - 2 / order)
    ax.plot(eta, y, color='#697883', lw=.7, ls=(0, (3, 2)))
    ax.annotate(rf'$\eta^{{{STYLES[order][2]}}}$', (np.sqrt(eta.prod()), np.sqrt(y.prod())),
                xytext=(0, offset), textcoords='offset points', ha='center', va='center',
                fontsize=10.7, color='#50616F')


def eta_axis(ax, label, limits):
    ax.set(xscale='log', yscale='log', xlim=(112, 1780), ylim=limits, xlabel=r'$\eta$', ylabel=label)
    ax.set_xticks(ETAS, [rf'$2^{{{i}}}$' for i in range(7, 11)])
    ax.minorticks_off()


def eta_symbols(ax, values, color, face, layer):
    for x, y, marker in zip(ETAS, values, SYMBOLS, strict=True):
        ax.plot(x, y, marker=marker, ms=7.1, ls='none',
                mfc=face, mec=color, mew=1.18, zorder=layer)


def single_branch(ax):
    values = data('single_branch.csv')
    eta_axis(ax, r'$n_0$', (1., 200))
    ax.set_yticks([1, 10, 100])
    for p, (color, _, fraction) in STYLES.items():
        group = values[values['phi'] == p]
        np.testing.assert_array_equal(group['eta'], ETAS)
        exponent = 1 - 2 / p
        amp = np.exp(np.mean(np.log(group['n0']) - exponent * np.log(ETAS)))
        xx = np.array([121., 1110.])
        ax.plot(xx, amp * xx**exponent, color=color, ls=LINES[p], lw=1.4)
        eta_symbols(ax, group['n0'], color, 'none', 5)
        ax.text(1180, amp * 1180**exponent, fraction, color=color, ha='left', va='center', fontsize=11.8)


def potentials(ax):
    x, *curves = np.loadtxt(ROOT / 'potentials_qt.csv', delimiter=',', skiprows=1).T
    wells = {int(p): (z, v) for p, z, v in np.loadtxt(ROOT / 'wells_qt.csv', delimiter=',', skiprows=1)}
    teal = STYLES[8][0]
    assert len(x) == 1601 and np.all(np.diff(x) > 0) and np.isfinite(curves).all()
    ax.set(xlim=(-1.1, 1.1), ylim=(-.27, 1.7), xlabel=r'$x$', ylabel=r'$\Phi_{j,b}(x)-\Phi_{j,b}(0)+j$')
    ax.set_xticks([-1, -.5, 0, .5, 1], ['−1', '−0.5', '0', '0.5', '1'])
    ax.set_yticks([0, .5, 1, 1.5], ['0', '0.5', '1', '1.5'])
    ax.axhline(0, color='#BEC9CD', lw=.5, zorder=0)
    for p, y in zip(STYLES, curves[:3], strict=True):
        color, marker, _ = STYLES[p]
        ax.plot(x, y, color=color, ls=LINES[p], lw=1.36)
        if p in wells:
            z, v = wells[p]
            ax.plot([-z, z], [v, v], ls='none', marker=marker, ms=4.8 if p == 8 else 4.15,
                    color=color, mec='white', mew=.45, zorder=5)
    ax.plot(x, curves[3], color=teal, ls=LINES[8], lw=1.36)
    ax.plot(0, 1, 'o', ms=4.1, color=STYLES[4][0], mec='white', mew=.4, zorder=5)
    ax.text(0, 1.3, r'$j=1$', ha='center', va='center', fontsize=11.8)
    ax.text(-.94, -.13, r'$j=0$', ha='center', va='center', color=teal, fontsize=11.2)
    ax.plot(0, 0, 'o', color=INK, ms=4.2, mec='white', mew=.45, zorder=5)
    ax.text(0, -.145, r'$O(x^8)$ leakage', ha='center', va='center', fontsize=10.5)
    z, v = wells[8]
    for sign, label in [(-1, r'$-\sqrt{3}/2$'), (1, r'$\sqrt{3}/2$')]:
        ax.annotate(label, xy=(sign*z, v), xytext=(sign*.91, .57), color=teal, ha='center', va='center',
                    fontsize=10.5, arrowprops=dict(arrowstyle='-', color=teal, lw=.55, shrinkB=3.2))
    for start, end in [((-z, v), (0, 0)), ((0, 0), (z, v))]:
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='-|>', color='#B84438', lw=1.02,
                    connectionstyle='arc3,rad=.025', shrinkA=3.8, shrinkB=3.6, mutation_scale=8))
    for xpos, label in [(-.35, r'$\kappa_{\mathrm{col}}\,\mathcal{D}[\hat{S}_-]$'), (.39, r'$\kappa_{c}\,\mathcal{D}[\hat{a}]$')]:
        angle = np.degrees(np.arctan2(v * 140 / 1.97, z * 191 / 2.2)) * np.sign(xpos)
        ax.annotate(label, xy=(xpos, abs(xpos) * v / z), xytext=(0, 8.5), textcoords='offset points',
                    rotation=angle, rotation_mode='anchor', ha='center', va='center', color='#A6382F', fontsize=10.7)


def steady_state(ax):
    values = data('steady_qt.csv')
    fits = data('fits.csv')
    eta_axis(ax, r'$n_{\mathrm{ss}}$', (.73, 415))
    ax.text(.435, 1.1, RATE + '=', transform=ax.transAxes, ha='right', va='center', fontsize=11.5)
    keys = [Line2D([], [], marker='o', ms=4.2, mec=INK, mew=.8, mfc=INK if k else 'none',
                   ls='none', label=str(k)) for k in (0, .05)]
    ax.legend(handles=keys, loc='center left', bbox_to_anchor=(.46, 1.1), ncol=2, fontsize=11.2,
              handlelength=.8, handletextpad=.4, columnspacing=1.25, borderpad=0, borderaxespad=0)
    ax.set_yticks([1, 5, 10, 50, 100, 200], ['1', '5', '10', '50', '100', '200'])
    for point, rate, slope in fits:
        p = {'U': 4, 'V': 6, 'W': 8}[point]
        color = STYLES[p][0]
        rows = values[(values['point'] == point) & (values['kcol_over_wc'] == rate)]
        eta, photons = rows['eta'], rows['n_ss']
        np.testing.assert_array_equal(eta, ETAS)
        assert (photons > 0).all()
        ax.plot(eta, photons, color=color, ls=LINES[p], lw=1.25)
        eta_symbols(ax, photons, color, color if rate else 'none', 4 if rate else 5)
        shift = {('V', 0): 6.1, ('W', .05): -6.1}.get((point, rate), 0)
        ax.annotate(f'{slope:.3f}', xy=(eta[-1], photons[-1]), xytext=(7, shift), textcoords='offset points',
                    color=color, fontsize=10.5, va='center', arrowprops=dict(arrowstyle='-', color=color, lw=.5,
                    shrinkA=.8, shrinkB=3) if shift else None)
    power_guide(ax, 8, 163, 435, 85, 7.7)
    power_guide(ax, 6, 246, 677, 11.8, -7.5)
    power_guide(ax, 4, 273, 715, 2.93, -7.5)


def rate_axis(ax, small):
    ax.set_xscale('symlog', base=10, linthresh=5e-5, linscale=.45)
    ax.set_xlim(-1.5e-5, .1)
    powers = [-4, -1] if small else [-4, -3, -2, -1]
    ax.set_xticks([0] + [10.**p for p in powers], ['0'] + [rf'$10^{{{p}}}$' for p in powers])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=9.2 if small else 10.5, pad=2, length=2.2 if small else 2.8)
    ax.set_xlabel(RATE, fontsize=10 if small else 13, labelpad=1 if small else 2)


def recovery(ax):
    fits = data('scan_qt.csv')
    rate_axis(ax, False)
    inset = ax.inset_axes([.545, .774, .455, .252], zorder=5)
    inset.patch.set_visible(False)
    rate_axis(inset, True)
    ax.text(.5, 1.1, r'$\eta=256,\,512,\,1024$', transform=ax.transAxes, ha='center', va='center', fontsize=11.5)
    ax.set_ylim(.44, 1.025)
    ax.set_yticks([.5, .6, .7, .8, .9, 1])
    ax.set_ylabel(r'$\nu_{\mathrm{eff}}$', fontsize=13, labelpad=2)
    inset.set_ylim(0, 3.3)
    inset.set_yticks([0, 1, 2, 3])
    inset.set_ylabel(r'$n_{\mathrm{ss}}/n_0$', fontsize=10.1, labelpad=2)
    inset.text(.98, .855, r'$\eta=1024$', fontsize=9.4, ha='right', va='center', transform=inset.transAxes)
    inset.axhline(1, color='#A4ADB3', lw=.48, zorder=0)
    for p, (color, marker, fraction) in STYLES.items():
        rows = fits[fits['phi'] == p]
        x, a, se, q = (rows[key] for key in ('k', 'alpha', 'se', 'Q'))
        assert len(x) == {4: 58, 6: 44, 8: 35}[p] and x[0] == 0 and x[-1] == .1 and np.all(np.diff(x) > 0)
        assert np.all(se > 0) and np.all(a - se > .44) and np.all(a + se < 1.025) and np.all((q > 0) & (q < 3.3))
        ax.axhline(1 - 2 / p, color=color, alpha=.43, lw=.55, zorder=0)
        ax.text(1.035, 1 - 2 / p, fraction, transform=ax.get_yaxis_transform(), ha='left', va='center', color=color, fontsize=10.3)
        ax.fill_between(x, a - se, a + se, facecolor=color, alpha=.21, edgecolor='none', zorder=1)
        indices = np.flatnonzero(np.isin(x, MARKS))
        assert len(indices) == len(MARKS)
        ax.plot(x, a, lw=1.05, color=color, marker=marker, markevery=indices.tolist(), ms=3.45 if p == 8 else 3.05,
                mec='white', mew=.29, clip_on=False)
        inset.plot(x, q, lw=.78, color=color, marker=marker, markevery=indices.tolist(), ms=2.05 if p == 8 else 1.85,
                   mew=0, clip_on=False)


if __name__ == '__main__':
    main()
