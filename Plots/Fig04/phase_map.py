"""Original plotting styles and canvas for the two paths and three photon scans."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,colors
folder=Path(__file__).resolve().parent
W,H=510.,490.
navy='#1F4E79'; red='#C0392B'; teal='#137D76'; plum='#8E446E'; amber='#E9B949'
ochre='#AF6503'; ink='#142638'; grey='#536370'; edge='#34424C'
font={'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
      'font.size':10.5,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
      'svg.fonttype':'path','svg.hashsalt':'crescent-wells-01','axes.labelsize':12.6,
      'axes.edgecolor':edge,'axes.linewidth':.63,'axes.labelcolor':ink,
      'xtick.color':ink,'ytick.color':ink,'text.color':ink,'lines.solid_capstyle':'round',
      'xtick.direction':'in','ytick.direction':'in','xtick.major.size':2.3,'ytick.major.size':2.3,
      'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.pad':2.4,'ytick.major.pad':2.4,
      'axes.labelpad':0.55,'savefig.pad_inches':0}
mpl.rcParams.update(font)
def mix(a,b,s):
    return (1-s)*np.asarray(colors.to_rgb(a))+s*np.asarray(colors.to_rgb(b))
