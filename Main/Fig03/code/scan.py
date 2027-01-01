from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'SM'/'Dissipation'/'code'))
import joint
ROOT=Path(__file__).resolve().parent.parent/'data'
import csv
from concurrent.futures import ProcessPoolExecutor
joint.PROJECT=False
joint.OUTPUT=ROOT

BASES={4:[(80,0),(100,0),(128,0),(88,.48)],6:[(132,0),(176,0),(244,0),(148,.8)],8:[(252,0),(174,.72),(204,.9),(184,1.05)]}

def main():
    with (ROOT/'midpoint.csv').open() as f:rows=list(csv.DictReader(f))
    tasks=[]
    for p in (8,6,4):
        for i in (2,3,1,0):
            n,r=BASES[p][i]
            rates=[float(row['k']) for row in rows if int(row['phi'])==p] if i else [0.,.05]
            tasks.append((p,128*2**i,n,r,rates))
    tasks.extend([(8,256,464,0,[0.]),(8,256,500,0,[.05])])
    tasks.append((8,256,480,0,[float(row['k']) for row in rows if int(row['phi'])==8]))
    chosen=[tasks[int(t)] for t in sys.argv[2:]] if sys.argv[2:] else tasks
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for result in pool.map(joint.solve_group,chosen):
            if result[1]:
                raise RuntimeError(result)
            tag=result[0]
            file,=ROOT.glob(tag+'_*.csv')
            file.replace(ROOT/(tag+'.csv'))


if __name__=='__main__':main()
