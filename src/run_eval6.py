import sys, evalreal as E
from multiprocessing import Pool
names = sys.argv[1].split(","); methods = [m for m in E.SPEC if m != "BW-BKMeans"] if len(sys.argv) < 3 else sys.argv[2].split("|")
if __name__ == "__main__":
    with Pool(2) as p: p.map(E.run, [(n, m) for n in names for m in methods], chunksize=1)
    print("ALL DONE")
