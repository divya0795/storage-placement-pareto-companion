"""Check that the incremental archive update returns exactly what a full non-dominated re-filter would."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from algorithms import archive_update, nd_feasible
rng = np.random.default_rng(1)
for trial in range(300):
    d = rng.integers(2, 5)
    AF = np.empty((0, d)); AX = np.empty((0, 3), int)
    RF = np.empty((0, d)); RX = np.empty((0, 3), int)
    for step in range(30):
        n = rng.integers(1, 60)
        BF = rng.integers(0, 6, (n, d)).astype(float)   # many ties and duplicates
        BX = rng.integers(0, 1000, (n, 3))
        AF, AX = archive_update(AF, AX, BF, BX)
        F2 = np.vstack([RF, BF]); X2 = np.vstack([RX, BX])
        RF, RX = nd_feasible(F2, np.zeros(len(F2)), X2)
        assert np.array_equal(AF, RF) and np.array_equal(AX, RX), (trial, step)
print('archive_update == nd_feasible on 9000 random updates')
