"""The sparse filter must equal a brute-force cone filter, also when it is wider than the grid."""
import numpy as np
import pytest

from clt_topopt.simp import density_filter


@pytest.mark.parametrize("shape,r,rz", [((3, 4, 6), 2.0, 0.0), ((5, 2, 7), 5.0, 5.0), ((2, 3, 4), 6.0, 4.0)])
def test_filter_matches_brute_force(shape, r, rz):
    H, Hs = density_filter(shape, r, rz)
    k, j, i = (a.ravel() for a in np.indices(shape))
    dk, dj, di = (a[:, None] - a[None] for a in (k, j, i))
    z = (dk * r / rz) ** 2 if rz else np.where(dk == 0, 0.0, np.inf)
    W = np.maximum(r - np.sqrt(di**2 + dj**2 + z), 0)
    assert np.allclose(H.toarray(), W) and np.allclose(Hs, W.sum(1))
