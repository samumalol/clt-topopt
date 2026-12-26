"""The porosity term must break solid regions up and keep one connected, exact-volume piece."""
import numpy as np
from scipy import ndimage

from clt_topopt import LoadCase, SIMPSettings, SlabDomain, TopOptProblem


def test_porosity_opens_up_solid_regions():
    d = SlabDomain(length=1.6, width=0.1, nelx=32, nely=1, layup=(0.0, 90.0) * 10, layer_thickness=0.05)
    sup = np.zeros((1, 32), bool)
    sup[:, :5] = True
    p = TopOptProblem(d, LoadCase(np.ones((1, 32)), sup))
    M, _, Ms = p.filter(4.0, 4.0)
    peak = {}
    for w in (0.0, 60.0):
        r = p.optimize(SIMPSettings(
            volfrac=0.4, rmin=1.8, rmin_z=1.8, porosity_weight=w, local_volume=0.65, local_radius=4.0, local_radius_z=4.0,
            beta_every=15, beta_max=64.0, tol_beta=0.0, tol_obj=0.0, move=0.1, max_iter=120))
        x = r.design.ravel().astype(float)
        peak[w] = np.mean(np.maximum((M @ x) / Ms - 0.65, 0.0))
        assert ndimage.label(r.design)[1] == 1 and x.sum() == round(0.4 * x.size)
        assert r.design[-1].all() and r.design[0][sup].all()
    print("mean excess of local density over 0.65:", peak)
    assert peak[60.0] < 0.6 * peak[0.0]
