"""The PARDISO wrapper must reuse its symbolic analysis and still give exact solves."""
import numpy as np

from clt_topopt import LoadCase, SlabDomain, TopOptProblem, rect_mask, support_mask_from_points
from clt_topopt.fe import SPDSolver


def test_analysis_reused_and_values_refactorised():
    d = SlabDomain(nelx=12, nely=6)
    sup, _ = support_mask_from_points(d, [(1, 0.5), (5, 0.5), (3, 2.5)])
    p = TopOptProblem(d, LoadCase(rect_mask(d, 0, 0, 6, 3), sup))
    if p.solver.backend != "pardiso":
        return
    K1 = p.assembler.assemble(p.KE_upper[p.elem_group])
    K2 = p.assembler.assemble(p.KE_upper[p.elem_group] * 0.5)
    phases = []
    orig = p.solver._pardiso.set_phase
    p.solver._pardiso.set_phase = lambda ph: (phases.append(ph), orig(ph))
    u1 = p.solver.solve(K1, p.F_free)
    u2 = p.solver.solve(K2, p.F_free)
    assert phases == [11, 23, 23]
    assert np.allclose(u2, 2 * u1, rtol=1e-9)
    ref = SPDSolver("scipy").solve(K1, p.F_free)
    assert np.allclose(u1, ref, rtol=1e-8, atol=1e-14 * np.abs(ref).max())
    p.solver.free()
    assert np.allclose(p.solver.solve(K1, p.F_free), u1)
