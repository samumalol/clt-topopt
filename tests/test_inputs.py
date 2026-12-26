"""Box size, voxel size and volume ratio are free inputs: grid, openings count and resume must follow them."""
import os
import sys

import numpy as np
import pytest

from clt_topopt import SlabDomain
from clt_topopt.postprocess import count_openings
from clt_topopt.simp import LocalAverage, density_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import generate_options as go


@pytest.mark.parametrize("box,voxel,lamella,shape", [
    ((6, 3, 0.2), (0.1, 0.1, 0.04), None, (5, 30, 60)),
    ((4.03, 2, 1.1), 0.1, None, (11, 20, 40)),
    ((5, 2.5, 0.9), 0.05, 0.1, (18, 50, 100)),
])
def test_box_keeps_its_size(box, voxel, lamella, shape):
    d = SlabDomain.from_box(*box, voxel, lamella)
    assert d.shape == shape
    assert np.allclose([d.nelx * d.dx, d.nely * d.dy, d.nelz * d.dz], box)
    assert set(np.diff(d.layup)) <= {90.0, -90.0}


def test_column_wider_than_the_slab():
    from clt_topopt import support_mask_from_points

    d = SlabDomain.from_box(2.4, 0.2, 1.6, 0.05)
    mask, _ = support_mask_from_points(d, [(0.1, 0.1)], 0.4)
    assert mask[:, :8].all() and not mask[:, 8:].any()


def test_fft_average_equals_sparse_filter():
    for shape, r, rz in (((3, 4, 6), 2.0, 1.5), ((5, 2, 7), 5.0, 6.0)):
        x = np.random.default_rng(0).random(int(np.prod(shape)))
        H, Hs = density_filter(shape, r, rz)
        f = LocalAverage(shape, r, rz)
        assert np.allclose(f.weigh(x), H @ x) and np.allclose(f.sums, Hs)


def test_count_openings():
    a = np.ones((5, 7, 9), bool)
    assert count_openings(a) == 0
    a[:, 2, 2] = False
    assert count_openings(a) == 1
    a[2, 5, :] = False
    assert count_openings(a) == 2
    a[2, 4, 6] = False  # widens the second hole only
    assert count_openings(a) == 2
    b = np.ones((5, 5, 5), bool)
    b[2, 2, 2] = False  # a closed cavity is not an opening
    assert count_openings(b) == 0


def run(monkeypatch, out, *extra):
    argv = ["x", "--length", "1.6", "--width", "0.8", "--height", "0.8", "--voxel", "0.1", "--ratio", "0.3", "--workers", "2", "--out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    go.main()
    return np.load(out / "options.npz")["designs"].astype(bool)


def test_generate_then_continue(tmp_path, monkeypatch):
    from scipy import ndimage

    out = tmp_path / "o"
    first = run(monkeypatch, out, "--count", "2")
    more = run(monkeypatch, out, "--count", "4")
    assert first.shape == (2, 8, 8, 16) and len(more) == 4
    assert all(any((d == m).all() for m in more) for d in first)
    for d in more:
        assert ndimage.label(d)[1] == 1 and d.sum() == round(0.3 * d.size) and d[-1].all()
    assert len(list((out / "obj").glob("*.obj"))) == 4 and (out / "overview_01.png").exists()
    with pytest.raises(SystemExit):  # other inputs must not be mixed into the same folder
        run(monkeypatch, out, "--count", "4", "--height", "0.9")


@pytest.mark.parametrize("bad", [["--ratio", "0.1"], ["--columns", "9,9"], ["--voxel", "3"], ["--columns", "0.4,0.4; 0.5,0.4"]])
def test_bad_inputs_are_explained(tmp_path, monkeypatch, bad):
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, tmp_path / "o", "--count", "1", *bad)
    assert isinstance(e.value.code, str) and not (tmp_path / "o").exists()
