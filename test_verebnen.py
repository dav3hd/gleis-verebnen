from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import verebnen as V
from make_demo import EXAMPLE_META, make


@pytest.fixture
def meta() -> V.Meta:
    return V.parse_meta(EXAMPLE_META)


def test_parse_meta(meta: V.Meta) -> None:
    assert meta.track_name == "Gls4_km"
    assert meta.chainage == pytest.approx(26749.5999)
    assert meta.f("AzimuthAngle_rad") == pytest.approx(-0.899466)  # Inline-Kommentar entfernt
    np.testing.assert_allclose(meta.vec("TrackCenter_m"), [4477050.5056, 5703147.1444, 96.8938])
    assert V.base_name(meta) == "Gls4_km_26749.600"


def test_frame_orthonormal_and_right(meta: V.Meta) -> None:
    fr = V.build_frame(meta)
    M = np.vstack([fr.t, fr.n, fr.v])
    np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-12)
    assert fr.n[2] == 0.0 and fr.v[2] > 0
    assert np.dot(fr.n, meta.vec("RightRail_m") - meta.vec("LeftRail_m")) > 0


def test_frame_rejects_swapped_rails() -> None:
    txt = (EXAMPLE_META.replace("LeftRail_m=", "TMP=").replace("RightRail_m=", "LeftRail_m=")
           .replace("TMP=", "RightRail_m="))
    with pytest.raises(ValueError, match="LeftRail"):
        V.build_frame(V.parse_meta(txt))


@pytest.mark.parametrize("src", ["meta", "rails", "cant"])
def test_rails_transform(meta: V.Meta, src: str) -> None:
    fr = V.build_frame(meta)
    a = V.determine_alpha(meta, fr, src)
    assert a.alpha > 0  # rechte Schiene höher -> positives α
    qg, hg, s = V.transform(fr, np.vstack([meta.vec("LeftRail_m"), meta.vec("RightRail_m")]), a.alpha)
    np.testing.assert_allclose(qg, [-0.71815, 0.71815], atol=1e-3)
    np.testing.assert_allclose(hg, [0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(s, [0.0, 0.0], atol=1e-3)
    assert all(c["ok"] for c in V.validate(meta, fr, a.alpha))


def test_synthetic_point(meta: V.Meta) -> None:
    fr = V.build_frame(meta)
    alpha = 0.05  # bewusst groß, damit die Drehung messbar ist
    # Punkt im gedrehten System: QG=2.0, HG=1.0, s=0.3 -> in Welt zurückrechnen
    QG, HG, S = 2.0, 1.0, 0.3
    q = QG * math.cos(alpha) - HG * math.sin(alpha)
    h = QG * math.sin(alpha) + HG * math.cos(alpha)
    p = fr.c + S * fr.t + q * fr.n + h * fr.v
    qg, hg, s = V.transform(fr, p[None, :], alpha)
    assert qg[0] == pytest.approx(QG, abs=1e-8)
    assert hg[0] == pytest.approx(HG, abs=1e-8)
    assert s[0] == pytest.approx(S, abs=1e-8)


def test_synthetic_point_world_offsets(meta: V.Meta) -> None:
    """Punkt 1 m senkrecht über dem Ursprung (lotrecht, α=0): q=0, h≈1 (cos Längsneigung)."""
    fr = V.build_frame(meta)
    p = fr.c + np.array([0.0, 0.0, 1.0])
    s, q, h = V.to_track(fr, p[None, :])
    assert q[0] == pytest.approx(0.0, abs=1e-12)
    assert h[0] == pytest.approx(math.cos(math.asin(fr.t[2])), abs=1e-12)
    assert s[0] == pytest.approx(fr.t[2], abs=1e-12)


def test_end_to_end(tmp_path: Path) -> None:
    make(tmp_path / "in")
    rc = V.main([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--laz-out"])
    assert rc == 0
    rep = json.loads((tmp_path / "out" / "Gls4_km_26749.600.json").read_text())
    assert rep["all_checks_ok"]
    assert rep["filter"]["points_kept"] < rep["filter"]["points_total"]
    assert rep["crs"]["epsg"] == 31468
    for ext in (".csv", ".dxf", ".png", "_QG_HG_s.laz"):
        assert (tmp_path / "out" / f"Gls4_km_26749.600{ext}").exists()
    import laspy
    out = laspy.read(tmp_path / "out" / "Gls4_km_26749.600_QG_HG_s.laz")
    assert np.abs(out.z).max() <= 1.5 + 1e-4
    assert out.x.min() < -4 and out.x.max() > 4


def test_bbox_abort(tmp_path: Path) -> None:
    # Meta in UTM statt GK -> TrackCenter außerhalb der Punktwolke
    m, l = make(tmp_path)
    m.write_text(EXAMPLE_META.replace("4477050", "377050"))
    with pytest.raises(RuntimeError, match="Koordinatensystem"):
        V.process_pair(m, l, V.Options(out_dir=tmp_path / "o"))


# ----------------------------------------------------------------------------- Rauschfilter
def test_grid_isolated_point_is_noise() -> None:
    rng = np.random.default_rng(0)
    cluster = rng.normal(0, 0.01, (200, 2))
    pts = np.vstack([cluster, [[1.0, 1.0]]])
    noise = V.grid_noise_mask(pts[:, 0], pts[:, 1], 0.03, 3)
    assert noise[-1]
    assert not noise[:-1].any()


def test_grid_counts_exact_small_case() -> None:
    # Zellen ix = 0, 1, 2 (Abstand 0↔2 = zwei Zellen -> keine Nachbarn), ein weit entfernter Punkt
    x = np.array([0.00, 0.04, 0.07, 5.0])
    y = np.array([0.00, 0.01, 0.02, 5.0])
    np.testing.assert_array_equal(V.grid_neighbor_counts(x, y, 0.03), [1, 2, 1, 0])


def test_grid_no_cell_boundary_effect() -> None:
    """Punkt allein in seiner Zelle, aber direkt neben einem dichten Bereich der Nachbarzelle,
    darf nicht als Rauschen gelten (Schwäche einer reinen Zellbelegung/Quadtree)."""
    cell = 0.03
    dense = np.column_stack([np.linspace(0.031, 0.059, 50), np.full(50, 0.015)])  # Zelle ix=1
    lone = np.array([[0.0295, 0.015]])                                             # Zelle ix=0, 1.5 mm daneben
    pts = np.vstack([dense, lone])
    assert not V.grid_noise_mask(pts[:, 0], pts[:, 1], cell, 3)[-1]


def test_grid_matches_bruteforce() -> None:
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 1, (800, 2))
    cell = 0.05
    got = V.grid_neighbor_counts(pts[:, 0], pts[:, 1], cell)
    c = np.floor((pts - pts.min(axis=0)) / cell).astype(int)
    diff = np.abs(c[:, None, :] - c[None, :, :]).max(axis=2)
    np.testing.assert_array_equal(got, (diff <= 1).sum(axis=1) - 1)


def test_grid_empty_and_invalid() -> None:
    assert V.grid_noise_mask(np.array([]), np.array([]), 0.03, 3).size == 0
    with pytest.raises(ValueError):
        V.grid_neighbor_counts(np.zeros(3), np.zeros(3), 0.0)


@pytest.mark.parametrize("drop", [False, True])
def test_end_to_end_denoise(tmp_path: Path, drop: bool) -> None:
    make(tmp_path / "in", noise_points=60)
    args = [str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--laz-out",
            "--denoise-drop" if drop else "--denoise"]
    assert V.main(args) == 0
    rep = json.loads((tmp_path / "out" / "Gls4_km_26749.600.json").read_text())
    dn = rep["denoise"]
    assert rep["all_checks_ok"] and dn["enabled"] and dn["mode"] == ("drop" if drop else "flag")
    import laspy
    out = laspy.read(tmp_path / "out" / "Gls4_km_26749.600_QG_HG_s.laz")
    above = np.asarray(out.y) > 0.2            # dort liegt nur injiziertes Rauschen
    if drop:
        assert above.sum() <= 2                # (fast) alles Rauschen entfernt
        assert rep["filter"]["points_output"] == rep["filter"]["points_kept"] - dn["noise_points"]
    else:
        cls = np.asarray(out.classification)
        assert (cls[above] == V.NOISE_CLASS).mean() > 0.95      # Rauschen erkannt
        assert (cls[~above] == V.NOISE_CLASS).mean() < 0.01     # Profil bleibt erhalten
        csv = np.genfromtxt(tmp_path / "out" / "Gls4_km_26749.600.csv", delimiter=",", names=True,
                            skip_header=9)
        assert csv["noise"].sum() == dn["noise_points"]
