"""Chen-Millero / UNESCO sound speed (sonar-z25q), opt-in `envbuild.sound_speed(..., formula="chen_millero")`.

Check values typed independently from the owner's copies of the two papers (never committed):
- Wong and Zhu (1995), J. Acoust. Soc. Am. 97 (3), 1732-1736, Table III (p. 1735): c (m/s) from their eq. (1) with the
  ITS-90 coefficients of their Table I, S = 25-40 PSU, t90 = 0-40 deg C, P = 0-1000 bars, printed to 0.001 m/s.
- Chen and Millero (1977), J. Acoust. Soc. Am. 62 (5), 1129-1135, Table II (one atmosphere, p. 1132) and Table IV
  (35 per mil, p. 1133), printed to 0.01 m/s, from their eqs. (3)-(5) on IPTS-68.
Reading note: docs/references/sound_speed_chen_millero_wong_zhu.md."""

import warnings

import numpy as np
import pytest

from gpusonar import acoustics
from gpusonar import envbuild as eb

T5 = (0.0, 10.0, 20.0, 30.0, 40.0)
P11 = tuple(100.0 * i for i in range(11))
# Wong and Zhu (1995) Table III: {S: rows over P = 0, 100, ..., 1000 bars, columns t90 = 0, 10, 20, 30, 40 deg C}
WZ_TABLE_III = {
    25.0: """1435.790 1477.693 1510.330 1535.234 1553.466
1452.012 1494.127 1526.980 1552.141 1570.575
1468.623 1510.722 1543.635 1568.970 1587.602
1485.579 1527.462 1560.294 1585.720 1604.532
1502.838 1544.332 1576.954 1602.389 1621.351
1520.359 1561.316 1593.613 1618.976 1638.047
1538.099 1578.398 1610.269 1635.479 1654.604
1556.016 1595.564 1626.920 1651.897 1671.009
1574.067 1612.796 1643.564 1668.228 1687.247
1592.212 1630.081 1660.200 1684.471 1703.306
1610.407 1647.401 1676.824 1700.624 1719.171""",
    30.0: """1442.454 1483.753 1515.895 1540.416 1558.342
1458.775 1500.235 1532.554 1557.302 1575.382
1475.448 1516.851 1549.201 1574.106 1592.358
1492.434 1533.591 1565.836 1590.826 1609.250
1509.694 1550.442 1582.461 1607.461 1626.040
1527.190 1567.393 1599.077 1624.009 1642.708
1544.883 1584.434 1615.686 1640.470 1659.236
1562.733 1601.552 1632.288 1656.841 1675.604
1580.702 1618.737 1648.886 1673.123 1691.795
1598.751 1635.977 1665.479 1689.313 1707.789
1616.842 1653.261 1682.070 1705.409 1723.566""",
    35.0: """1449.139 1489.832 1521.478 1545.615 1563.232
1465.543 1506.348 1538.132 1562.467 1580.191
1482.264 1522.972 1554.756 1579.232 1597.104
1499.266 1539.696 1571.355 1595.909 1613.946
1516.512 1556.514 1587.932 1612.496 1630.693
1533.969 1573.419 1604.492 1628.994 1647.322
1551.599 1590.404 1621.040 1645.399 1663.809
1569.368 1607.461 1637.580 1661.712 1680.129
1587.240 1624.584 1654.117 1677.931 1696.259
1605.179 1641.766 1670.655 1694.055 1712.175
1623.150 1659.000 1687.198 1710.082 1727.853""",
    40.0: """1455.849 1495.935 1527.083 1550.835 1568.141
1472.321 1512.469 1543.718 1567.637 1585.006
1489.073 1529.084 1560.304 1584.349 1601.841
1506.073 1545.777 1576.850 1600.968 1618.619
1523.290 1562.547 1593.364 1617.494 1635.310
1540.690 1579.389 1609.853 1633.925 1651.885
1558.241 1596.302 1626.325 1650.261 1668.316
1575.912 1613.282 1642.787 1666.500 1684.574
1593.670 1630.328 1659.248 1682.642 1700.629
1611.483 1647.435 1675.714 1698.685 1716.453
1629.318 1664.603 1692.195 1714.628 1732.017""",
}
T9 = tuple(5.0 * i for i in range(9))
# Chen and Millero (1977) Table II: one atmosphere, rows S = 0, 5, ..., 40 per mil, columns t = 0, 5, ..., 40 deg C
CM_TABLE_II = """1402.39 1426.16 1447.27 1465.93 1482.34 1496.69 1509.13 1519.81 1528.86
1409.16 1432.63 1453.45 1471.86 1488.04 1502.19 1514.46 1524.98 1533.90
1415.84 1439.00 1459.54 1477.68 1493.64 1507.59 1519.68 1530.05 1538.82
1422.49 1445.34 1465.59 1483.48 1499.21 1512.95 1524.87 1535.08 1543.71
1429.14 1451.67 1471.64 1489.26 1504.76 1518.30 1530.04 1540.10 1548.58
1435.79 1458.01 1477.68 1495.05 1510.31 1523.65 1535.21 1545.11 1553.45
1442.45 1464.36 1483.74 1500.85 1515.88 1529.01 1540.40 1550.14 1558.32
1449.14 1470.73 1489.82 1506.66 1521.46 1534.39 1545.59 1555.18 1563.21
1455.85 1477.12 1495.93 1512.50 1527.07 1539.79 1550.81 1560.23 1568.12"""
# Chen and Millero (1977) Table IV: 35 per mil, rows P = 0, 100, ..., 1000 bars, columns t = 0, 5, ..., 40 deg C
CM_TABLE_IV = """1449.14 1470.73 1489.82 1506.66 1521.46 1534.39 1545.59 1555.18 1563.21
1465.54 1487.20 1506.34 1523.24 1538.12 1551.14 1562.45 1572.11 1580.17
1482.26 1503.87 1522.96 1539.84 1554.74 1567.82 1579.21 1588.96 1597.08
1499.27 1520.72 1539.69 1556.48 1571.34 1584.44 1595.89 1605.72 1613.92
1516.51 1537.74 1556.50 1573.15 1587.92 1600.99 1612.48 1622.39 1630.67
1533.97 1554.90 1573.41 1589.84 1604.48 1617.49 1628.97 1638.94 1647.30
1551.60 1572.20 1590.39 1606.57 1621.02 1633.93 1645.38 1655.37 1663.79
1569.37 1589.60 1607.45 1623.34 1637.56 1650.32 1661.69 1671.66 1680.11
1587.24 1607.09 1624.58 1640.14 1654.10 1666.66 1677.91 1687.82 1696.24
1605.18 1624.65 1641.76 1656.98 1670.64 1682.96 1694.03 1703.82 1712.15
1623.15 1642.26 1658.99 1673.85 1687.18 1699.22 1710.06 1719.66 1727.83"""


def _grid(text):
    return np.array([[float(v) for v in line.split()] for line in text.strip().splitlines()])


def test_wong_zhu_table_iii_every_value_to_the_printed_precision():
    """All 220 values of Wong and Zhu's Table III to half the last printed digit (0.0005 m/s)."""
    worst = 0.0
    for s, text in WZ_TABLE_III.items():
        want = _grid(text)
        p, t = np.meshgrid(P11, T5, indexing="ij")
        got = eb.chen_millero_sound_speed(t, s, p)
        worst = max(worst, float(np.max(np.abs(got - want))))
        np.testing.assert_allclose(got, want, atol=5e-4 + 1e-9, rtol=0, err_msg=f"S = {s}")
    assert worst <= 5e-4


def test_chen_millero_1977_tables_ii_and_iv_to_the_printed_precision():
    """The original IPTS-68 coefficients reproduce Chen and Millero's Tables II (81 values) and IV (99) to half the last
    printed digit (0.005 m/s), except ONE value of Table IV: 900 bars, 30 deg C, printed 1694.03, ours 1694.0351 (0.0051
    m/s; it rounds to 1694.04: a rounding of theirs at the boundary, or a printed coefficient one unit off: not settled).
    That value is held to 0.0055 m/s and the count of such values to one."""
    s, t = np.meshgrid(tuple(5.0 * i for i in range(9)), T9, indexing="ij")
    np.testing.assert_allclose(eb.chen_millero_sound_speed(t, s, 0.0, scale="ipts68"), _grid(CM_TABLE_II), atol=5e-3 + 1e-9, rtol=0)
    p, t = np.meshgrid(P11, T9, indexing="ij")
    d = np.abs(eb.chen_millero_sound_speed(t, 35.0, p, scale="ipts68") - _grid(CM_TABLE_IV))
    assert np.max(d) < 5.5e-3 and np.count_nonzero(d > 5e-3 + 1e-9) == 1 and d[9, 6] > 5e-3


def test_the_its90_refit_moves_the_speed_by_less_than_wong_and_zhus_bound():
    """Wong and Zhu (p. 1735): the ITS-90 change does not exceed 0.024 m/s over 0-40 PSU, 0-40 deg C, 0-1000 bars. Ours: the
    same temperature read on the two scales, t68 = 1.00024 t90 (the tree's conversion, environment_feeds), compared."""
    s, t, p = np.meshgrid(np.linspace(0, 40, 9), np.linspace(0, 40, 9), np.linspace(0, 1000, 11), indexing="ij")
    d = eb.chen_millero_sound_speed(t * 1.00024, s, p, scale="ipts68") - eb.chen_millero_sound_speed(t, s, p)
    assert np.max(np.abs(d)) < 0.024, np.max(np.abs(d))   # measured 0.0095 m/s
    # Their 0.024 m/s compares the two coefficient sets at the same number for t (Figs. 1-2: c_t68 - c_t90 from 0 down to
    # about -24e-3, read from figure): measured -0.0208 to 0 m/s (sonar-z25q follow-up; the same reading as Del Grosso's)
    same = eb.chen_millero_sound_speed(t, s, p, scale="ipts68") - eb.chen_millero_sound_speed(t, s, p)
    assert -0.024 < np.min(same) and np.max(same) <= 1e-12, (np.min(same), np.max(same))


def test_formula_choice_pressure_convention_and_range_warning():
    """`formula="chen_millero"` takes depth (m), converts by Saunders (1981) to sea pressure in dbar and to bars (/10):
    P = 0 at the surface is one atmosphere, as Wong and Zhu's figures label it. Outside 0-40 PSU, 0-40 deg C, 0-1000 bars a
    ChenMilleroRangeWarning; inside none. An unknown formula is still refused."""
    from gpusonar.environment_feeds import pressure_from_depth_dbar
    z = np.array([0.0, 500.0, 2000.0, 5000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = eb.sound_speed(np.full_like(z, 4.0), 35.0, z, formula="chen_millero", lat_deg=45.0)
    np.testing.assert_allclose(c, eb.chen_millero_sound_speed(4.0, 35.0, pressure_from_depth_dbar(z, 45.0) / 10.0), rtol=0, atol=1e-12)
    assert eb.sound_speed(10.0, 35.0, 0.0, formula="chen_millero") == eb.chen_millero_sound_speed(10.0, 35.0, 0.0) == pytest.approx(1489.832, abs=5e-4)
    prof = eb.from_temperature_salinity([0.0, 1000.0], [10.0, 4.0], [35.0, 34.8], "chen_millero_ipts68")["profile"]["speed_m_s"]
    assert prof[0] == pytest.approx(eb.chen_millero_sound_speed(10.0, 35.0, 0.0, scale="ipts68"), abs=1e-12)
    with pytest.warns(eb.ChenMilleroRangeWarning, match="temperature"):
        eb.chen_millero_sound_speed(-1.5, 35.0, 0.0)
    with pytest.warns(eb.ChenMilleroRangeWarning, match="pressure"):
        eb.sound_speed(2.0, 35.0, 10500.0, formula="chen_millero")
    with pytest.raises(ValueError, match="formula"):
        eb.sound_speed(10.0, formula="unesco")
    with pytest.raises(ValueError, match="scale"):
        eb.chen_millero_sound_speed(10.0, scale="its48")


def test_against_the_trees_other_equations_over_the_common_range():
    """Sanity bounds over 0-30 deg C, 33-37 PSU, 0-1000 m. Measured (ours): Chen-Millero minus TEOS-10 75-term -0.019 to
    +0.506 m/s, minus Del Grosso +0.004 to +1.144 m/s, minus Mackenzie -0.055 to +0.820 m/s, the largest at 30 deg C and
    1000 m in each case; minus Medwin within 0.50 m/s on 0-500 m. Expected: Chen-Millero above Del Grosso at pressure
    (Chen and Millero 1977, p. 1133, "systematically lower"; Wong and Zhu's Table V prints UN minus DG of 1.120 m/s at
    30 deg C, 100 bars, 35 PSU), Medwin within 1 m/s (J&R p. 121). Bounds: TEOS-10 0.55, Del Grosso -0.01 to 1.2,
    Mackenzie and Medwin 1 m/s."""
    from gpusonar.environment_feeds import seawater_sound_speed
    t, s, z = (a.ravel() for a in np.meshgrid(np.linspace(0, 30, 7), np.linspace(33, 37, 3), np.linspace(0, 1000, 6), indexing="ij"))
    cm = eb.sound_speed(t, s, z, formula="chen_millero")
    te = np.asarray(seawater_sound_speed(t, s, z, equation="teos10_poly"))
    dg = eb.sound_speed(t, s, z, formula="del_grosso")
    mk = np.array([acoustics.sound_speed(a, b, c) for a, b, c in zip(t, s, z)])
    assert np.max(np.abs(cm - te)) < 0.55, np.max(np.abs(cm - te))
    assert np.min(cm - dg) > -0.01 and np.max(cm - dg) < 1.2, (np.min(cm - dg), np.max(cm - dg))
    assert np.max(np.abs(cm - mk)) < 1.0, np.max(np.abs(cm - mk))
    near = z <= 500.0
    assert np.max(np.abs(cm[near] - eb.medwin_sound_speed(t, s, z)[near])) < 1.0
