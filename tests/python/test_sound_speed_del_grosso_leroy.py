"""Del Grosso (1974) read in the original, and Leroy, Robinson and Goldsmith (2008) as an opt-in formula (sonar-z25q).

Typed again here from the owner's copies (never committed):
- V. A. Del Grosso, "New equation for the speed of sound in natural waters (with comparisons to other equations)",
  J. Acoust. Soc. Am. 56 (4), 1084-1091 (1974): the 19 NRL II coefficients, p. 1084. The paper prints no values of the
  equation itself (its Tables I-VII are differences from eight other equations), so its check values come from Wong and
  Zhu (1995) Table IV (NRL II on ITS-90, p. 1735) and from the C0 columns of Leroy et al. (2008) Tables II-IV.
- C. C. Leroy, S. P. Robinson and M. J. Goldsmith, "A new equation for the accurate calculation of sound speed in all
  oceans", J. Acoust. Soc. Am. 124 (5), 2774-2782 (2008): eq. (2), p. 2779; Tables II-V, pp. 2780-2781.
Reading notes: docs/references/sound_speed_del_grosso_1974_leroy_2008.md."""

import warnings

import numpy as np
import pytest

from gpusonar import acoustics
from gpusonar import envbuild as eb

# Del Grosso (1974) p. 1084, as printed (mantissa x 10^exponent): name -> (coefficient, powers of T, S, P)
NRL_II = (
    (1402.392, 0, 0, 0), (0.501109398873e1, 1, 0, 0), (-0.550946843172e-1, 2, 0, 0), (0.221535969240e-3, 3, 0, 0),
    (0.132952290781e1, 0, 1, 0), (0.128955756844e-3, 0, 2, 0),
    (0.156059257041e0, 0, 0, 1), (0.244998688441e-4, 0, 0, 2), (-0.883392332513e-8, 0, 0, 3),
    (-0.127562783426e-1, 1, 1, 0), (0.635191613389e-2, 1, 0, 1), (0.265484716608e-7, 2, 0, 2), (-0.159349479045e-5, 1, 0, 2),
    (0.522116437235e-9, 1, 0, 3), (-0.438031096213e-6, 3, 0, 1), (-0.161674495909e-8, 0, 2, 2), (0.968403156410e-4, 2, 1, 0),
    (0.485639620015e-5, 1, 2, 1), (-0.340597039004e-3, 1, 1, 1),
)
# Wong and Zhu (1995) Table IV at S = 35 and 25: rows P = 0, 100, ..., 1000 BARS, columns t90 = 0, 10, 20, 30, 40 deg C
WZ_TABLE_IV = {
    25.0: """1435.711 1477.596 1510.271 1535.068 1553.314
1451.859 1494.457 1527.632 1552.446 1569.962
1468.440 1511.507 1545.049 1569.859 1586.732
1485.397 1528.723 1562.533 1587.351 1603.703
1502.674 1546.083 1580.094 1604.964 1620.950
1520.214 1563.563 1597.743 1622.742 1638.550
1537.962 1581.141 1615.490 1640.729 1656.580
1555.861 1598.793 1633.344 1658.968 1675.116
1573.856 1616.496 1651.317 1677.502 1694.236
1591.889 1634.228 1669.418 1696.376 1714.016
1609.905 1651.965 1687.658 1715.632 1734.533""",
    30.0: """1442.394 1483.689 1515.872 1540.273 1558.221
1458.538 1500.171 1532.478 1556.522 1573.364
1475.105 1516.832 1549.132 1572.797 1588.622
1492.038 1533.651 1565.843 1589.141 1604.070
1509.283 1550.603 1582.623 1605.597 1619.785
1526.782 1567.667 1599.480 1622.209 1635.844
1544.479 1584.819 1616.426 1639.021 1652.324
1562.318 1602.036 1633.471 1656.075 1669.301
1580.243 1619.295 1650.625 1673.416 1686.853
1598.198 1636.574 1667.898 1691.086 1705.055
1616.126 1653.848 1685.301 1709.130 1723.984""",
    35.0: """1449.083 1489.789 1521.480 1545.484 1563.133
1465.222 1506.138 1537.826 1561.347 1577.763
1481.772 1522.656 1554.209 1577.224 1592.495
1498.679 1539.320 1570.639 1593.159 1607.407
1515.885 1556.107 1587.125 1609.196 1622.576
1533.335 1572.995 1603.679 1625.377 1638.077
1550.972 1589.959 1620.311 1641.747 1653.989
1568.740 1606.978 1637.031 1658.349 1670.386
1586.583 1624.028 1653.848 1675.226 1687.347
1604.445 1641.087 1670.774 1692.422 1704.948
1622.269 1658.131 1687.819 1709.981 1723.265""",
    40.0: """1455.779 1495.896 1527.094 1550.703 1568.053
1471.911 1512.359 1543.675 1566.920 1583.158
1488.443 1528.978 1560.280 1583.140 1598.353
1505.318 1545.731 1576.919 1599.405 1613.716
1522.480 1562.595 1593.602 1615.759 1629.322
1539.873 1579.546 1610.341 1632.246 1645.249
1557.441 1596.562 1627.144 1648.908 1661.573
1575.127 1613.620 1644.023 1665.789 1678.371
1592.875 1630.696 1660.987 1682.933 1695.720
1610.630 1647.767 1678.047 1700.384 1713.695
1628.334 1664.812 1695.212 1718.184 1732.375""",
}
# Leroy et al. (2008) Tables II-V: (latitude, S, T, [(Z m, P MPa, C1 eq. (2), C0 NRL II on ITS-90 or None)])
L = None
LEROY_ROWS = [
    (0.0, 35.0, 2.0, list(zip(range(0, 13000, 1000), (0.00, 10.06, 20.19, 30.35, 40.57, 50.83, 61.14, 71.49, 81.89, 92.33, 102.81, 113.34, 123.90),
                              (1457.985, 1474.279, 1491.027, 1508.175, 1525.667, 1543.449, 1561.464, 1579.659, 1597.976, 1616.363, 1634.762, 1653.120, 1671.380),
                              (1458.010, 1474.300, 1491.044, 1508.181, 1525.661, 1543.434, 1561.447, 1579.646, 1597.976, 1616.381, 1634.802, 1653.181, 1671.456)))),
    (30.0, 35.0, 2.0, list(zip(range(0, 12000, 1000), (0.00, 10.08, 20.21, 30.40, 40.63, 50.90, 61.22, 71.59, 82.00, 92.45, 102.95, 113.49),
                               (1457.985, 1474.315, 1491.099, 1508.283, 1525.811, 1543.629, 1561.680, 1579.911, 1598.265, 1616.687, 1635.122, 1653.516),
                               (1458.010, 1474.322, 1491.089, 1508.250, 1525.755, 1543.553, 1561.591, 1579.815, 1598.171, 1616.601, 1635.046, 1653.448)))),
    (60.0, 35.0, 2.0, list(zip(range(0, 9000, 1000), (0.00, 10.10, 20.27, 30.48, 40.73, 51.04, 61.39, 71.78, 82.22),
                               (1457.985, 1474.351, 1491.171, 1508.391, 1525.955, 1543.809, 1561.896, 1580.162, 1598.553),
                               (1458.010, 1474.365, 1491.179, 1508.387, 1525.942, 1543.790, 1561.879, 1580.154, 1598.560)))),
    (35.0, 38.7, 13.6, list(zip(range(0, 6000, 500), (0.00, 5.05, 10.10, 15.17, 20.25, 25.35, 30.45, 35.56, 40.69, 45.82, 50.97, 56.13),
                                (1506.586, 1514.746, 1523.018, 1531.387, 1539.838, 1548.356, 1556.926, 1565.532, 1574.160, 1582.794, 1591.418, 1600.019),
                                (1506.546, 1514.844, 1523.189, 1531.578, 1540.010, 1548.483, 1556.996, 1565.548, 1574.137, 1582.761, 1591.420, 1600.110)))),
    (9.0, 34.5, 10.3, list(zip(range(0, 6500, 500), (0.00, 5.02, 10.05, 15.10, 20.16, 25.24, 30.32, 35.42, 40.52, 45.64, 50.77, 55.90, 61.05),
                               (1490.291, 1498.393, 1506.611, 1514.930, 1523.338, 1531.823, 1540.370, 1548.969, 1557.605, 1566.266, 1574.940, 1583.613, 1592.272),
                               (1490.256, 1498.441, 1506.702, 1515.024, 1523.405, 1531.841, 1540.330, 1548.869, 1557.455, 1566.086, 1574.757, 1583.466, 1592.211)))),
    (20.0, 40.5, 21.5, list(zip(range(0, 4000, 500), (0.00, 5.04, 10.09, 15.15, 20.22, 25.31, 30.40, 35.51),
                                (1531.724, 1539.928, 1548.239, 1556.636, 1565.098, 1573.604, 1582.134, 1590.667),
                                (1531.641, 1540.011, 1548.402, 1556.817, 1565.257, 1573.723, 1582.219, 1590.745)))),
    (80.0, 35.0, -1.0, list(zip((0, 1000, 2000, 3000, 4000, 5000, 5500), (0.00, 10.13, 20.31, 30.54, 40.82, 51.14, 56.32),
                                (1444.429, 1460.820, 1477.684, 1494.981, 1512.674, 1530.724, 1539.872),
                                (1444.466, 1460.797, 1477.663, 1495.007, 1512.768, 1530.885, 1540.057)))),
    # Table V (low salinity): C0 there is the merged Belogol'skii-UNESCO equation, not in the tree
    (43.0, 22.0, 8.8, list(zip(range(0, 3000, 500), (0.0,) * 6, (1469.457, 1477.487, 1485.632, 1493.881, 1502.223, 1510.645), (L,) * 6))),
    (58.0, 12.0, 4.0, list(zip((0, 250, 500), (0.0,) * 3, (1437.029, 1440.993, 1444.988), (L,) * 3))),
    (58.0, 13.0, 5.0, list(zip((0, 250, 500), (0.0,) * 3, (1442.685, 1446.653, 1450.652), (L,) * 3))),
    (58.0, 14.0, 6.0, list(zip((0, 250, 500), (0.0,) * 3, (1448.218, 1452.190, 1456.193), (L,) * 3))),
]
# Leroy et al. Table III (latitude 30): (S, T, Z, C1, C0, decimals of C0)
LEROY_TABLE_III = (
    [(34.7, t, 7808.13, c1, c0, 3) for t, c1, c0 in zip((1.0, 1.5, 2.0, 2.5, 3.0), (1590.335, 1592.335, 1594.311, 1596.262, 1598.190),
                                                          (1590.272, 1592.281, 1594.272, 1596.246, 1598.202))]
    + [(s, 2.0, 7808.13, c1, c0, 2) for s, c1, c0 in zip((33.5, 34.0, 34.5, 35.0, 35.5), (1592.610, 1593.318, 1594.027, 1594.736, 1595.445),
                                                          (1592.80, 1593.41, 1594.03, 1594.64, 1595.26))]
    + [(35.0, t, 497.12, c1, c0, 3) for t, c1, c0 in zip(range(-2, 22, 2), (1447.762, 1457.107, 1466.043, 1474.579, 1482.725, 1490.492, 1497.890,
                                                                             1504.929, 1511.618, 1517.969, 1523.990, 1529.692),
                                                          (1447.727, 1457.097, 1466.055, 1474.608, 1482.767, 1490.542, 1497.941, 1504.975,
                                                           1511.654, 1517.986, 1523.981, 1529.649))]
    + [(s, 8.0, 497.12, c1, c0, 3) for s, c1, c0 in zip((33.0, 34.0, 35.0, 36.0, 37.0), (1488.004, 1489.248, 1490.492, 1491.737, 1492.981),
                                                         (1488.066, 1489.302, 1490.542, 1491.786, 1493.034))]
)
LEROY_TABLE_III_P_MPA = {7808.13: 80.0, 497.12: 5.0}
MPA_TO_KG_CM2 = 1.0e6 / 98066.5          # 1 kgf/cm^2 = 98.0665 kPa (definition)


OFF_BY_ROUNDING = 4          # measured: 4 of 116 printed values one unit off in the last digit


def _grid(text):
    return np.array([[float(v) for v in line.split()] for line in text.strip().splitlines()])


def _nrl_ii(t, s, p):
    return sum(c * t**i * s**j * p**k for c, i, j, k in NRL_II)


def test_our_19_coefficients_are_del_grossos():
    """envbuild.del_grosso_sound_speed (typed from J&R (B.5), D-382) against the polynomial typed here from Del Grosso
    (1974) p. 1084: every coefficient equal (the two agree to 1e-9 m/s over 0-35 deg C, 0-43 ppt, 0-1000 kg/cm^2, the
    rounding of 1e3-size sums; a coefficient off by one unit in its 12th digit would move it by more)."""
    t, s, p = np.meshgrid(np.linspace(0, 35, 8), np.linspace(0, 43, 7), np.linspace(0, 1000, 11), indexing="ij")
    assert np.max(np.abs(eb.del_grosso_sound_speed(t, s, p) - _nrl_ii(t, s, p))) < 1e-9


def test_wong_zhu_table_iv_del_grosso_on_its90():
    """del_grosso_its90_sound_speed (Wong and Zhu Table II) reproduces their Table IV, 220 values, with P printed in bars
    and converted by 1 bar = 1.019716 kg/cm^2 (their p. 1732): worst 0.00051 m/s (half the last digit is 0.0005: the
    conversion factor's own 7 digits, ours). Taken as kg/cm^2 unconverted it misses by 3.6 m/s at 1000: the unit matters."""
    worst = 0.0
    for s, text in WZ_TABLE_IV.items():
        p, t = np.meshgrid(np.arange(11) * 100.0, (0.0, 10.0, 20.0, 30.0, 40.0), indexing="ij")
        d = np.abs(eb.del_grosso_its90_sound_speed(t, s, p * eb.KG_CM2_PER_BAR) - _grid(text))
        worst = max(worst, float(np.max(d)))
        assert np.max(np.abs(eb.del_grosso_its90_sound_speed(t, s, p) - _grid(text))) > 3.0
    assert worst < 6e-4, worst


def test_the_original_and_its90_del_grosso_differ_by_less_than_wong_and_zhus_bound():
    """Wong and Zhu p. 1735: the computed speed changes by at most 0.017 m/s over 30-40 PSU, 0-30 deg C, 0-1000 bars when
    the t90 coefficients replace the t68 ones at the same number for t (their Figs. 3-4: c_t68 - c_t90 from 0 down to
    about -16e-3 m/s, read from figure). Measured: -0.0160 to -0.0001 m/s. With the temperature itself converted
    (t68 = 1.00024 t90, the tree's) the two agree within 0.0009 m/s (ours): the re-fit is a change of scale only."""
    t, s, p = np.meshgrid(np.linspace(0, 30, 31), np.linspace(30, 40, 11), np.linspace(0, 1000, 11), indexing="ij")
    pk = p * eb.KG_CM2_PER_BAR
    d = eb.del_grosso_sound_speed(t, s, pk) - eb.del_grosso_its90_sound_speed(t, s, pk)
    assert -0.017 < np.min(d) and np.max(d) <= 0.0, (np.min(d), np.max(d))
    assert np.max(np.abs(eb.del_grosso_sound_speed(t * 1.00024, s, pk) - eb.del_grosso_its90_sound_speed(t, s, pk))) < 0.0015


def test_leroys_nrl_ii_column_is_ours_on_its90():
    """Leroy et al. Tables II-IV print C0, NRL II on ITS-90 (Wong and Zhu), against P in MPa at 0.01 MPa (gauge: P = 0 at
    Z = 0). del_grosso_its90_sound_speed at P x 10.19716 kg/cm^2 per MPa: within 0.02 m/s (0.005 MPa of rounding is
    0.009 m/s at most, ours; measured in the report). Confirms the gauge convention from a second source."""
    worst = 0.0
    for lat, s, t, rows in LEROY_ROWS:
        for z, p_mpa, _, c0 in rows:
            if c0 is None:
                continue
            got = eb.del_grosso_its90_sound_speed(t, s, p_mpa * MPA_TO_KG_CM2)
            worst = max(worst, abs(got - c0))
    for s, t, z, _, c0, dec in LEROY_TABLE_III:
        worst = max(worst, abs(eb.del_grosso_its90_sound_speed(t, s, LEROY_TABLE_III_P_MPA[z] * MPA_TO_KG_CM2) - c0) - (0.005 if dec == 2 else 0.0))
    assert worst < 0.02, worst


def test_leroy_2008_reproduces_its_tables():
    """Eq. (2) against every C1 value of Tables II-V (116 values, 3 decimals). Most agree to half the last digit; a few
    are one unit off in the last digit by rounding (e.g. 1580.16256 printed 1580.162; worst 0.00058 m/s: their arithmetic
    is not stated, ours is double precision). Held to 0.0006 m/s, and the count beyond 0.0005 to what was measured."""
    worst = 0.0
    for lat, s, t, rows in LEROY_ROWS:
        for z, _, c1, _ in rows:
            worst = max(worst, abs(eb.leroy_2008_sound_speed(t, s, float(z), lat) - c1))
    off = 0
    for lat, s, t, rows in LEROY_ROWS:
        off += sum(abs(eb.leroy_2008_sound_speed(t, s, float(z), lat) - c1) > 5e-4 + 1e-9 for z, _, c1, _ in rows)
    for s, t, z, c1, _, _ in LEROY_TABLE_III:
        d = abs(eb.leroy_2008_sound_speed(t, s, z, 30.0) - c1)
        worst, off = max(worst, d), off + (d > 5e-4 + 1e-9)
    assert worst < 6e-4 and off <= OFF_BY_ROUNDING, (worst, off)


def test_leroy_2008_stays_within_its_stated_accuracy_of_nrl_ii():
    """Leroy et al. (p. 2781): eq. (2) within +-0.2 m/s of NRL II (S > 30) wherever sea water exists. C1 - C0 as printed
    reaches -0.193 and 0.183 m/s; ours (eq. (2) minus del_grosso_its90 at the printed pressure) must stay within 0.21."""
    for lat, s, t, rows in LEROY_ROWS:
        for z, p_mpa, _, c0 in rows:
            if c0 is not None:
                d = eb.leroy_2008_sound_speed(t, s, float(z), lat) - eb.del_grosso_its90_sound_speed(t, s, p_mpa * MPA_TO_KG_CM2)
                assert abs(d) < 0.21, (lat, s, t, z, d)


def test_formula_choice_latitude_and_range():
    z = np.array([0.0, 1000.0, 4000.0])
    for lat in (0.0, 30.0, 75.0):
        np.testing.assert_allclose(eb.sound_speed(2.0, 35.0, z, formula="leroy_2008", lat_deg=lat),
                                   eb.leroy_2008_sound_speed(2.0, 35.0, z, lat), rtol=0, atol=0)
    # latitude enters through 1.2e-6 Z (Phi - 45) only: 0 at the surface, 0.072 m/s per 60 deg at 1000 m
    assert eb.sound_speed(2.0, 35.0, 0.0, formula="leroy_2008", lat_deg=0.0) == eb.sound_speed(2.0, 35.0, 0.0, formula="leroy_2008", lat_deg=60.0)
    assert eb.sound_speed(2.0, 35.0, 1000.0, formula="leroy_2008", lat_deg=60.0) - eb.sound_speed(2.0, 35.0, 1000.0, formula="leroy_2008", lat_deg=0.0) == pytest.approx(0.072, abs=1e-9)
    assert eb.from_temperature_salinity([0.0, 500.0], [10.0, 8.0], [35.0, 35.0], "leroy_2008")["profile"]["speed_m_s"][1] == pytest.approx(
        eb.leroy_2008_sound_speed(8.0, 35.0, 500.0, 30.0), abs=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eb.leroy_2008_sound_speed(20.0, 35.0, 3000.0, 10.0)
    for bad in ((20.0, 45.0, 0.0), (36.5, 35.0, 0.0), (2.0, 35.0, 12500.0), (-3.0, 35.0, 0.0)):
        with pytest.warns(eb.Leroy2008RangeWarning):
            eb.leroy_2008_sound_speed(*bad, 30.0)


def test_leroy_2008_against_the_trees_other_equations():
    """Over 0-30 deg C, 33-37 PSU, 0-1000 m at latitude 30 (every equation inside its range). Expected: within the
    stated +-0.2 m/s of NRL II, plus the depth-pressure conversion (ours: Saunders 1981 here, Leroy-Parthiot there) and
    Del Grosso's own t68/t90 (< 0.017): bound 0.25 m/s; Chen-Millero lies above NRL II at pressure (Wong and Zhu Table
    V), TEOS-10 and Mackenzie are other fits. Measured (eq. (2) minus each): Del Grosso (gauge, the default) -0.159 to
    +0.674 m/s, the largest at 30 deg C and 1000 m, i.e. 0.47 m/s beyond the stated 0.2 there (Leroy et al. guarantee
    0.2 m/s only where sea water exists: 30 deg C at 1000 m does not); Chen-Millero -0.511 to +0.100; TEOS-10 -0.143 to
    +0.262; Mackenzie -0.117 to +0.390. Bounds: Del Grosso 0.25 m/s on 0-20 deg C (where such water exists) and 0.7 m/s
    on the whole grid; Chen-Millero 0.6; TEOS-10 and Mackenzie 0.45 (ours)."""
    from gpusonar.environment_feeds import seawater_sound_speed
    t, s, z = (a.ravel() for a in np.meshgrid(np.linspace(0, 30, 7), np.linspace(33, 37, 3), np.linspace(0, 1000, 6), indexing="ij"))
    le = eb.sound_speed(t, s, z, formula="leroy_2008", lat_deg=30.0)
    dg = eb.sound_speed(t, s, z, formula="del_grosso", lat_deg=30.0)
    cm = eb.sound_speed(t, s, z, formula="chen_millero", lat_deg=30.0)
    te = np.asarray(seawater_sound_speed(t, s, z, lat_deg=30.0, equation="teos10_poly"))
    mk = np.array([acoustics.sound_speed(a, b, c) for a, b, c in zip(t, s, z)])
    assert np.max(np.abs(le - dg)) < 0.7 and np.max(np.abs((le - dg)[t <= 20.0])) < 0.25, (np.max(np.abs(le - dg)), np.max(np.abs((le - dg)[t <= 20.0])))
    assert np.max(np.abs(le - cm)) < 0.6, np.max(np.abs(le - cm))
    assert np.max(np.abs(le - te)) < 0.45, np.max(np.abs(le - te))
    assert np.max(np.abs(le - mk)) < 0.45, np.max(np.abs(le - mk))
