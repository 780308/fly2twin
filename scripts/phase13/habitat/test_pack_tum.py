"""Regression checks for the SH and anisotropic Gaussian basis conversion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from .compare import HABITAT_FROM_WORLD
from .pack_tum import basis, convert_splats


class GaussianBasisTest(unittest.TestCase):
    def test_preserves_point_orientation_and_directional_color(self):
        fields = ["x", "y", "z", "nx", "ny", "nz", "opacity"]
        for name, count in (("f_dc", 3), ("f_rest", 45), ("scale", 3), ("rot", 4)):
            fields.extend(f"{name}_{i}" for i in range(count))
        vertex = np.zeros(1, dtype=[(name, "<f4") for name in fields])
        for name, value in zip(("x", "y", "z"), (1.25, -2, 0.5)):
            vertex[name] = value
        for name, value in zip(("nx", "ny", "nz"), (0.5, -1, 0.25)):
            vertex[name] = value
        length = [1.3, -.2, .3, -.4]
        for i, value in enumerate(length):
            vertex[f"rot_{i}"] = value
        for i, value in enumerate((-.3, -1.2, -2.2)):
            vertex[f"scale_{i}"] = value
        vertex["opacity"] = -0.42
        for i in range(3):
            vertex[f"f_dc_{i}"] = i / 8
        for i in range(45):
            vertex[f"f_rest_{i}"] = (i - 22) / 17.0
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old.ply", Path(folder) / "new.gs.ply"
            original = PlyData([PlyElement.describe(vertex, "vertex")])
            original.write(old)
            self.assertEqual(convert_splats(old, new), 1)
            np.testing.assert_array_equal(PlyData.read(old)["vertex"].data, vertex)
            finished = PlyData.read(new)["vertex"].data

        np.testing.assert_array_equal([finished[name][0] for name in "xyz"], [1.25, 0.5, 2])
        np.testing.assert_array_equal([finished[name][0] for name in ("nx", "ny", "nz")], [0.5, 0.25, 1.0])
        after = Rotation.from_quat([finished[f"rot_{i}"][0] for i in range(4)], scalar_first=True)
        before = Rotation.from_quat(length, scalar_first=True)
        np.testing.assert_allclose(after.as_matrix(), HABITAT_FROM_WORLD @ before.as_matrix(), atol=1e-7)
        for key in ("opacity", *(f"scale_{i}" for i in range(3)), *(f"f_dc_{i}" for i in range(3))):
            np.testing.assert_array_equal(vertex[key], finished[key])

        direction = np.array([[2, 1, -2]]) / 3
        for channel in range(3):
            offset = 15 * channel
            for degree in (1, 2, 3):
                names = [f"f_rest_{offset + i}" for i in range(2 * degree + 1)]
                expected = basis(degree, direction @ HABITAT_FROM_WORLD) @ [vertex[n][0] for n in names]
                actual = basis(degree, direction) @ [finished[n][0] for n in names]
                np.testing.assert_allclose(actual, expected, atol=1e-7)
                offset += len(names)


if __name__ == "__main__":
    unittest.main()
