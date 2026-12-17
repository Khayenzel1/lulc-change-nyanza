"""Offline tests for sample migration, accuracy and change maths. Run: python -m unittest -v"""

import unittest

import numpy as np

from lulc import accuracy as acc
from lulc import plots

B = acc.BANDS


def row(v):
    return {k: v for k in B}


class Migration(unittest.TestCase):
    def test_keeps_least_changed_share_per_class(self):
        points = [(0, 0, 1)] * 5 + [(0, 0, 2)] * 5
        ref = [row(0.1)] * 10
        year = [row(0.1 + d) for d in (0, 0.01, 0.02, 0.3, 0.4)] * 2
        kept = acc.migrate(points, year, ref, keep=0.6)
        self.assertEqual(len(kept), 6)
        for r in kept:
            self.assertLess(r['blue'], 0.2)

    def test_skips_masked_points(self):
        kept = acc.migrate([(0, 0, 1), (0, 0, 1)], [None, row(0.1)], [row(0.1), row(0.1)], keep=1.0)
        self.assertEqual(len(kept), 1)

    def test_split_is_stratified(self):
        rows = [{'class': c} for c in (1, 2) for _ in range(10)]
        train, test = acc.split(rows, test_share=0.3)
        self.assertEqual(len(test), 6)
        self.assertEqual(sum(r['class'] == 1 for r in test), 3)


class Allocation(unittest.TestCase):
    def test_rare_classes_get_fewer_samples(self):
        train = [{'class': c} for c in (1, 2) for _ in range(100)]
        out = acc.allocate(train, {1: 0.96, 2: 0.04}, exponent=0.5, minimum=5)
        self.assertEqual(sum(r['class'] == 1 for r in out), 100)
        self.assertEqual(sum(r['class'] == 2 for r in out), 20)   # sqrt(0.04 / 0.96) ~ 0.204

    def test_weighted_overall(self):
        self.assertAlmostEqual(acc.weighted_overall([1.0, 0.5], {1: 0.75, 2: 0.25}, [1, 2]), 0.875)


class Accuracy(unittest.TestCase):
    def test_error_matrix_and_stats(self):
        m = acc.error_matrix([1, 1, 2, 2], [1, 2, 2, 2], [1, 2])
        np.testing.assert_array_equal(m, [[1, 1], [0, 2]])
        s = acc.accuracy_stats(m)
        self.assertAlmostEqual(s['overall'], 0.75)
        self.assertAlmostEqual(s['kappa'], 0.5)
        np.testing.assert_allclose(s['producers'], [0.5, 1.0])
        np.testing.assert_allclose(s['users'], [1.0, 2 / 3])

    def test_perfect_agreement(self):
        s = acc.accuracy_stats(np.diag([5, 5, 5]))
        self.assertEqual(s['overall'], 1.0)
        self.assertEqual(s['kappa'], 1.0)


class Areas(unittest.TestCase):
    def test_cell_area_at_equator(self):
        a = acc.cell_area_km2((1, 1), bounds=(0, -0.0005, 0.001, 0.0005), res=0.001)
        self.assertAlmostEqual(a[0, 0], 0.001 * 110.574 * 0.001 * 111.320, places=6)

    def test_transition_matrix_sums_to_area(self):
        a = np.array([[1, 1, 3, 0]], dtype='uint8')
        b = np.array([[1, 3, 3, 4]], dtype='uint8')
        area = np.ones((1, 4))
        t = acc.transition_matrix(a, b, area)
        self.assertEqual(t.sum(), 3)          # the cell with no data in `a` is ignored
        self.assertEqual(t[0, 2], 1)          # tree -> cropland
        self.assertEqual(t[2, 2], 1)

    def test_majority_filter_removes_speckle(self):
        m = np.full((5, 5), 3, dtype='uint8')
        m[2, 2] = 4
        out = acc.majority_filter(m)
        self.assertEqual(out[2, 2], 3)


class ChangeCategories(unittest.TestCase):
    def test_categories(self):
        a = np.array([[1, 2, 3, 1, 6, 2, 0]], dtype='uint8')
        b = np.array([[3, 3, 4, 1, 2, 1, 3]], dtype='uint8')
        cat = plots.change_categories(a, b)
        names = [plots.CHANGE_CATS[c][0] if c >= 0 else None for c in cat[0]]
        self.assertEqual(names, ['Tree cover to cropland', 'Grass/shrub to cropland', 'Became built-up',
                                 'No change', 'Wetland loss', 'Tree cover gain', None])


if __name__ == '__main__':
    unittest.main()
