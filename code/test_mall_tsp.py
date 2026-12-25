"""Checks for mall_tsp.py. Run: python test_mall_tsp.py"""

import random
import unittest

import mall_tsp as mall
from experiment import random_mall, random_trip


class MallTest(unittest.TestCase):
    def test_whole_mall_is_metric(self):
        d = mall.distance_matrix(mall.build_mall(), list(mall.SHOPS))
        self.assertTrue(mall.is_metric(d))

    def test_non_metric_distances_are_detected(self):
        self.assertFalse(mall.is_metric([[0, 1, 9], [1, 0, 1], [9, 1, 0]]))

    def test_hand_checked_distances(self):
        d, _ = mall.shortest_paths(mall.build_mall(), mall.ENTRANCE)
        self.assertEqual(d["Skechers"], 109)       # same walkway: 122 - 13
        self.assertEqual(d["Watsons"], 127)        # 77 to escalator + 2 x 20 down + 10
        self.assertEqual(d["Samsung"], 157)        # 119 to escalator + 20 up + 18
        self.assertEqual(d["Sushi Zanmai"], 161)   # 119 to escalator + 2 x 20 down + 2

    def test_repeated_shops_become_one_stop(self):
        stops = mall.shops_for(["milk", "rice"], ["jaya grocer"])
        self.assertEqual(stops, [mall.ENTRANCE, "Jaya Grocer"])

    def test_wrong_shopping_lists_are_refused(self):
        for items, browse in (["jean"], []), ([], ["Mujii"]), ([], [mall.ENTRANCE]), ([], []):
            with self.assertRaises(ValueError):
                mall.shops_for(items, browse)


class AlgorithmTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(1)

    def test_brute_force_on_a_known_answer(self):
        # Stops around a square with sides of 10. The shortest tour is the outline, 40.
        corners = [(0, 0), (10, 10), (0, 10), (10, 0)]
        d = [[abs(a - x) + abs(b - y) for x, y in corners] for a, b in corners]
        self.assertEqual(mall.tour_length(d, mall.brute_force(d)), 40)

    def test_example_trip_matches_the_report(self):
        stops = mall.shops_for(mall.EXAMPLE_ITEMS, mall.EXAMPLE_BROWSE)
        d = mall.distance_matrix(mall.build_mall(), stops)
        self.assertEqual(mall.tree_length(mall.prim_mst(d)), 470)
        self.assertEqual(mall.tour_length(d, list(range(10))), 1073)
        self.assertEqual(mall.tour_length(d, mall.approx_tour(d)), 795)
        self.assertEqual(mall.tour_length(d, mall.brute_force(d)), 688)

    def test_guarantee_and_valid_tours(self):
        for n in range(1, 9):
            for make in [random_mall, random_trip] * 10:
                d = make(n, self.rng)
                approx, best = mall.approx_tour(d), mall.brute_force(d)
                tree = mall.tree_length(mall.prim_mst(d))
                for tour in (approx, best):
                    self.assertEqual(tour[0], 0)
                    self.assertEqual(sorted(tour), list(range(n)))
                self.assertLessEqual(tree, mall.tour_length(d, best))
                self.assertLessEqual(mall.tour_length(d, best), mall.tour_length(d, approx))
                self.assertLessEqual(mall.tour_length(d, approx), 2 * tree)


if __name__ == "__main__":
    unittest.main()
