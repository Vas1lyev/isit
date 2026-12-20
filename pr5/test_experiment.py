import unittest
from collections import deque
from itertools import product
import experiment as e

class EnvironmentTests(unittest.TestCase):
    def test_all_states_against_breadth_first_search(self):
        for total in (250, 500, 750):
            e.configure(total)
            goal = (e.TARGET,) * e.N
            states = [s for s in product(range(e.CAPACITY + 1), repeat=e.N) if sum(s) == e.TOTAL]
            for start in states:
                queue = deque([(start, 0)])
                seen = {start}
                while queue:
                    state, distance = queue.popleft()
                    if state == goal:
                        break
                    for _, nxt in e.transitions(state):
                        self.assertEqual(sum(nxt), e.TOTAL)
                        self.assertTrue(all(0 <= x <= e.CAPACITY for x in nxt))
                        self.assertLess(sum(abs(x-e.TARGET) for x in nxt), sum(abs(x-e.TARGET) for x in state))
                        if nxt not in seen:
                            seen.add(nxt)
                            queue.append((nxt, distance + 1))
                self.assertEqual(distance, e.optimum(start), (total, start))

    def test_example_and_validation(self):
        e.configure(500)
        q, _, _ = e.train(episodes=2000)
        steps = e.solve((8, 6, 4, 2, 0), q)
        self.assertEqual(steps[-1][2], (4, 4, 4, 4, 4))
        for invalid in [(8, 8, 8, 0, 0), (9, 6, 5, 0, 0), (1, 2)]:
            with self.assertRaises(ValueError):
                e.solve(invalid, q)
        with self.assertRaises(ValueError):
            e.configure(510)

if __name__ == '__main__':
    unittest.main()
