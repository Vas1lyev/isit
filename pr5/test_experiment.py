import unittest
from collections import deque
from itertools import product
from experiment import TARGET, TOTAL, N, optimum, solve, train, transitions

class EnvironmentTests(unittest.TestCase):
    def test_all_states_against_breadth_first_search(self):
        goal = (TARGET,) * N
        states = [s for s in product(range(TOTAL + 1), repeat=N) if sum(s) == TOTAL]
        for start in states:
            queue = deque([(start, 0)])
            seen = {start}
            while queue:
                state, distance = queue.popleft()
                if state == goal:
                    break
                for _, nxt in transitions(state):
                    self.assertEqual(sum(nxt), TOTAL)
                    self.assertTrue(all(x >= 0 for x in nxt))
                    self.assertLess(sum(abs(x - TARGET) for x in nxt), sum(abs(x - TARGET) for x in state))
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt, distance + 1))
            self.assertEqual(distance, optimum(start), start)

    def test_example_and_validation(self):
        q, _, _, _ = train(episodes=2000)
        state = (5, 3, 1, 1, 0)
        steps = solve(state, q)
        self.assertEqual(steps[-1][2], (2, 2, 2, 2, 2))
        self.assertGreaterEqual(len(steps), optimum(state))
        for invalid in [(1, 2), (1, 1, 1, 1, 1), (11, -1, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                solve(invalid, q)

if __name__ == '__main__':
    unittest.main()
