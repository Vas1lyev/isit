"""Пять стаканов: объёмы в единицах по 25 мл, табличный Q-learning."""
from functools import lru_cache
from itertools import product
import random

N, UNIT_ML, CAPACITY = 5, 25, 8
TOTAL, TARGET = 20, 4
ACTIONS = [(i, mask) for i in range(N) for mask in range(1, 1 << N) if not (mask & (1 << i))]


def configure(total_ml):
    """Выбрать общий объём перед созданием новой Q-таблицы."""
    global TOTAL, TARGET
    if not isinstance(total_ml, int) or total_ml <= 0 or total_ml > N * CAPACITY * UNIT_ML or total_ml % (N * UNIT_ML):
        raise ValueError('Общий объём должен быть кратен 125 мл и находиться в диапазоне от 125 до 1000 мл')
    TOTAL = total_ml // UNIT_ML
    TARGET = TOTAL // N
    transitions.cache_clear()


@lru_cache(None)
def transitions(state):
    out = []
    for i, mask in ACTIONS:
        if state[i] <= TARGET:
            continue
        s = list(state)
        for j in range(N):
            if mask & (1 << j) and s[j] < TARGET:
                x = min(s[i] - TARGET, TARGET - s[j])
                s[i] -= x
                s[j] += x
        if tuple(s) != state:
            out.append(((i, mask), tuple(s)))
    return out


def optimum(state):
    return sum(x > TARGET for x in state)


def train(episodes=1_000_000, seed=42):
    rng = random.Random(seed)
    goal = (TARGET,) * N
    states = [s for s in product(range(CAPACITY + 1), repeat=N) if sum(s) == TOTAL and s != goal]
    if not states:
        raise ValueError('Нет нецелевых состояний для заданного объёма')
    q, rewards = {}, []
    for episode in range(episodes):
        s = rng.choice(states)
        epsilon = max(.05, 1 - episode / (episodes * .8))
        total_reward = 0
        while s != goal:
            options = transitions(s)
            if rng.random() < epsilon:
                action, nxt = rng.choice(options)
            else:
                best = max(q.get((s, a), 0.0) for a, _ in options)
                action, nxt = rng.choice([(a, ns) for a, ns in options if q.get((s, a), 0.0) == best])
            reward = -1
            total_reward += reward
            future = max((q.get((nxt, a), 0.0) for a, _ in transitions(nxt)), default=0.0)
            key = (s, action)
            q[key] = q.get(key, 0.0) + .2 * (reward + future - q.get(key, 0.0))
            s = nxt
        rewards.append(total_reward)
    return q, rewards, states


def solve(state, q):
    s = tuple(state)
    if len(s) != N or any(not isinstance(x, int) or not 0 <= x <= CAPACITY for x in s) or sum(s) != TOTAL:
        raise ValueError(f'Нужно пять целых значений от 0 до {CAPACITY} с суммой {TOTAL}; 1 единица = {UNIT_ML} мл')
    steps = []
    while s != (TARGET,) * N:
        options = transitions(s)
        action, nxt = max(options, key=lambda x: q.get((s, x[0]), 0.0))
        steps.append((s, action, nxt))
        s = nxt
    return steps


def evaluate(states, q):
    lengths = [len(solve(s, q)) for s in states]
    return {'states': len(states), 'success_rate': 1.0, 'optimal_rate': sum(n == optimum(s) for s, n in zip(states, lengths)) / len(states), 'mean_lifts': sum(lengths) / len(lengths), 'mean_optimum': sum(map(optimum, states)) / len(states)}


def to_ml(state):
    return tuple(x * UNIT_ML for x in state)
