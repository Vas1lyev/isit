"""Дискретная среда с пятью стаканами и табличный Q-learning."""
from functools import lru_cache
from itertools import product
import random
import json
from pathlib import Path

N, TOTAL, TARGET = 5, 10, 2
ACTIONS = [(i, mask) for i in range(N) for mask in range(1, 1 << N) if not (mask & (1 << i))]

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

def train(episodes=200000, seed=42):
    rng = random.Random(seed)
    states = [s for s in product(range(TOTAL + 1), repeat=N) if sum(s) == TOTAL and s != (TARGET,) * N]
    rng.shuffle(states)
    split = int(len(states) * .8)
    train_states, test_states = states[:split], states[split:]
    q = {}
    rewards = []
    for episode in range(episodes):
        s = rng.choice(train_states)
        epsilon = max(.05, 1 - episode / (episodes * .8))
        total_reward = 0
        while s != (TARGET,) * N:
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
    return q, rewards, train_states, test_states

def solve(state, q):
    s = tuple(state)
    if len(s) != N or any(not isinstance(x, int) or x < 0 for x in s) or sum(s) != TOTAL:
        raise ValueError('Нужно пять неотрицательных целых объёмов с суммой 10')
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

if __name__ == '__main__':
    q, rewards, train_states, test_states = train()
    print(json.dumps({'train': evaluate(train_states, q), 'test': evaluate(test_states, q), 'sample': str(solve((5, 3, 1, 1, 0), q)), 'first_reward': sum(rewards[:10000])/10000, 'last_reward': sum(rewards[-10000:])/10000}, ensure_ascii=False, indent=2))
