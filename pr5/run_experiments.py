"""Повторить все три прогона и сохранить данные кривых и показатели."""
import json
from pathlib import Path
import experiment as e

results = []
for total in (250, 500, 750):
    e.configure(total)
    q, rewards, states = e.train(episodes=3_000_000 if total == 500 else 1_000_000, seed=42)
    block = 10_000
    means = [sum(rewards[i:i + block]) / block for i in range(0, len(rewards), block)]
    m = e.evaluate(states, q)
    m.update({'total_ml': total, 'target_ml': total // 5, 'capacity_ml': 200,
              'step_ml': 25, 'episodes': len(rewards), 'seed': 42,
              'block_size': block, 'reward_blocks': means})
    if total == 500:
        steps = e.solve((8, 6, 4, 2, 0), q)
        m['example'] = [{'before': e.to_ml(before), 'donor': action[0] + 1,
                         'after': e.to_ml(after)} for before, action, after in steps]
    results.append(m)
    print(json.dumps({k: v for k, v in m.items() if k != 'reward_blocks'}, ensure_ascii=False), flush=True)
    Path('results').mkdir(exist_ok=True)
    Path('results/runs.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
