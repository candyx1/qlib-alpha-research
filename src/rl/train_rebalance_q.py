from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.ops import add_forward_label
from src.rl.rebalance_env import RebalanceEnv
from src.simulate_history import factor_score
from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="outputs/rl")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    return parser.parse_args()


def choose_action(q_table, state, n_actions: int, epsilon: float) -> int:
    if np.random.rand() < epsilon:
        return int(np.random.randint(n_actions))
    values = q_table[state]
    return int(np.argmax(values))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rl_cfg = config["rl"]
    sim_cfg = config["simulation"]
    output_dir = ensure_dir(resolve_path(args.output_dir))

    start = args.start or sim_cfg["sim_start"]
    end = args.end or sim_cfg["sim_end"]
    panel = load_panel(config["data"].get("root", "data"), start=start, end=end)
    panel = add_forward_label(panel, int(config["features"]["label_horizon"]))
    panel["raw_close"] = panel["close"]
    if args.scores:
        scores = pd.read_csv(resolve_path(args.scores))
    else:
        scores = factor_score(panel, config["factor_mining"]["level2_output"])

    actions = [int(a) for a in rl_cfg["actions"]]
    env = RebalanceEnv(
        scores=scores,
        prices=panel,
        hold_count=int(config["backtest"]["hold_count"]),
        actions=actions,
        fee_rate=float(config["backtest"]["fee_rate"]),
        risk_penalty=float(rl_cfg["risk_penalty"]),
    )

    q_table = defaultdict(lambda: np.zeros(len(actions), dtype=float))
    alpha = float(rl_cfg["alpha"])
    gamma = float(rl_cfg["gamma"])
    epsilon = float(rl_cfg["epsilon"])
    episode_rewards = []

    for _ in range(int(rl_cfg["episodes"])):
        state = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = choose_action(q_table, state, len(actions), epsilon)
            next_state, reward, done, _ = env.step(action)
            q_table[state][action] += alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state][action])
            state = next_state
            total_reward += reward
        episode_rewards.append(total_reward)

    serializable = {"|".join(map(str, state)): values.tolist() for state, values in q_table.items()}
    result = {
        "actions": actions,
        "q_table": serializable,
        "episode_rewards": episode_rewards,
    }
    (output_dir / "q_policy.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved RL policy to {output_dir / 'q_policy.json'}")


if __name__ == "__main__":
    main()
