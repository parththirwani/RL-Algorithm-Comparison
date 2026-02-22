# RL Algorithm Comparison: REINFORCE vs PPO vs GRPO vs CPGD

**I tested 4 reinforcement learning algorithms from scratch on 4 classic Gym environments — and PPO wasn't always the winner.**

Everyone calls PPO the gold standard. REINFORCE is "too simple." GRPO is the hot new thing from DeepSeek. I wanted to see what actually holds up when you run them head-to-head with a realistic (limited) training budget.

**Short answer:** With ~600 episodes, simpler + more frequent updates (REINFORCE / CPGD) often beat PPO's sophisticated-but-slower critic. On sparse-reward MountainCar, **all** policy-gradient methods failed — the bottleneck is exploration, not the algorithm.

Full blog post with all explanations, learning curves, variance plots, and takeaways:  
[→ I Tested 4 RL Algorithms on 4 Environments — PPO Isn't Always King](https://www.parththirwani.blog/writing/i-tested-4-rl-algorithms-on-4-environments-and-ppo-isnt-always-king)

## Algorithms Compared

- **REINFORCE** — Classic policy gradient (1992). No critic, full-episode returns, very noisy but simple.
- **PPO** — Clipped surrogate + value critic (used in ChatGPT RLHF). Stable but needs time/budget to warm up the critic.
- **GRPO** — Group-based normalization (no critic). Samples multiple actions per state, normalizes rewards within group. Tested separately on multi-armed bandit (mimics LLM completion scoring).
- **CPGD** — REINFORCE + gradient norm clipping before optimizer step. Minimal change, surprisingly strong stability.

## Environments

| Environment    | Difficulty | Key Challenge                  | Solved Threshold          |
|----------------|------------|--------------------------------|---------------------------|
| CartPole       | Easy       | Dense +1 reward                | ≥ 195                     |
| Acrobot        | Medium     | Swing-up momentum              | ≤ -100                    |
| LunarLander    | Hard       | Multi-objective (fuel + crash) | ≥ 200                     |
| MountainCar    | Brutal     | Sparse -1/step, exploration    | ≤ -110                    |

## Main Results (final average reward after ~600 episodes)

| Env          | REINFORCE | PPO   | CPGD   | Winner     | Notes                              |
|--------------|-----------|-------|--------|------------|------------------------------------|
| CartPole     | 439       | 228   | **449**| CPGD      | PPO hurt by infrequent updates     |
| Acrobot      | -88       | -86   | -230   | REINFORCE/PPO tie | CPGD baseline collapse            |
| LunarLander  | -57       | -74   | **-2** | CPGD      | None solved; CPGD fastest progress |
| MountainCar  | -200      | -200  | -200   | —          | Zero progress — pure exploration fail |

GRPO tested on 10-armed bandit (group size 8): almost identified best arm but noise made 0.11 gap invisible. Full group size (10) solved it reliably.

## Notebooks

All experiments run on **Google Colab T4 GPU** (~15 minutes total across all envs).

- **`CartPoleProbmlem.ipynb`**  
  Contains the full comparison (REINFORCE, PPO, CPGD) on **CartPole** — the easy baseline. Includes training loops, plots, and analysis.

- **`HarderProblem.ipynb`**  
  Contains the same algorithms on the harder environments: **Acrobot**, **LunarLander**, and **MountainCar**. Also includes the GRPO multi-armed-bandit experiment.

Both notebooks:
- Use PyTorch
- Share the same policy architecture (small MLP)
- Plot learning curves, variance, gradient norms, entropy, etc.
- Use Gymnasium (modern Gym)
