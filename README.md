# Tutorial Agent with RL

RL-based tutorial agent that learns to teach better over time.

## What it does

Uses Q-Learning and REINFORCE:
- Q-Learning picks questions
- REINFORCE adjusts difficulty

## Setup

```bash
pip install -r requirements.txt
```

## Run

To train:
```bash
python experiments/train_and_evaluate.py
```

To see demo:
```bash
python demo.py
```

## Files

- `src/agent.py` - main agent class
- `src/q_learning.py` - Q-learning implementation
- `src/reinforce.py` - REINFORCE implementation
- `src/custom_tool.py` - Performance Analyzer (custom tool)
- `src/integrated_system.py` - combines everything
- `src/baselines.py` - baseline strategies for comparison
- `src/statistics.py` - stats functions
- `experiments/train_and_evaluate.py` - training and evaluation
- `demo.py` - demo script
- `docs/technical_report.md` - full report

## Features

- Two RL algorithms (Q-Learning + REINFORCE)
- Custom Performance Analyzer tool for student insights
- Baseline comparisons
- Statistical validation
- Learning curves
- Before/after demo

Results saved in `results/` folder.
