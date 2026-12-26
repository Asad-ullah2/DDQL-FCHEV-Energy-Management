# DDQL Energy Management for Fuel Cell Hybrid Electric Vehicles

A MATLAB and Simulink project exploring deep reinforcement learning for power split control in a fuel cell hybrid electric vehicle (FCHEV). The controller coordinates fuel-cell and battery power while tracking battery state of charge (SOC).

**Portfolio:** [Project overview and reported outcomes](https://asad-ullah-academic-portfolio.netlify.app/project-rl-ems)

## Project contents

- **Simulink implementation**: vehicle model, training and evaluation scripts, drive-cycle data, trained agents, and saved comparison output.
- **Reference implementation**: a MATLAB DDQL script and a Q-learning comparison script from the portfolio project files.
- **Results**: saved comparison data, clean plots, and a CSV summary for the 1,180-second Simulink run.

## Reported portfolio outcomes

The portfolio page reports the following for a 1,368-second evaluation:

| Measure | Reported outcome |
| --- | ---: |
| Hydrogen consumption | 38–40% lower |
| SOC deviation | 53.3% lower |
| Efficiency | About 96% |

The reference script uses a synthetic stop-and-go drive cycle and example vehicle parameters. The saved Simulink comparison in this repository is a separate 1,180-second run; read [the results notes](results/README.md) before comparing its outputs with the portfolio figures.

## Repository map

```text
simulink/
  FCHEV_Model.slx
  FCHEV_EVAL_Model.slx
  train_agent_new.m
  Results.m
  evaluate_and_plot.m
  drive_data.mat
  agents.mat
  trainedAgent.mat
  trainedAgent_FINAL.mat
  trainingStats_Final.mat
reference/
  ddql_ems_fchev.m
  qlearning_ems_fchev.m
results/
  results_compare.mat
  comparison_summary.csv
  SOC_comparison.png
  FuelCellPower_comparison.png
  BatteryPower_comparison.png
  plot_saved_results.py
```

## MATLAB / Simulink workflow

Requires MATLAB with Simulink, Reinforcement Learning Toolbox, and Deep Learning Toolbox. The `.mat` agent files may require a compatible MATLAB release.

1. Open MATLAB and set the current folder to `simulink/`.
2. Run `train_agent_new.m` to build the drive cycle, train the Q-learning and DDQL agents, and save the agents and training statistics. Training is configured for 800 episodes per agent.
3. Run `Results.m` to simulate the rule-based, Q-learning, and DDQL controllers. It saves comparison plots and `results_compare.mat` in `results/`.
4. To skip training, use the included `agents.mat` and run `Results.m` directly.

`reference/ddql_ems_fchev.m` is a separate reference simulation with its own 1,368-step synthetic cycle. Run it from MATLAB with the required toolboxes to train and evaluate that implementation. It is separate from the Simulink model run above.

The included Python helper `results/plot_saved_results.py` redraws the checked-in result plots and summary from `results_compare.mat`; it requires NumPy, SciPy, and Matplotlib.

