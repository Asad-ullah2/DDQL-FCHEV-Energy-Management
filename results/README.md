# Saved Simulink comparison

These artifacts come from the saved 1,180-second MATLAB/Simulink run in `results_compare.mat`. The comparison contains rule-based, Q-learning, and DDQL traces. The plots and CSV are derived from that file.

The recorded SOC traces end at approximately 0.599 for the rule-based controller, 0.402 for Q-learning, and 0.400 for DDQL. In this saved run, both learned policies finish well below the 0.70 starting SOC. This result is preserved as an existing run; it is not the 1,368-second portfolio evaluation.

Run `simulink/Results.m` to generate a fresh comparison using the included models and agents. Run `plot_saved_results.py` to redraw the checked-in artifacts without MATLAB.
