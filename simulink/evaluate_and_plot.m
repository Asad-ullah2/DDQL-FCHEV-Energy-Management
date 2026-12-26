%% evaluate_and_plot.m
% Compare Rule-based EMS vs RL Agent EMS in FCHEV_Model

clear; clc; close all;

%% --- Restore required variables ---
load('drive_data.mat','drive_data','P_demand','time','dt');

Cap_Ah = 5;         
V_batt = 300;       
E_batt_J = Cap_Ah * V_batt * 3600;  
SOC0 = 0.7;         

% Load trained agent
load('trainedAgent.mat','agent');

stopTime = '1180';  % simulation time in seconds

%% --- Rule-based run (Mode = 0) ---
disp('Running Rule-based EMS...');
Mode = 0;
simOut_rule = sim('FCHEV_Model','StopTime',stopTime);

SOC_rule   = simOut_rule.SOC_sim;
Pfc_rule   = simOut_rule.Pfc_sim;
Pbatt_rule = simOut_rule.Pbatt_sim;
time_rule  = simOut_rule.tout;

%% --- RL Agent run (Mode = 1) ---
disp('Running RL Agent EMS...');
Mode = 1;
simOut_rl = sim('FCHEV_Model','StopTime',stopTime);

SOC_rl   = simOut_rl.SOC_sim;
Pfc_rl   = simOut_rl.Pfc_sim;
Pbatt_rl = simOut_rl.Pbatt_sim;
time_rl  = simOut_rl.tout;

%% --- Resample SOC (since SOC logged at 4s interval) ---
t_soc_rule = linspace(0, time_rule(end), length(SOC_rule));
SOC_rule_interp = interp1(t_soc_rule, SOC_rule, time_rule);

t_soc_rl = linspace(0, time_rl(end), length(SOC_rl));
SOC_rl_interp = interp1(t_soc_rl, SOC_rl, time_rl);

%% --- Plot SOC comparison ---
figure;
plot(time_rule, SOC_rule_interp, 'r', 'LineWidth',1.5); hold on;
plot(time_rl, SOC_rl_interp, 'b', 'LineWidth',1.5);
xlabel('Time (s)'); ylabel('SOC');
legend('Rule-based','Q-learning (RL Agent)','Location','Best');
title('SOC Comparison');
grid on;

%% --- Plot Fuel Cell Power comparison ---
figure;
plot(time_rule, Pfc_rule/1000, 'r--', 'LineWidth',1.5); hold on;
plot(time_rl,   Pfc_rl/1000, 'b--', 'LineWidth',1.5);
xlabel('Time (s)'); ylabel('Fuel Cell Power (kW)');
legend('Rule-based','Q-learning (RL Agent)','Location','Best');
title('Fuel Cell Power Comparison');
grid on;

%% --- Save results for later use ---
save('results_compare.mat', ...
     'time_rule','SOC_rule','Pfc_rule','Pbatt_rule', ...
     'time_rl','SOC_rl','Pfc_rl','Pbatt_rl');

disp('✅ Evaluation complete. Results saved to results_compare.mat');
