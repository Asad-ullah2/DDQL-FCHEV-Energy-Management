clear; clc; close all;

projectDir = fileparts(mfilename('fullpath'));
resultsDir = fullfile(fileparts(projectDir), 'results');
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

% ALWAYS reload agents after clear
load('agents.mat','agent_Q','agent_DDQL');

% Set default agent (needed for Simulink block)
agent = agent_Q;

%% --- Load drive data ---
load('drive_data.mat','drive_data','P_demand','time','dt');

Cap_Ah = 5;         
V_batt = 300;       
E_batt = Cap_Ah * V_batt * 3600;   % IMPORTANT FIX
SOC0 = 0.7;         

stopTime = '1180';

%% --- Load trained agents ---
load('agents.mat','agent_Q','agent_DDQL');

%% ================= RULE-BASED =================
disp('Running Rule-based EMS...');
Mode = 0;

simOut_rule = sim('FCHEV_Model','StopTime',stopTime);

SOC_rule   = simOut_rule.SOC_sim;
Pfc_rule   = simOut_rule.Pfc_sim;
Pbatt_rule = simOut_rule.Pbatt_sim;
time_rule  = simOut_rule.tout;

%% ================= Q-LEARNING =================
disp('Running Q-learning EMS...');
agent = agent_Q;   % VERY IMPORTANT
Mode = 1;

simOut_Q = sim('FCHEV_Model','StopTime',stopTime);

SOC_Q   = simOut_Q.SOC_sim;
Pfc_Q   = simOut_Q.Pfc_sim;
Pbatt_Q = simOut_Q.Pbatt_sim;
time_Q  = simOut_Q.tout;

%% ================= DDQL =================
disp('Running DDQL EMS...');
agent = agent_DDQL;   % VERY IMPORTANT
Mode = 1;

simOut_DDQL = sim('FCHEV_Model','StopTime',stopTime);

SOC_DDQL   = simOut_DDQL.SOC_sim;
Pfc_DDQL   = simOut_DDQL.Pfc_sim;
Pbatt_DDQL = simOut_DDQL.Pbatt_sim;
time_DDQL  = simOut_DDQL.tout;

%% ================= RESAMPLE SOC =================
t_soc_rule = linspace(0, time_rule(end), length(SOC_rule));
SOC_rule_interp = interp1(t_soc_rule, SOC_rule, time_rule);

t_soc_Q = linspace(0, time_Q(end), length(SOC_Q));
SOC_Q_interp = interp1(t_soc_Q, SOC_Q, time_Q);

t_soc_DDQL = linspace(0, time_DDQL(end), length(SOC_DDQL));
SOC_DDQL_interp = interp1(t_soc_DDQL, SOC_DDQL, time_DDQL);

%% ================= SOC PLOT =================
figure;
plot(time_rule, SOC_rule_interp, 'r', 'LineWidth',1.5); hold on;
plot(time_Q, SOC_Q_interp, 'b', 'LineWidth',1.5);
plot(time_DDQL, SOC_DDQL_interp, 'g', 'LineWidth',1.5);

xlabel('Time (s)');
ylabel('SOC');
legend('Rule-based','Q-learning','DDQL','Location','Best');
title('SOC Comparison');
grid on;
saveas(gcf, fullfile(resultsDir, 'SOC_comparison.png'));

%% ================= FUEL CELL POWER =================
figure;
plot(time_rule, Pfc_rule/1000, 'r--', 'LineWidth',1.5); hold on;
plot(time_Q,   Pfc_Q/1000, 'b--', 'LineWidth',1.5);
plot(time_DDQL, Pfc_DDQL/1000, 'g--', 'LineWidth',1.5);

xlabel('Time (s)');
ylabel('Fuel Cell Power (kW)');
legend('Rule-based','Q-learning','DDQL','Location','Best');
title('Fuel Cell Power Comparison');
grid on;
saveas(gcf, fullfile(resultsDir, 'FuelCellPower_comparison.png'));

%% ================= BATTERY POWER =================
figure;
plot(time_rule, Pbatt_rule/1000, 'r--', 'LineWidth',1.5); hold on;
plot(time_Q, Pbatt_Q/1000, 'b--', 'LineWidth',1.5);
plot(time_DDQL, Pbatt_DDQL/1000, 'g--', 'LineWidth',1.5);
xlabel('Time (s)');
ylabel('Battery Power (kW)');
legend('Rule-based','Q-learning','DDQL','Location','Best');
title('Battery Power Comparison');
grid on;
saveas(gcf, fullfile(resultsDir, 'BatteryPower_comparison.png'));

%% ================= SAVE RESULTS =================
save(fullfile(resultsDir, 'results_compare.mat'), ...
     'time_rule','SOC_rule','Pfc_rule','Pbatt_rule', ...
     'time_Q','SOC_Q','Pfc_Q','Pbatt_Q', ...
     'time_DDQL','SOC_DDQL','Pfc_DDQL','Pbatt_DDQL');

disp('Comparison complete (rule-based vs Q-learning vs DDQL).');


