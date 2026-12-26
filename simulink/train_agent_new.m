%% ================== FULL EMS RL + DDQL SCRIPT ==================
clear; clc; close all;

%% 1. DRIVE CYCLE
dt = 4;
t_stop = 1180;
time = (0:dt:t_stop)';

speed_points = [0 15 32 50 32 50 32 0];
t_points = linspace(0,t_stop,length(speed_points));
speed_kmh = interp1(t_points, speed_points, time);

% Vehicle parameters
m = 1200; g = 9.81;
Cr = 0.01; rho = 1.225; A = 2.2; Cd = 0.32;

v = speed_kmh / 3.6;
a = [0; diff(v)/dt];

P_demand = m.*a.*v + Cr*m*g.*v + 0.5*rho*A*Cd.*v.^3;
P_demand(P_demand < 0) = 0;

drive_data = timeseries(P_demand,time);
save('drive_data.mat','drive_data','P_demand','time','dt');

%% 2. PARAMETERS (VERY IMPORTANT)
Cap_Ah = 5;
V_batt = 300;
E_batt = Cap_Ah * V_batt * 3600;

SOC0 = 0.7;
Mode = 1;

% Push to Simulink workspace
assignin('base','E_batt',E_batt);
assignin('base','SOC0',SOC0);
assignin('base','Mode',Mode);
assignin('base','drive_data',drive_data);

%% 3. RL ENVIRONMENT
obsInfo = rlNumericSpec([2 1]);   % [SOC, P_demand]
actInfo = rlFiniteSetSpec([0 0.25 0.5 0.75 1]);

env = rlSimulinkEnv('FCHEV_Model','FCHEV_Model/RL_Agent',obsInfo,actInfo);

%% 4. NETWORK
net = [
    featureInputLayer(2)
    fullyConnectedLayer(32)
    reluLayer
    fullyConnectedLayer(32)
    reluLayer
    fullyConnectedLayer(numel(actInfo.Elements))
];

qRep = rlQValueRepresentation(net, obsInfo, actInfo);

%% 5. Q-LEARNING AGENT
agentOpts_Q = rlQAgentOptions;
agentOpts_Q.EpsilonGreedyExploration.Epsilon = 1;
agentOpts_Q.EpsilonGreedyExploration.EpsilonMin = 0.05;
agentOpts_Q.EpsilonGreedyExploration.EpsilonDecay = 0.995;

agent_Q = rlQAgent(qRep, agentOpts_Q);

%% 6. DDQL AGENT
agentOpts_DQN = rlDQNAgentOptions;
agentOpts_DQN.UseDoubleDQN = true;
agentOpts_DQN.EpsilonGreedyExploration.Epsilon = 1;
agentOpts_DQN.EpsilonGreedyExploration.EpsilonMin = 0.05;
agentOpts_DQN.EpsilonGreedyExploration.EpsilonDecay = 0.995;

agent_DDQL = rlDQNAgent(qRep, agentOpts_DQN);

%% 7. TRAINING
trainOpts = rlTrainingOptions(...
    'MaxEpisodes',800,...
    'MaxStepsPerEpisode',numel(time),...
    'Verbose',true,...
    'Plots','training-progress');

disp('Training Q-learning...');
trainingStats_Q = train(agent_Q, env, trainOpts);

disp('Training DDQL...');
trainingStats_DDQL = train(agent_DDQL, env, trainOpts);

%% 8. SAVE
save('agents.mat','agent_Q','agent_DDQL');
save('trainingStats.mat','trainingStats_Q','trainingStats_DDQL');
disp('Training complete. Agents and training statistics saved.');
