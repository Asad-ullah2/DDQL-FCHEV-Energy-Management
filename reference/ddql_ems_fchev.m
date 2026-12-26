%% DDQL-based Energy Management System for a Fuel Cell Hybrid Electric Vehicle
% Reference implementation of the method in the B.Tech major project report.
% Requires: MATLAB R2022b or newer, Reinforcement Learning Toolbox, Deep Learning Toolbox.
% Vehicle, battery and fuel-cell parameters are example values.
clear; clc; rng(1);

%% 1. Parameters and drive cycle
P.dt = 1;  P.N = 1368;                              % 1368 s urban cycle
P.m = 400; P.Cd = 0.5; P.A = 1.5; P.Cr = 0.012;     % vehicle
P.rho = 1.2; P.g = 9.81; P.etaDrive = 0.9;
P.capKWh = 2; P.etaB = 0.95;                        % battery
P.soc0 = 0.65; P.socRef = 0.65; P.socMin = 0.55; P.socMax = 0.80;
P.pfcLevels = linspace(0.8, 2.8, 9);                % kW, discrete actions
P.alpha = 20; P.beta = 50; P.gamma = 0.5;           % reward weights

t = (0:P.N-1)';
v = max(0, 8 + 6*sin(2*pi*t/90) + 3*sin(2*pi*t/37)); % synthetic stop-and-go (m/s)
acc = [0; diff(v)]/P.dt;
Pw = (P.m*acc + P.m*P.g*P.Cr + 0.5*P.rho*P.Cd*P.A*v.^2).*v/1000;  % kW at wheels
P.Pdem = Pw.*(Pw>=0)/P.etaDrive + Pw.*(Pw<0)*P.etaDrive;

%% 2. Environment (state: SOC, power demand, fuel-cell power; action: FC power level)
obsInfo = rlNumericSpec([3 1]);
actInfo = rlFiniteSetSpec(1:numel(P.pfcLevels));
env = rlFunctionEnv(obsInfo, actInfo, @(a,ls) stepFcn(a,ls,P), @() resetFcn(P));

%% 3. Double DQN agent (online network selects, target network evaluates)
net = dlnetwork([featureInputLayer(3)
                 fullyConnectedLayer(64) reluLayer
                 fullyConnectedLayer(64) reluLayer
                 fullyConnectedLayer(numel(P.pfcLevels))]);
critic = rlVectorQValueFunction(net, obsInfo, actInfo);
opt = rlDQNAgentOptions('UseDoubleDQN',true, 'TargetSmoothFactor',1, ...
    'TargetUpdateFrequency',200, 'MiniBatchSize',64, ...
    'ExperienceBufferLength',1e5, 'DiscountFactor',0.99, 'SampleTime',P.dt);
opt.EpsilonGreedyExploration.EpsilonDecay = 1e-4;
agent = rlDQNAgent(critic, opt);

%% 4. Training
trOpt = rlTrainingOptions('MaxEpisodes',300, 'MaxStepsPerEpisode',P.N, ...
    'ScoreAveragingWindowLength',10, 'StopTrainingCriteria','EpisodeCount', ...
    'StopTrainingValue',300, 'Plots','training-progress');
train(agent, env, trOpt);

%% 5. Evaluation against the rule-based EMS
agent.UseExplorationPolicy = false;
Rd = rollout(@(o) agentAct(agent,o), P);
Rr = rollout(@(o) rulePolicy(o,P),   P);

H2d = sum(Rd.H2)/1000;  H2r = sum(Rr.H2)/1000;      % kg
devD = mean(abs(Rd.soc-P.socRef));  devR = mean(abs(Rr.soc-P.socRef));
fprintf('Hydrogen (kg):  rule-based %.4f | DDQL %.4f | saving %.1f %%\n', H2r, H2d, 100*(1-H2d/H2r));
fprintf('Mean |SOC-ref|: rule-based %.4f | DDQL %.4f | reduction %.1f %%\n', devR, devD, 100*(1-devD/devR));
fprintf('Mean FC power (kW): rule-based %.2f | DDQL %.2f\n', mean(Rr.Pfc), mean(Rd.Pfc));
fprintf('Mean FC ramp (kW/s): rule-based %.3f | DDQL %.3f\n', mean(abs(diff(Rr.Pfc))), mean(abs(diff(Rd.Pfc))));

figure; plot(t,Rr.Pfc,'b',t,Rd.Pfc,'r'); grid on; legend('Rule-based EMS','DDQL-based EMS');
xlabel('Time (s)'); ylabel('Fuel cell power (kW)'); title('Fuel cell power');
figure; plot(t,Rr.soc,'b',t,Rd.soc,'r'); grid on; legend('Rule-based EMS','DDQL-based EMS');
xlabel('Time (s)'); ylabel('SOC'); title('Battery state of charge'); ylim([0.4 1]);
figure; plot(t,cumsum(Rr.H2)/1000,'b',t,cumsum(Rd.H2)/1000,'r'); grid on;
legend('Rule-based EMS','DDQL-based EMS'); xlabel('Time (s)'); ylabel('Cumulative H_2 (kg)');
title('Hydrogen consumption');

%% ---------------- Local functions ----------------
function [obs, ls] = resetFcn(P)
    ls.k = 1; ls.soc = P.soc0; ls.Pfc = P.pfcLevels(3); ls.H2g = 0;
    obs = [ls.soc; P.Pdem(1)/3; ls.Pfc/3];
end

function [obs, r, done, ls] = stepFcn(act, ls, P)
    k = ls.k;  Pfc = P.pfcLevels(act);
    [soc, H2g] = plant(ls.soc, Pfc, P.Pdem(k), P);
    % R = -(alpha*H2 + beta*SOC deviation + gamma*fuel-cell stress)
    r = -(P.alpha*H2g + P.beta*abs(soc-P.socRef) + P.gamma*abs(Pfc-ls.Pfc));
    if soc < P.socMin || soc > P.socMax, r = r - 10; end
    ls.soc = soc; ls.Pfc = Pfc; ls.H2g = H2g; ls.k = k + 1;
    done = ls.k > P.N;
    obs = [soc; P.Pdem(min(ls.k,P.N))/3; Pfc/3];
end

function [soc, H2g] = plant(soc, Pfc, Pd, P)
    Pb = Pd - Pfc;                                   % kW, positive = battery discharge
    if Pb >= 0, dE = Pb/P.etaB; else, dE = Pb*P.etaB; end
    soc = soc - dE*P.dt/3600/P.capKWh;
    eta = min(max(0.55 - 0.04*(Pfc-1.8)^2, 0.35), 0.60);  % simple FC efficiency curve
    H2g = (Pfc*P.dt/3600)/eta/33.3*1000;             % grams (LHV 33.3 kWh/kg)
end

function idx = agentAct(agent, o)
    a = getAction(agent, {o});  idx = a{1};
end

function idx = rulePolicy(o, P)                      % conventional IF-THEN baseline
    if o(1) < 0.60,      idx = numel(P.pfcLevels);   % low SOC: raise FC power
    elseif o(1) > 0.68,  idx = 1;                    % high SOC: reduce FC power
    else, [~,idx] = min(abs(P.pfcLevels - o(2)*3));  % otherwise follow the load
    end
end

function R = rollout(policy, P)
    [o, ls] = resetFcn(P);
    R.soc = zeros(P.N,1); R.Pfc = R.soc; R.H2 = R.soc;
    for k = 1:P.N
        [o, ~, ~, ls] = stepFcn(policy(o), ls, P);
        R.soc(k) = ls.soc; R.Pfc(k) = ls.Pfc; R.H2(k) = ls.H2g;
    end
end
