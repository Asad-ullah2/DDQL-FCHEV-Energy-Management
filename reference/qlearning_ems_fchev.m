%% Q-learning Energy Management System for a Fuel Cell Hybrid Electric Vehicle
% Reference implementation of the method in the minor project report.
% Base MATLAB only, no toolboxes needed. Vehicle, battery and fuel-cell
% parameters are example values.
clear; clc; rng(1);

%% 1. Parameters and drive cycle
P.dt = 1; P.N = 1368;
P.m = 400; P.Cd = 0.5; P.A = 1.5; P.Cr = 0.012; P.rho = 1.2; P.g = 9.81; P.etaDrive = 0.9;
P.capKWh = 2; P.etaB = 0.95;
P.soc0 = 0.70; P.socRef = 0.70;                        % initial SOC 70 %
P.pfcLevels = linspace(0.8, 3.0, 6);                    % kW, discrete actions
t = (0:P.N-1)';
v = max(0, 8 + 6*sin(2*pi*t/90) + 3*sin(2*pi*t/37));
acc = [0; diff(v)]/P.dt;
Pw = (P.m*acc + P.m*P.g*P.Cr + 0.5*P.rho*P.Cd*P.A*v.^2).*v/1000;
P.Pdem = Pw.*(Pw>=0)/P.etaDrive + Pw.*(Pw<0)*P.etaDrive;

%% 2. State discretisation: SOC bins x power-demand bins
socEdges = linspace(0.40, 0.90, 21);
pEdges   = linspace(0, 3, 9);
nA = numel(P.pfcLevels);
Q  = zeros(numel(socEdges)+1, numel(pEdges)+1, nA);
sIdx = @(soc,pd) [discretize(soc,[-inf socEdges inf]), discretize(pd,[-inf pEdges inf])];

%% 3. Q-learning training
alpha = 0.1; gamma = 0.95; eps = 1.0; epsMin = 0.05; epsDecay = 0.985;
nEp = 300; epReward = zeros(nEp,1);
for ep = 1:nEp
    soc = P.soc0; pPrev = P.pfcLevels(2);
    for k = 1:P.N-1
        s = sIdx(soc, P.Pdem(k));
        if rand < eps, a = randi(nA); else, [~,a] = max(Q(s(1),s(2),:)); end
        pfc = P.pfcLevels(a);
        [soc2, H2g] = plant(soc, pfc, P.Pdem(k), P);
        r = -(50*abs(soc2-P.socRef) + 0.5*abs(pfc-pPrev) + 20*H2g);   % SOC + FC stress + efficiency
        s2 = sIdx(soc2, P.Pdem(k+1));
        Q(s(1),s(2),a) = Q(s(1),s(2),a) + alpha*(r + gamma*max(Q(s2(1),s2(2),:)) - Q(s(1),s(2),a));
        soc = soc2; pPrev = pfc; epReward(ep) = epReward(ep) + r;
    end
    eps = max(epsMin, eps*epsDecay);
end

%% 4. Evaluation: Q-learning vs rule-based
Rq = rollout(@(soc,pd) greedy(Q,soc,pd,sIdx), P);
Rr = rollout(@(soc,pd) ruleBased(soc,pd,P),   P);
fprintf('Final SOC (%%):      rule-based %.1f | Q-learning %.1f\n', 100*Rr.soc(end), 100*Rq.soc(end));
fprintf('SOC depletion rate: rule-based %.2e | Q-learning %.2e (per s)\n', ...
        (P.soc0-Rr.soc(end))/P.N, (P.soc0-Rq.soc(end))/P.N);
fprintf('Peak FC power (kW): rule-based %.2f | Q-learning %.2f\n', max(Rr.Pfc), max(Rq.Pfc));

figure; plot(epReward); grid on; xlabel('Episode'); ylabel('Episode reward'); title('Training progress');
figure; plot(t,Rr.soc,'b',t,Rq.soc,'r'); grid on; legend('Rule-based','Q-learning');
xlabel('Time (s)'); ylabel('SOC'); title('SOC comparison');
figure; plot(t,Rr.Pfc,'b',t,Rq.Pfc,'r'); grid on; legend('Rule-based','Q-learning');
xlabel('Time (s)'); ylabel('Fuel cell power (kW)'); title('Fuel cell power');

%% ---------------- Local functions ----------------
function [soc, H2g] = plant(soc, Pfc, Pd, P)
    Pb = Pd - Pfc;                                   % kW, positive = battery discharge
    if Pb >= 0, dE = Pb/P.etaB; else, dE = Pb*P.etaB; end
    soc = soc - dE*P.dt/3600/P.capKWh;
    eta = min(max(0.55 - 0.04*(Pfc-1.8)^2, 0.35), 0.60);
    H2g = (Pfc*P.dt/3600)/eta/33.3*1000;             % grams hydrogen
end

function pfc = greedy(Q, soc, pd, sIdx)
    s = sIdx(soc, pd);  [~,a] = max(Q(s(1),s(2),:));  pfc = a;   % returns action index
end

function a = ruleBased(soc, pd, P)                   % fixed SOC thresholds
    if soc < 0.65,      a = numel(P.pfcLevels);
    elseif soc > 0.75,  a = 1;
    else, [~,a] = min(abs(P.pfcLevels - pd));
    end
end

function R = rollout(policy, P)
    soc = P.soc0; R.soc = zeros(P.N,1); R.Pfc = R.soc;
    for k = 1:P.N
        a = policy(soc, P.Pdem(k));  pfc = P.pfcLevels(a);
        soc = plant(soc, pfc, P.Pdem(k), P);
        R.soc(k) = soc; R.Pfc(k) = pfc;
    end
end
