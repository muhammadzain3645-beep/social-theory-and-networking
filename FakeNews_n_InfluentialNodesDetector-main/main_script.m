
clear; 
clc; 
close all;

% 1. Load Data
dataFile = fullfile('data', 'Covid_Twitter_Data.mat');
if ~isfile(dataFile)
    error('data not found!'); 
end
load(dataFile);

%% ========================================================================
%  PHASE 1: RUMOR IDENTIFICATION (k-Fold CV with CNN and other classifiers)
% ========================================================================
fprintf('PHASE 1: Rumor Identification (K-Fold CV)\n');

% 1. Prepare Data
% X needs to be N x Features for ML, and formatted for CNN
X_Features = Dataset.Messages.Vectors; % Size: [NumMsgs x 300]
Y_Labels   = double(Dataset.Messages.Labels) + 1; % Convert 0/1 to 1=Authentic, 2=Rumor

NumSamples = size(X_Features, 1);
NumFolds   = 5;

% Prepare 4D array for CNN: [Height, Width, Channels, Samples]
% We treat the 300 GloVe vector as 300x1 image
X_4D = reshape(X_Features', [300, 1, 1, NumSamples]);

% 2. Setup Cross-Validation
cv_indices = crossvalind('Kfold', Y_Labels, NumFolds);

% 3. Initialize Output Vectors (To store results for every sample)
% 1=Authentic, 2=Rumor
out1 = zeros(NumSamples, 1); % CNN
out2 = zeros(NumSamples, 1); % RF
out3 = zeros(NumSamples, 1); % SVM
out4 = zeros(NumSamples, 1); % KNN
real = Y_Labels;             % Ground Truth

cnn_scores_rumor = zeros(NumSamples, 1);

fprintf('Starting Cross-Validation loop...\n');

for k = 1:NumFolds
    fprintf('   Processing Fold %d/%d...\n', k, NumFolds);
    
    test_idx  = (cv_indices == k);
    train_idx = ~test_idx;
    
    % Prepare Fold Data 
    % CNN Data
    X_Train_CNN = X_4D(:,:,:,train_idx);
    Y_Train_Cat = categorical(Y_Labels(train_idx), [1 2], {'Authentic', 'Rumor'});
    X_Test_CNN  = X_4D(:,:,:,test_idx);
    Y_Test_Cat = categorical(Y_Labels(test_idx), [1 2], {'Authentic', 'Rumor'});
    % ML Data (Standard Matrix)
    X_Train_ML  = X_Features(train_idx, :);
    Y_Train_ML  = Y_Labels(train_idx);
    X_Test_ML   = X_Features(test_idx, :);
    
    % ------------------------------------------------------------------
    % MODEL 1: Deep Learning (1D-CNN)
    % ------------------------------------------------------------------
    layers = [
    imageInputLayer([300 1 1], 'Normalization', 'none', 'Name', 'Input')
    
    % Block 1 
    convolution2dLayer([8 1], 16, 'Padding', 'same', 'Name', 'Conv1')
    reluLayer('Name', 'ReLU1')
    % PoolSize = [2 1], Stride = [2 1]
    HybridPoolingLayer('HybridPool1', [2 1], [2 1])
    
    % Block 2 
    convolution2dLayer([5 1], 24, 'Padding', 'same', 'Name', 'Conv2')
    reluLayer('Name', 'ReLU2')
    % Hybrid Pooling
    HybridPoolingLayer('HybridPool2', [2 1], [2 1])
    
    % Block 3 
    convolution2dLayer([3 1], 32, 'Padding', 'same', 'Name', 'Conv3')
    reluLayer('Name', 'ReLU3')
    % Hybrid Pooling
    HybridPoolingLayer('HybridPool3', [2 1], [2 1])
    
    % Classification 
    fullyConnectedLayer(100, 'Name', 'FC1')
    reluLayer('Name', 'ReLU_FC')
    fullyConnectedLayer(2, 'Name', 'FC_Output')
    softmaxLayer('Name', 'Softmax')
    classificationLayer('Name', 'Output')];
    
    opts = trainingOptions('adam', 'InitialLearnRate',0.001, 'MaxEpochs', 4, 'MiniBatchSize', 32, ...
        'ValidationData', {X_Test_CNN, Y_Test_Cat}, ...
        'ValidationFrequency', 50,...
        'Verbose', false, 'Plots', 'training-progress'); % Turn off plot for speed in loop (set 'plots' to 'none')
    
    net = trainNetwork(X_Train_CNN, Y_Train_Cat, layers, opts);
    % use the same MiniBatchSize for classification to ensure memory safety
    [pred_cat, scores] = classify(net, X_Test_CNN, 'MiniBatchSize', 32);
    
    % Convert categorical prediction back to 1/2
    pred_num = double(pred_cat); % 1 or 2 based on categorical order defined above
    out1(test_idx) = pred_num;
    cnn_scores_rumor(test_idx) = scores(:,2); % Score for class 'Rumor'
    
    % ------------------------------------------------------------------
    % MODEL 2: Random Forest (RF)
    % ------------------------------------------------------------------
    rf_model = TreeBagger(30, X_Train_ML, Y_Train_ML, 'Method', 'classification');
    pred_cell = predict(rf_model, X_Test_ML);
    out2(test_idx) = str2double(pred_cell);
    
    % ------------------------------------------------------------------
    % MODEL 3: Support Vector Machine (SVM)
    % ------------------------------------------------------------------
    svm_model = fitcsvm(X_Train_ML, Y_Train_ML, 'KernelFunction', 'polynomial','Standardize',true);
    out3(test_idx) = predict(svm_model, X_Test_ML);
    
    % ------------------------------------------------------------------
    % MODEL 4: K-Nearest Neighbors (KNN)
    % ------------------------------------------------------------------
    knn_model = fitcknn(X_Train_ML, Y_Train_ML, 'NumNeighbors',3);
    out4(test_idx) = predict(knn_model, X_Test_ML);
    
end

fprintf('Phase 1 Completed.\n');

%  PHASE 1 EVALUATION & PLOTTING
addpath(genpath('visualizeResults'));

visualize(out1,out2,out3,out4,real); % pass predictions and GTs to the visualize function

rmpath(genpath('visualizeResults'));




%% ========================================================================
%  PHASE 2: Identification of nodes
% ========================================================================

NumUsers = Dataset.Network.NumUsers;
SIR_Ranking = Dataset.GroundTruth.SIR_Ranking;
IN_SIZE = 50;
GT_SIZE = 300;

% Select the Ground Truth Set
GT_Set = SIR_Ranking(1:GT_SIZE); 

fprintf('Running Evaluation\n');

%% CALCULATE METRICS 
KVals = [50, 100, 150, 200, 250, 300];
Periods = [1, 2, 3];
Pred_Rumor = find(double(Dataset.Messages.Labels)+1 == 2); 
Results = struct();
RT = GT_SIZE/IN_SIZE;
for p_idx = 1:3
    limit = Periods(p_idx);
    
    % 1. Get Ranking for this Period
    T = Dataset.Transactions;
    mask = ismember(T.MessageID, Pred_Rumor) & (T.PeriodID <= limit);
    Tx = T(mask, :);
    
    if isempty(Tx)
        RankedList = randperm(NumUsers)'; 
    else
        [G, ~, idx] = unique([Tx.TargetID, Tx.SourceID], 'rows');
        IsRet = (Tx.Type==1); 
        Total_Ret = accumarray(Tx.TargetID, IsRet, [NumUsers 1]);
        IsRep = (Tx.Type==2); 
        Total_Rep = accumarray(Tx.TargetID, IsRep, [NumUsers 1]);
        
        Ret_ij = accumarray(idx, IsRet); 
        Rep_ij = accumarray(idx, IsRep);
        W = zeros(size(G, 1), 1);
        for e = 1:length(W)
            u = G(e, 1);
            % Avoid divide by zero
            dr = max(1, Total_Ret(u)); 
            dp = max(1, Total_Rep(u));
            W(e) = 0.5 * ((Ret_ij(e)/dr) + (Rep_ij(e)/dp));
        end
        Cost = 1 ./ (W + 1e-9);
        Gr = graph(G(:,1), G(:,2), Cost, NumUsers);
        MST = minspantree(Gr);
        BC = centrality(MST, 'betweenness', 'Cost', MST.Edges.Weight);
        [~, RankedList] = sort(BC, 'descend');
    end
    
    % 2. Calculate rates
    prec = zeros(1, length(KVals));
    rec  = zeros(1, length(KVals));
    
    for k_i = 1:length(KVals)
        k = KVals(k_i);
        Algo_TopK = RankedList(1:k);
        
        Hits = length(intersect(Algo_TopK, GT_Set));
        
        prec(k_i) = Hits/k;
        rec(k_i)  = RT*Hits/GT_SIZE; % Normalized by 300
    end
    
    Results(p_idx).Prec = prec;
    Results(p_idx).Rec = rec;
    Results(p_idx).FM = (2.*prec.*rec)./(prec+rec);
end

%% PLOTTING 
figure('Color', 'w', 'Position', [100 100 1200 500]);

% 1. Recall Plot
subplot(1, 2, 1); hold on; grid on; box on;
plot(KVals, Results(1).Rec, 'ro-', 'LineWidth', 2, 'MarkerFaceColor', 'r'); % T120
plot(KVals, Results(2).Rec, 'g+--', 'LineWidth', 2, 'MarkerSize', 8);     % T240
plot(KVals, Results(3).Rec, 'm*--', 'LineWidth', 2, 'MarkerSize', 8);     % T360
xlabel('Top K ranked leaders'); 
ylabel('Recall');
legend('Proposed (T=120)', 'Proposed (T=240)', 'Proposed (T=360)', 'Location', 'best');
title('Recall ');

% 2. Precision Plot
subplot(1, 2, 2); hold on; grid on; box on;
plot(KVals, Results(1).Prec, 'ro-', 'LineWidth', 2, 'MarkerFaceColor', 'r');
plot(KVals, Results(2).Prec, 'g+--', 'LineWidth', 2, 'MarkerSize', 8);
plot(KVals, Results(3).Prec, 'm*--', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('Top K ranked leaders'); 
ylabel('Precision');
legend('Proposed (T=120)', 'Proposed (T=240)', 'Proposed (T=360)', 'Location', 'best');
ylim([0 1.0]);
title('Precision');

% 3. F-Measure Plot
figure, hold on;
plot(KVals, Results(1).FM, 'ro-', 'LineWidth', 2);
plot(KVals, Results(2).FM, 'g+--', 'LineWidth', 2);
plot(KVals, Results(3).FM, 'm*--', 'LineWidth', 2);
xlabel('Top K ranked leaders'); 
ylabel('F-Measure');
legend('Proposed (T=120)', 'Proposed (T=240)', 'Proposed (T=360)', 'Location', 'best');
title('F-Measuse'); grid on; 