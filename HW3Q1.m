clear; clc; rng(1);

%vars
C = 4;
d = 3;
N_train_per_class = 10000;
N_test_per_class  = 25000;
%mean vectors
mu = [1 3 -1;
     -1 3 0;
      2 1 -1;
      1 -1 2];

%cov matrices
Sigma(:,:,1) = [1 0.2 0; 0.2 1 0; 0 0 1];
Sigma(:,:,2) = [1 0.4 0; 0.4 1 0; 0 0 1];
Sigma(:,:,3) = [1 0 0.3; 0 1 0.3; 0.3 0.3 1];
Sigma(:,:,4) = eye(3);

for i = 1:C
    X_train_class{i} = mvnrnd(mu(i,:), Sigma(:,:,i), N_train_per_class);
    X_test_class{i}  = mvnrnd(mu(i,:), Sigma(:,:,i), N_test_per_class);
end

X_train_full = cell2mat(X_train_class');
y_train_full = repelem(1:C, N_train_per_class)';   % integer labels 1–4
X_test_full  = cell2mat(X_test_class');
y_test_full  = repelem(1:C, N_test_per_class)';

%Gaussian scatter
figure;
gscatter(X_train_full(:,1), X_train_full(:,2), y_train_full);
title('Synthetic Training Data (first 2 dims)');

px_given_C = zeros(size(X_test_full,1), C);
for i = 1:C
    px_given_C(:,i) = mvnpdf(X_test_full, mu(i,:), Sigma(:,:,i));
end

[~, y_pred_MAP] = max(px_given_C, [], 2);

%p of e
P_error_MAP = mean(y_pred_MAP ~= y_test_full);
fprintf('MAP classifier empirical P(error) = %.3f\n', P_error_MAP);

%vars
train_sizes = [100, 500, 1000, 5000, 10000];
hidden_candidates = [2,5,10,20,50];
num_folds = 10;
num_repeats = 3;

test_errors = zeros(length(train_sizes),1);

for t = 1:length(train_sizes)
    N_total = train_sizes(t);
    idx = randperm(size(X_train_full,1), N_total);
    X_train = X_train_full(idx,:)';
    y_train = y_train_full(idx)';

    y_train_onehot = full(ind2vec(y_train, C));  % [C x N]

    cv_err = zeros(length(hidden_candidates),1);
    c = cvpartition(y_train, 'KFold', num_folds);

    for h = 1:length(hidden_candidates)
        P = hidden_candidates(h);
        fold_err = zeros(num_folds,1);

        for f = 1:num_folds
            train_mask = training(c,f);
            val_mask   = test(c,f);

            X_tr = X_train(:,train_mask);
            X_val = X_train(:,val_mask);
            y_tr = y_train_onehot(:,train_mask);
            y_val = y_train(val_mask);

            net = patternnet(P, 'trainscg');
            net.performFcn = 'crossentropy';
            net.layers{1}.transferFcn = 'poslin';
            net.layers{2}.transferFcn = 'softmax';
            net.divideFcn = 'dividetrain';
            net.trainParam.showWindow = false;

            net = train(net, X_tr, y_tr);

            y_val_pred_probs = net(X_val);
            [~, y_val_pred] = max(y_val_pred_probs, [], 1);
            fold_err(f) = mean(y_val_pred ~= y_val);
        end
        cv_err(h) = mean(fold_err);
    end

    [~, best_idx] = min(cv_err);
    best_P = hidden_candidates(best_idx);
    fprintf('Best hidden size for N=%d is P=%d\n', N_total, best_P);

    %retrain
    best_err = inf; best_net = [];
    for r = 1:num_repeats
        net = patternnet(best_P, 'trainscg');
        net.performFcn = 'crossentropy';
        net.layers{1}.transferFcn = 'poslin';
        net.layers{2}.transferFcn = 'softmax';
        net.divideFcn = 'dividetrain';
        net.trainParam.showWindow = false;

        net = init(net);
        net = train(net, X_train, y_train_onehot);
        tr_out = net(X_train);
        err_now = crossentropy(y_train_onehot, tr_out);
        if err_now < best_err
            best_err = err_now;
            best_net = net;
        end
    end

    y_pred_probs = best_net(X_test_full');
    [~, y_pred] = max(y_pred_probs, [], 1);
    test_errors(t) = mean(y_pred' ~= y_test_full);
    fprintf('Test P(error) for N=%d: %.3f\n', N_total, test_errors(t));
end

%plot
figure;
semilogx(train_sizes, test_errors, '-o', 'LineWidth', 2);
hold on;
yline(P_error_MAP, '--r', 'MAP Optimal');
xlabel('Number of Training Samples (log scale)');
ylabel('Empirical Test P(error)');
legend('MLP Classifiers', 'MAP Optimal', 'Location', 'best');
grid on;
title('MLP vs. Theoretical MAP Classification Performance');
