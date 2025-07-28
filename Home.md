for col in X.columns:
    aucs = []
    precisions = []
    recalls = []

    for train_idx, val_idx in kf.split(X, y):
        X_train_fold = X.iloc[train_idx][[col]]  # use only one column
        y_train_fold = y.iloc[train_idx]

        X_val_fold = X.iloc[val_idx][[col]]
        y_val_fold = y.iloc[val_idx]

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_fold, y_train_fold)

        y_val_pred = model.predict(X_val_fold)
        y_val_proba = model.predict_proba(X_val_fold)[:, 1]

        try:
            aucs.append(roc_auc_score(y_val_fold, y_val_proba))
        except ValueError:
            aucs.append(np.nan)

        precisions.append(precision_score(y_val_fold, y_val_pred, zero_division=0))
        recalls.append(recall_score(y_val_fold, y_val_pred, zero_division=0))

    results.append({
        'feature': col,
        'AUC': np.nanmean(aucs),
        'Precision': np.mean(precisions),
        'Recall': np.mean(recalls)
    })

# Results as DataFrame
results_df = pd.DataFrame(results)
print(results_df.sort_values('AUC', ascending=False))