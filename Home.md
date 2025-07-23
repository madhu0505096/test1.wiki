Welcome to the test1 wiki!
<html><head></head><body><p>Great — you're aiming to <strong>evaluate each of your 100 features independently</strong> using both a <strong>Decision Tree</strong> and <strong>Logistic Regression</strong>, and then select the best feature(s) based on their performance (e.g., accuracy, AUC, etc.).</p>
<p>This is a kind of <strong>univariate model selection</strong> — evaluating <strong>each feature in isolation</strong> to find which single feature performs best.</p>
<hr>
<h2>✅ What You Want</h2>
<p>For each feature <code inline="">f_i</code> (i = 1 to 100):</p>
<ul>
<li>
<p>Train a <strong>Decision Tree</strong> and a <strong>Logistic Regression</strong> using only <code inline="">f_i</code>.</p>
</li>
<li>
<p>Evaluate performance using cross-validation (e.g., accuracy, AUC).</p>
</li>
<li>
<p>Store the metric (e.g., mean CV score) for both models.</p>
</li>
<li>
<p>At the end, rank features by performance.</p>
</li>
</ul>
<hr>
<h2>🧠 Why Do This?</h2>
<ul>
<li>
<p>Quick way to assess <strong>individual feature predictive power</strong></p>
</li>
<li>
<p>Useful for <strong>feature selection</strong> or building <strong>simple models</strong></p>
</li>
<li>
<p>Avoids overfitting from high-dimensional multivariate models</p>
</li>
</ul>
<hr>
<h2>🛠️ Sample Code (Binary Classification)</h2>
<p>Assume:</p>
<ul>
<li>
<p>Your DataFrame is <code inline="">df</code></p>
</li>
<li>
<p>Target column is <code inline="">"target"</code></p>
</li>
<li>
<p>Feature columns are all other columns</p>
</li>
</ul>
<pre><code class="language-python">import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Assuming df contains 100 features and one target column
X = df.drop(columns=['target'])
y = df['target']
feature_names = X.columns.tolist()

# Initialize results storage
results = []

# Cross-validation setup
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Loop through each feature
for feature in feature_names:
    X_single = X[[feature]]

    # Decision Tree model
    tree_model = DecisionTreeClassifier(random_state=42)
    tree_score = cross_val_score(tree_model, X_single, y, cv=cv, scoring='accuracy').mean()

    # Logistic Regression model with scaling
    logreg_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(solver='liblinear'))
    ])
    logreg_score = cross_val_score(logreg_pipeline, X_single, y, cv=cv, scoring='accuracy').mean()

    # Save results
    results.append({
        'feature': feature,
        'decision_tree_accuracy': tree_score,
        'logistic_regression_accuracy': logreg_score
    })

# Convert to DataFrame
results_df = pd.DataFrame(results)

# Sort by highest logistic regression score (or change metric as needed)
top_features = results_df.sort_values(by='logistic_regression_accuracy', ascending=False)

# Show top 10
print(top_features.head(10))
</code></pre>
<hr>
<h2>🔍 Options You Can Customize</h2>

What | How to change
-- | --
Metric used | Replace scoring='accuracy' with 'roc_auc', 'f1', etc.
Model parameters | Tune max_depth for trees or C for logistic regression
Feature preprocessing | Add more steps to pipeline (e.g., imputation)
Classification/Regression | Use DecisionTreeRegressor and LinearRegression instead


<hr>
<h2>✅ Summary</h2>
<ul>
<li>
<p>You’ll get a DataFrame with scores for each feature.</p>
</li>
<li>
<p>You can rank them to see which feature alone is most predictive.</p>
</li>
<li>
<p>This helps with <strong>feature selection</strong> or understanding feature importance in a model-agnostic way.</p>
</li>
</ul>
<hr>
<p>Would you like to also test <strong>AUC</strong> instead of accuracy? Or want to select top N features and re-train a full model on them?</p></body></html>