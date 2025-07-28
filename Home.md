Perfect — thanks for clarifying! Let's address both parts of your question:

---

### ✅ 1. **Update the Code to Use a Custom Function That Returns a DataFrame**

If your `custom_encode()` function returns a **DataFrame** (rather than a dictionary), we’ll merge it with the main dataset using the appropriate join key.

Let’s assume your function returns a DataFrame like:

```python
# Sample return structure:
#    sector   sector_enc
#    A        0.23
#    B        0.91
```

Here’s the updated version of the loop using that structure:

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# === Setup ===
target_col = 'settlementflag'
categorical_cols = ['sector', 'paymentdirection', 'region']
all_results = []

# === Loop for 5 random stratified splits ===
for i in range(5):
    print(f"\n--- Iteration {i+1} ---")

    # 1. Stratified Split
    train_df, test_df = train_test_split(
        df,
        test_size=0.3,
        stratify=df[target_col],
        random_state=i
    )

    # 2. Get encoding DataFrames for train
    encoding_df = custom_encode(train_df, target_col, categorical_cols)  # Returns a DataFrame

    # 3. Join encodings into train and test
    for col in categorical_cols:
        enc_col_name = f'{col}_enc'
        col_map_df = encoding_df[[col, enc_col_name]]

        # Merge with train/test
        train_df = train_df.merge(col_map_df, on=col, how='left')
        test_df = test_df.merge(col_map_df, on=col, how='left')

        # Handle unseen categories in test
        test_df[enc_col_name] = test_df[enc_col_name].fillna(train_df[enc_col_name].mean())

    # 4. Train and Evaluate
    for col in categorical_cols:
        feature = f'{col}_enc'
        X_train = train_df[[feature]]
        X_test = test_df[[feature]]
        y_train = train_df[target_col]
        y_test = test_df[target_col]

        try:
            model = LogisticRegression(solver='liblinear')
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            all_results.append({
                'iteration': i + 1,
                'feature': feature,
                'auc': roc_auc_score(y_test, y_proba),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0)
            })

        except Exception as e:
            print(f"Error with {feature}: {e}")
```

---

### ✅ 2. **Explanation: `stratify=df[target_col]` in `train_test_split`**

```python
train_test_split(df, test_size=0.3, stratify=df[target_col], random_state=i)
```

* This **preserves the ratio of `0`s and `1`s** in both `train` and `test`.
* For example, if `settlementflag` has 70% of rows as `1` and 30% as `0`, then:

  * Both train and test will maintain **70:30 class distribution**.
  * So if you take 1,000 rows with `test_size=0.3`, you get:

    * \~700 train: \~490 `1`s and \~210 `0`s
    * \~300 test: \~210 `1`s and \~90 `0`s

This helps prevent **target imbalance** between train and test sets, which is especially important for classification problems (like yours).

---

Let me know if you’d like to extend this to include:

* Numerical features
* One-hot encoding
* Ranking / binning (`qcut`)
* Feature selection after the loop

Happy to help!
