# Classification Model Comparison

## a. Problem statement
Classify an 8x8 grayscale image of a handwritten digit into one of ten classes (0-9) and compare five classification models on this task.

## b. Dataset description
- Source: UCI Optical Recognition of Handwritten Digits, https://archive.ics.uci.edu/dataset/80 (the 1,797-instance copy bundled with scikit-learn, `load_digits`, exported to `data.csv`)
- Why this dataset: public, meets the size requirements (64 features, over 1,000 instances) and is a multi-class problem
- Feature types: 64 integer pixel intensities (0-16); no categorical features, so the encoding step has no columns to act on
- Class balance: the ten classes are close to equal in size, so no resampling was applied
- Target variable: `digit`
- After cleaning: 1797 rows, 64 features
- Numerical (64): pixel_0_0, pixel_0_1, pixel_0_2, pixel_0_3, pixel_0_4, pixel_0_5, pixel_0_6, pixel_0_7, pixel_1_0, pixel_1_1, pixel_1_2, pixel_1_3, pixel_1_4, pixel_1_5, pixel_1_6, pixel_1_7, pixel_2_0, pixel_2_1, pixel_2_2, pixel_2_3, pixel_2_4, pixel_2_5, pixel_2_6, pixel_2_7, pixel_3_0, pixel_3_1, pixel_3_2, pixel_3_3, pixel_3_4, pixel_3_5, pixel_3_6, pixel_3_7, pixel_4_0, pixel_4_1, pixel_4_2, pixel_4_3, pixel_4_4, pixel_4_5, pixel_4_6, pixel_4_7, pixel_5_0, pixel_5_1, pixel_5_2, pixel_5_3, pixel_5_4, pixel_5_5, pixel_5_6, pixel_5_7, pixel_6_0, pixel_6_1, pixel_6_2, pixel_6_3, pixel_6_4, pixel_6_5, pixel_6_6, pixel_6_7, pixel_7_0, pixel_7_1, pixel_7_2, pixel_7_3, pixel_7_4, pixel_7_5, pixel_7_6, pixel_7_7
- Categorical (0): none
- Missing cells found: 0; duplicate rows removed: 0

Class distribution:
- 3: 183 (10.2%)
- 1: 182 (10.1%)
- 5: 182 (10.1%)
- 4: 181 (10.1%)
- 6: 181 (10.1%)
- 9: 180 (10.0%)
- 7: 179 (10.0%)
- 0: 178 (9.9%)
- 2: 177 (9.8%)
- 8: 174 (9.7%)

![Class distribution](outputs/class_distribution.png)

## c. GitHub repository link
https://github.com/Adarsh2026CT05150/Machine-learning-assignment-2-2026ct05150

## Execution instructions
```
pip install -r requirements.txt
python model/train_models.py --data data.csv --target digit --seed 27
```

## Preprocessing
- "?", "NA" and blank values treated as missing; duplicates removed
- Stratified 80:20 train-test split, random seed 27
- Numerical: median imputation and standard scaling
- Categorical: most-frequent imputation and one-hot encoding (max 30 categories)
- Preprocessing fitted on training data only

## Model configurations
- **Logistic Regression**: `LogisticRegression(max_iter=2000, random_state=27)`
- **Decision Tree**: `DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=27)`
- **kNN**: `KNeighborsClassifier(n_neighbors=15)`
- **Naive Bayes**: `GaussianNB()`
- **Random Forest (Ensemble)**: `RandomForestClassifier(min_samples_leaf=2, n_estimators=200, n_jobs=-1, random_state=27)`

## d. Models used
Precision, recall and F1: minority (positive) class for binary data, weighted average for multi-class.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9639 | 0.9988 | 0.9648 | 0.9639 | 0.9641 | 0.9599 |
| Decision Tree | 0.8222 | 0.9417 | 0.8325 | 0.8222 | 0.8248 | 0.8030 |
| kNN | 0.9667 | 0.9991 | 0.9672 | 0.9667 | 0.9666 | 0.9630 |
| Naive Bayes | 0.7444 | 0.9653 | 0.8077 | 0.7444 | 0.7447 | 0.7244 |
| Random Forest (Ensemble) | 0.9806 | 0.9996 | 0.9808 | 0.9806 | 0.9805 | 0.9784 |

![Metric comparison](outputs/metrics_comparison.png)

![Confusion matrices](outputs/confusion_matrices.png)

## Observations
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression |  Logistic Regression provides a strong baseline classification model. Its performance across Accuracy, Precision, Recall, F1, AUC, and MCC indicates how well a relatively simple linear decision boundary can separate the classes. If its scores are close to the more complex models, the dataset can likely be modeled effectively without excessive complexity. |
| Decision Tree | Decision Tree captures nonlinear relationships between the input features and target. The configured max_depth=10 and min_samples_leaf=5 help control overfitting and improve generalization on unseen test data  |
| kNN | kNN classifies records based on their nearest observations. StandardScaler is applied during preprocessing, making the distance-based classification more reliable. Its performance indicates how well similar records belong to the same target class.  |
| Naive Bayes | Naive Bayes is a fast probabilistic classifier and provides a useful benchmark against the other models. Its performance may be affected when features are strongly dependent because the algorithm assumes conditional independence among features. |
| Random Forest (Ensemble) |  Random Forest combines 200 decision trees and can effectively capture complex and nonlinear relationships. The ensemble approach generally provides better robustness and reduces the overfitting risk associated with an individual Decision Tree |
| Overall Winner for your dataset? | The overall winner is determined using the model's average ranking across Accuracy, AUC, Precision, Recall, F1-score, and MCC. The model displayed as Best overall model after executing the notebook should be reported as the final winner. For an imbalanced dataset, F1-score and MCC are particularly useful alongside Accuracy when evaluating the final model.  |

