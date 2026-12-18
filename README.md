# Titanic Survival Prediction

## 1. Project Overview

This project focuses on predicting passenger survival on the Titanic using binary classification techniques.

The main goal is to develop an end-to-end machine learning workflow, including exploratory data analysis, data preprocessing, neural network implementation, hyperparameter tuning, model evaluation, and comparison with traditional machine learning algorithms.

The project is implemented in **Python**, using **PyTorch** for the neural network and **scikit-learn** for traditional machine learning models.

An important aspect of this project is comparing different machine learning approaches and selecting a model based on its performance on an independent test set.

## 2. Dataset

The project uses the Titanic dataset, which contains information about passengers aboard the Titanic.

| Property | Value |
|---|---|
| Number of observations | 891 |
| Number of features | 12 |
| Target variable | `Survived` |
| Problem type | Binary classification |

The target variable is defined as follows:

| Value | Meaning |
|---|---|
| 0 | Did not survive |
| 1 | Survived |

**Dataset source:** [Titanic Dataset – Data Science Dojo](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)

## 3. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset structure, identify missing values, examine feature distributions, and investigate relationships between passenger characteristics and survival.

### 3.1 Missing Values

The analysis identified missing values in three columns:

| Feature | Missing Values | Percentage |
|---|---:|---:|
| Cabin | 687 | 77.10% |
| Age | 177 | 19.87% |
| Embarked | 2 | 0.22% |

Key observations:

- `Cabin` contains approximately 77% missing values and was excluded from the baseline feature set.
- `Age` contains approximately 20% missing values and requires imputation.
- `Embarked` contains only two missing values, making most frequent imputation a reasonable approach.

![Missing Values](reports/figures/missing_values.png)

### 3.2 Target Variable Distribution

The target variable has the following distribution:

| Survival Status | Number of Passengers | Percentage |
|---|---:|---:|
| Did not survive (0) | 549 | 61.62% |
| Survived (1) | 342 | 38.38% |

The dataset is moderately imbalanced. Therefore, model evaluation does not rely exclusively on accuracy. Precision, recall, F1-score, and ROC-AUC are also considered.

![Survival Distribution](reports/figures/survival_distribution.png)

### 3.3 Numerical Features

Descriptive statistics provide an overview of the numerical variables.

| Feature | Mean | Standard Deviation | Median |
|---|---:|---:|---:|
| Age | 29.70 | 14.53 | 28.00 |
| Fare | 32.20 | 49.69 | 14.45 |
| SibSp | 0.52 | 1.10 | 0.00 |
| Parch | 0.38 | 0.81 | 0.00 |
| Pclass | 2.31 | 0.84 | 3.00 |

![Age Distribution](reports/figures/age_distribution.png)

### 3.4 Survival Analysis

Initial exploratory comparisons suggest differences in survival rates across passenger groups.

In particular, passenger sex and ticket class appear to be informative features. These observations are exploratory and do not imply causation.

**Survival rate by sex:**

![Survival by Sex](reports/figures/survival_by_sex.png)

**Survival rate by passenger class:**

![Survival by Passenger Class](reports/figures/survival_by_class.png)

### 3.5 Correlation Analysis

A correlation matrix was used to examine relationships between numerical features and identify potential patterns in the dataset.

![Correlation Matrix](reports/figures/correlation_matrix.png)

## 4. Data Preprocessing

The preprocessing pipeline was implemented using scikit-learn.

The following transformations were applied:

| Feature Type | Features | Preprocessing |
|---|---|---|
| Numerical | Age, SibSp, Parch, Fare | Median imputation and StandardScaler |
| Categorical | Pclass, Sex, Embarked | Most frequent imputation and OneHotEncoder |

Additional preprocessing steps:

- Removed `PassengerId`, `Name`, `Ticket`, and `Cabin` from the feature set.
- Separated the target variable `Survived` from input features.
- Applied stratified train-test splitting.
- Used an 80/20 train-test split with `random_state=42`.
- Fitted preprocessing transformations only on training data to prevent data leakage.

The resulting datasets contained:

| Dataset | Number of observations |
|---|---:|
| Training set | 712 |
| Test set | 179 |

For hyperparameter tuning and model selection, the original training set was further divided into training and validation subsets.

| Dataset | Number of observations |
|---|---:|
| Training subset | 569 |
| Validation set | 143 |
| Independent test set | 179 |

The independent test set was not used during hyperparameter tuning or model selection. It was reserved for the final model evaluation.

## 5. Neural Network Development

A Multilayer Perceptron (MLP) was implemented using PyTorch.

The network architecture consists of:

- Input layer
- Fully connected hidden layer with 64 neurons and ReLU activation
- Fully connected hidden layer with 32 neurons and ReLU activation
- Output layer with one neuron

The model uses:

- Loss function: `BCEWithLogitsLoss`
- Optimizer: Adam
- Activation function: ReLU
- Output interpretation: Sigmoid applied to model logits when calculating probabilities
- Initial learning rate: 0.001
- Initial training duration: 50 epochs

`BCEWithLogitsLoss` combines sigmoid activation and binary cross-entropy in a numerically stable way. Therefore, the model returns logits rather than applying a sigmoid activation in its final layer.

### 5.1 Training Loss

The training loss was monitored during neural network training to observe how the model's optimization progressed.

![Training Loss](reports/figures/training_loss.png)

## 6. Hyperparameter Tuning

Hyperparameter tuning was performed to investigate the impact of different learning rates, batch sizes, and numbers of epochs on neural network performance.

The following configurations were tested:

- Learning rates: 0.01, 0.001, 0.0001
- Batch sizes: 16, 32, 64
- Epochs: 50, 100

Models were compared using the validation dataset.

### 6.1 Hyperparameter Tuning Results

| Learning Rate | Batch Size | Epochs | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0100 | 16 | 50 | 0.8392 | 0.8478 | 0.7091 | **0.7723** | 0.8825 |
| 0.0100 | 32 | 50 | 0.8322 | 0.8298 | 0.7091 | 0.7647 | **0.8848** |
| 0.0010 | 16 | 50 | 0.8322 | 0.8298 | 0.7091 | 0.7647 | 0.8598 |
| 0.0010 | 32 | 50 | 0.8322 | 0.8444 | 0.6909 | 0.7600 | 0.8408 |
| 0.0010 | 64 | 50 | 0.8322 | 0.8444 | 0.6909 | 0.7600 | 0.8604 |
| 0.0010 | 32 | 100 | 0.8182 | 0.8085 | 0.6909 | 0.7451 | 0.8648 |
| 0.0001 | 32 | 50 | 0.7622 | 0.7234 | 0.6182 | 0.6667 | 0.8458 |

The configuration with a learning rate of 0.01, batch size of 16, and 50 epochs achieved the highest validation F1-score.

This configuration was selected for the final neural network experiment.

Increasing the number of epochs to 100 did not improve the validation F1-score.

*Note: Neural network results can vary between runs due to random initialization and stochastic training.*

## 7. Comparison with Traditional Machine Learning Models

To evaluate whether a neural network is the most suitable approach for this classification problem, it was compared with two traditional machine learning algorithms:

- Random Forest
- Support Vector Classifier (SVC)

All three approaches were compared using the same training subset and validation dataset during model selection.

### 7.1 Validation Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Neural Network | **0.8392** | **0.8478** | 0.7091 | **0.7723** | 0.8825 |
| Random Forest | 0.8042 | 0.7368 | 0.7636 | 0.7500 | 0.8705 |
| SVC | 0.8182 | 0.7636 | **0.7636** | 0.7636 | **0.8763** |

The neural network achieved the highest validation accuracy, precision, and F1-score.

Random Forest and SVC achieved higher recall than the neural network, while SVC also obtained the highest validation ROC-AUC.

These results provided an initial comparison before final evaluation on the independent test set.

## 8. Final Model Evaluation

After selecting the neural network configuration and defining the traditional machine learning models, all three models were retrained using the full training dataset.

The models were then evaluated on the independent test set containing 179 observations.

### 8.1 Final Test Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Neural Network | 0.7821 | **0.7885** | 0.5942 | 0.6777 | 0.8111 |
| Random Forest | 0.7877 | 0.7313 | 0.7101 | 0.7206 | 0.8416 |
| SVC | **0.8045** | 0.7500 | **0.7391** | **0.7445** | **0.8506** |

### 8.2 Final Neural Network Confusion Matrix

| | Predicted: 0 | Predicted: 1 |
|---|---:|---:|
| Actual: 0 | 99 | 11 |
| Actual: 1 | 28 | 41 |

The final neural network achieved 78.21% accuracy and a ROC-AUC score of 0.8111.

Although its precision was the highest among the evaluated models, its recall for the survival class was lower than that of Random Forest and SVC.

### 8.3 Final Model Comparison

![Final Model Comparison](reports/figures/final_model_comparison.png)

The SVC model achieved the best overall test performance:

- Highest accuracy: 80.45%
- Highest recall: 73.91%
- Highest F1-score: 74.45%
- Highest ROC-AUC: 85.06%

The neural network achieved the highest precision at 78.85%, but its overall F1-score was lower.

These results demonstrate that a neural network is not necessarily the best solution for every classification problem. For this dataset and experimental setup, SVC provided the strongest overall performance.

## 9. Conclusions

The project covered a complete machine learning workflow, from exploratory data analysis to final model evaluation.

The main conclusions are:

1. **Data preprocessing is essential.** Missing values, categorical variables, and numerical feature scaling were handled using a structured preprocessing pipeline.
2. **Hyperparameter tuning helped identify a better neural network configuration.** The selected configuration achieved a validation F1-score of 0.7723.
3. **Validation performance did not fully reflect test performance.** The final neural network achieved a test F1-score of 0.6777, demonstrating the importance of independent evaluation.
4. **Traditional machine learning models performed competitively.** Both Random Forest and SVC outperformed the neural network in test F1-score.
5. **SVC achieved the best overall test results.** It obtained 80.45% accuracy, 74.45% F1-score, and 85.06% ROC-AUC.

An important takeaway is that model selection should be based on independent evaluation and appropriate performance metrics rather than assuming that a more complex model will always perform better.


## 10. Project Structure

The project follows a modular structure to separate data, exploratory analysis, machine learning implementation, testing, and experiment results.

```text
titanic-survival-prediction/
│
├── data/
│   ├── raw/
│   │   └── titanic.csv
│   └── processed/
│
├── notebooks/
│   └── titanic__survival_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
│
├── reports/
│   ├── figures/
│   │   ├── missing_values.png
│   │   ├── survival_distribution.png
│   │   ├── age_distribution.png
│   │   ├── survival_by_sex.png
│   │   ├── survival_by_class.png
│   │   ├── correlation_matrix.png
│   │   ├── training_loss.png
│   │   └── final_model_comparison.png
│   │
│   ├── validation_model_comparison.csv
│   └── final_model_comparison.csv
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   └── test_model.py
│
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

### Directory Description

| Directory / File | Description |
|---|---|
| `data/raw/` | Original Titanic dataset. |
| `data/processed/` | Processed datasets generated during the workflow. |
| `notebooks/` | Jupyter notebook containing exploratory data analysis and experiments. |
| `src/` | Modular Python implementation of data loading, preprocessing, dataset handling, model architecture, training, and evaluation. |
| `reports/figures/` | Visualizations generated during EDA and model evaluation. |
| `reports/*.csv` | Validation and final model comparison results. |
| `tests/` | Unit tests for preprocessing, dataset handling, and model architecture. |
| `requirements.txt` | Python project dependencies. |
| `pytest.ini` | Pytest configuration. |
| `.gitignore` | Files and directories excluded from version control. |


## 11. Technologies

- Python
- PyTorch
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- pytest

## 12. Project Status

**Current status: Core implementation, model evaluation, and unit tests completed.**

- [x] Dataset acquisition
- [x] Data loading
- [x] Exploratory Data Analysis
- [x] EDA visualizations
- [x] Data preprocessing
- [x] Train-validation-test split
- [x] PyTorch neural network implementation
- [x] Model training and evaluation
- [x] Hyperparameter tuning
- [x] Random Forest implementation
- [x] SVC implementation
- [x] Validation model comparison
- [x] Final test evaluation
- [x] Final model comparison
- [x] Unit tests
- [x] Results documentation
- [ ] Additional experiments with random seeds
- [ ] Final GitHub repository review
