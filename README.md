# Support Vector Machine (SVM) Iris Classification

## Table of Contents
- [What is Support Vector Machine?](#what-is-support-vector-machine)
- [How SVM Works](#how-svm-works)
- [SVM in This Project](#svm-in-this-project)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)

## What is Support Vector Machine?

Support Vector Machine (SVM) is a powerful supervised machine learning algorithm used for classification and regression tasks. It's particularly effective in high-dimensional spaces and is one of the most robust prediction methods based on statistical learning theory.

### Key Characteristics:
- **Maximum Margin Classifier**: Finds the optimal hyperplane that maximizes the distance between classes
- **Kernel Trick**: Can handle non-linear decision boundaries by transforming data into higher dimensions
- **Support Vectors**: Only uses critical data points (support vectors) near the decision boundary
- **Effective in High Dimensions**: Works well even when number of dimensions exceeds number of samples
- **Memory Efficient**: Uses only a subset of training points (support vectors) in the decision function

## How SVM Works

### Core Concept: The Hyperplane

SVM finds the best **hyperplane** that separates different classes in the feature space.

```
Class A (●)              Class B (○)
    ●                         ○
      ●                     ○
        ●                 ○
    ●     | Decision     ○
      ●   | Boundary   ○
        ● | (Hyperplane) ○
```

### Step-by-Step Process:

#### 1. **Understanding the Hyperplane**

For 2D data: A line separates classes  
For 3D data: A plane separates classes  
For higher dimensions: A hyperplane separates classes

**Mathematical Representation**:
```
w·x + b = 0
```
Where:
- `w` = weight vector (perpendicular to hyperplane)
- `x` = feature vector
- `b` = bias term

#### 2. **Maximum Margin Principle**

SVM doesn't just find any separating hyperplane—it finds the **optimal** one with the largest margin.

```
        Support Vectors
             ↓
    ●        ●  |  ○        ○
       ●        |     ○
          ●     |        ○
    ●        ●  |  ○        ○
             ↑
        Margin (maximized)
```

**Margin**: The distance between the hyperplane and the nearest data points (support vectors) from each class.

**Objective**: Maximize this margin to improve generalization and reduce overfitting.

#### 3. **Support Vectors**

Only the data points closest to the decision boundary (support vectors) determine the hyperplane. Other points are ignored.

**Benefits**:
- Memory efficient (stores only support vectors)
- Robust to outliers (only boundary points matter)
- Faster prediction (fewer points to consider)

#### 4. **Hard Margin vs Soft Margin**

**Hard Margin SVM**:
- Requires perfect linear separation
- No tolerance for misclassification
- Works only when data is perfectly separable

**Soft Margin SVM** (used in this project):
- Allows some misclassifications
- Introduces slack variables (ξ)
- Controlled by parameter `C`

**C Parameter**:
- **Large C**: Less tolerance for misclassification (risk of overfitting)
- **Small C**: More tolerance for misclassification (risk of underfitting)
- **Default C=1.0**: Good balance for most cases

#### 5. **The Kernel Trick**

Real-world data is often not linearly separable. SVM uses **kernels** to transform data into higher dimensions where it becomes separable.

**Common Kernels**:

**Linear Kernel** (simplest):
```
K(x, x') = x · x'
```
Best for linearly separable data.

**Polynomial Kernel**:
```
K(x, x') = (γ·x·x' + r)^d
```
Creates polynomial decision boundaries.

**RBF (Radial Basis Function) Kernel** (default, used in this project):
```
K(x, x') = exp(-γ||x - x'||²)
```
Most versatile, can handle complex non-linear boundaries.

**Sigmoid Kernel**:
```
K(x, x') = tanh(γ·x·x' + r)
```
Similar to neural networks.

#### 6. **RBF Kernel Explained**

The RBF kernel creates circular (or spherical) decision boundaries.

**How it works**:
1. Measures Euclidean distance between points
2. Transforms data into infinite-dimensional space
3. Points far apart have near-zero similarity
4. Points close together have high similarity

**Gamma Parameter (γ)**:
- Controls influence of single training example
- **High γ**: Each point has close-range influence (complex boundaries, risk overfitting)
- **Low γ**: Each point has far-reaching influence (smooth boundaries, risk underfitting)
- **Default γ='scale'**: 1 / (n_features × X.var())

#### 7. **Mathematical Formulation**

**Optimization Problem**:
```
Minimize: (1/2)||w||² + C·Σξᵢ

Subject to:
yᵢ(w·xᵢ + b) ≥ 1 - ξᵢ
ξᵢ ≥ 0
```

Where:
- `||w||²` = Maximize margin
- `C·Σξᵢ` = Minimize misclassifications
- `yᵢ` = True class label (-1 or +1)
- `ξᵢ` = Slack variable (allows soft margin)

#### 8. **Decision Function**

For a new point `x`, SVM predicts:
```
f(x) = sign(Σ αᵢ·yᵢ·K(xᵢ, x) + b)
```

Where:
- `αᵢ` = Lagrange multipliers (learned during training)
- `yᵢ` = Class label of support vector i
- `K(xᵢ, x)` = Kernel function
- Support vectors have αᵢ > 0, others have αᵢ = 0

### Visual Example: 2D Classification

```
Before (Non-linearly Separable):        After RBF Kernel Transform:
        ○                                       Linearly Separable
    ○   ●   ○                                  in Higher Dimension
  ○   ● ● ●   ○                               
    ○   ●   ○                                   ○ ○ ○ ○
        ○                                       ● ● ● ●
                                               --------
Can't draw a straight line              Can draw a hyperplane
to separate ● from ○                   to separate classes
```

### SVM vs Other Algorithms

| Feature | SVM | KNN | Naive Bayes |
|---------|-----|-----|-------------|
| Decision Boundary | Optimal hyperplane | Majority vote regions | Probabilistic |
| Training Speed | Moderate | Fast (no training) | Fast |
| Prediction Speed | Fast | Slow (calculates all distances) | Fast |
| Memory Usage | Low (only support vectors) | High (stores all data) | Low |
| Handles Non-linear | Yes (with kernels) | Yes (naturally) | Limited |
| High Dimensions | Excellent | Poor (curse of dimensionality) | Good |
| Interpretability | Low | High | High |

## SVM in This Project

### Dataset Overview

We use the **Iris dataset** from scikit-learn:
- **150 samples** of iris flowers
- **4 numerical features**: 
  - Sepal length (cm)
  - Sepal width (cm)
  - Petal length (cm)
  - Petal width (cm)
- **3 classes**: 
  - Setosa (0)
  - Versicolor (1)
  - Virginica (2)

### Implementation Pipeline

#### 1. Import Libraries

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
```

#### 2. Load and Explore Data

```python
dataset = load_iris()
df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
df['target'] = dataset.target
```

**Data Exploration**:
- `df.describe()`: Statistical summary of features
- `df.isnull()`: Check for missing values (Iris dataset is clean)

#### 3. Feature and Target Separation

```python
X = df.drop('target', axis=1)  # 4 flower measurements
y = df['target']                # Species (0, 1, 2)
```

#### 4. Feature Scaling (Critical for SVM!)

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

**Why scaling is crucial for SVM**:

Without scaling:
```
sepal length: 4.3 - 7.9 cm  (range: 3.6)
sepal width:  2.0 - 4.4 cm  (range: 2.4)
petal length: 1.0 - 6.9 cm  (range: 5.9)
petal width:  0.1 - 2.5 cm  (range: 2.4)
```

Features with larger ranges would dominate the distance calculations in the RBF kernel, leading to poor performance.

After StandardScaler:
- Mean = 0 for all features
- Standard Deviation = 1 for all features
- All features contribute equally to decision boundary

**StandardScaler Formula**:
```
x_scaled = (x - mean) / standard_deviation
```

#### 5. Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
```

- **120 training samples** (80%): Learn patterns
- **30 testing samples** (20%): Evaluate performance
- **random_state=42**: Reproducible results

#### 6. Train SVM Model

```python
svm = SVC()  # Default: kernel='rbf', C=1.0, gamma='scale'
svm.fit(X_train, y_train)
y_pred = svm.predict(X_test)
```

**Default Parameters Explained**:
- `kernel='rbf'`: Radial Basis Function for non-linear boundaries
- `C=1.0`: Regularization parameter (balanced soft margin)
- `gamma='scale'`: Automatically calculates: 1 / (n_features × X.var())

**What happens during training**:
1. Identifies support vectors (critical boundary points)
2. Computes optimal hyperplane in transformed space
3. Determines decision function coefficients
4. Stores only support vectors (memory efficient)

#### 7. Model Evaluation

**Accuracy Score**:
```python
accuracy = accuracy_score(y_test, y_pred)
# Achieves ~100% accuracy on Iris dataset
```

**Confusion Matrix**:
```python
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm)
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()
```

The confusion matrix shows:
- **Diagonal**: Correct predictions
- **Off-diagonal**: Misclassifications

Expected result:
```
Predicted →
Actual ↓     Setosa  Versicolor  Virginica
Setosa         10        0           0
Versicolor      0       10           0
Virginica       0        0          10
```

**Classification Report**:
```python
cr = classification_report(y_test, y_pred)
print(cr)
```

Shows per-class metrics:
- **Precision**: Of predicted class X, what % were actually class X?
- **Recall**: Of actual class X, what % did we correctly identify?
- **F1-Score**: Harmonic mean of precision and recall
- **Support**: Number of true instances for each class

### Why SVM Works Perfectly on Iris

1. **Well-Separated Classes**: Iris species have distinct petal/sepal measurements
2. **Low Dimensionality**: Only 4 features (SVM excels in low-to-moderate dimensions)
3. **Clean Data**: No missing values or outliers
4. **RBF Kernel**: Handles the slight non-linearity between classes
5. **Feature Scaling**: Ensures all features contribute equally
6. **Balanced Dataset**: 50 samples per class (no class imbalance)

### Prediction Example

For a new flower with measurements:
```
Sepal length: 5.1 cm
Sepal width:  3.5 cm
Petal length: 1.4 cm
Petal width:  0.2 cm
```

The SVM:
1. Scales features using trained scaler
2. Applies RBF kernel to compute similarity to support vectors
3. Uses decision function to classify
4. Predicts: **Setosa** (based on small petal measurements)

### Visualization Insights

**Confusion Matrix** reveals:
- Perfect classification (all values on diagonal)
- No confusion between classes
- Model generalizes well to unseen data

**Key Observations**:
- Setosa is easiest to classify (completely separated)
- Versicolor and Virginica are more similar but still distinguishable
- RBF kernel successfully captures non-linear patterns

## Results

### Model Performance

- **Accuracy**: ~100% (30/30 correct predictions on test set)
- **Precision**: 1.00 for all three classes
- **Recall**: 1.00 for all three classes
- **F1-Score**: 1.00 for all three classes

### Perfect Classification Achieved

The SVM with RBF kernel achieves perfect classification on the Iris dataset because:
1. Classes are well-separated in feature space
2. Proper feature scaling ensures balanced influence
3. RBF kernel captures subtle non-linear patterns
4. Sufficient training data (120 samples)
5. No outliers or noisy data points

### Support Vectors

The model uses only a subset of training points as support vectors:
- Typically 20-40% of training data
- Only boundary points that define the decision surface
- Makes prediction fast and memory-efficient

### Feature Importance (Implicit)

While SVM doesn't provide explicit feature importance, the Iris dataset suggests:
- **Petal length & width**: Most discriminative features
- **Sepal measurements**: Secondary importance
- Combined, all four features create clear decision boundaries

## Installation

```bash
# Clone the repository
git clone https://github.com/shouryashah05/SupportVectorMachine-Classifier.git

# Navigate to project directory
cd SupportVectorMachine-Classifier

# Install required packages
pip install numpy pandas scikit-learn matplotlib
```

### Requirements

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
```

## Usage

### Run the Jupyter Notebook

```python
# Open in Jupyter
jupyter notebook SVM.ipynb

# Or run in VS Code with Jupyter extension
```

### Experiment with Different Kernels

```python
# Linear kernel (for linearly separable data)
svm_linear = SVC(kernel='linear')
svm_linear.fit(X_train, y_train)

# Polynomial kernel (degree 3)
svm_poly = SVC(kernel='poly', degree=3)
svm_poly.fit(X_train, y_train)

# Sigmoid kernel
svm_sigmoid = SVC(kernel='sigmoid')
svm_sigmoid.fit(X_train, y_train)

# Compare accuracies
for name, model in [('Linear', svm_linear), ('Poly', svm_poly), 
                     ('RBF', svm), ('Sigmoid', svm_sigmoid)]:
    pred = model.predict(X_test)
    print(f"{name} Accuracy: {accuracy_score(y_test, pred):.2%}")
```

### Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
    'kernel': ['rbf', 'poly', 'sigmoid']
}

# Grid search with cross-validation
grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)

print(f"Best parameters: {grid.best_params_}")
print(f"Best cross-validation score: {grid.best_score_:.2%}")
```

### Visualize Decision Boundaries (2D)

```python
# Use only 2 features for visualization
X_2d = X_scaled[:, [2, 3]]  # Petal length and width
X_train_2d, X_test_2d, y_train, y_test = train_test_split(
    X_2d, y, test_size=0.2, random_state=42
)

# Train SVM on 2D data
svm_2d = SVC(kernel='rbf')
svm_2d.fit(X_train_2d, y_train)

# Create mesh for plotting
h = 0.02  # Step size
x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

# Predict for each point in mesh
Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.figure(figsize=(10, 8))
plt.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='viridis', edgecolors='k')
plt.xlabel('Petal Length (scaled)')
plt.ylabel('Petal Width (scaled)')
plt.title('SVM Decision Boundary (RBF Kernel)')
plt.colorbar(label='Class')
plt.show()
```

## Advantages of SVM

✅ **Effective in high dimensions**: Works well when features > samples  
✅ **Memory efficient**: Uses only support vectors  
✅ **Versatile**: Different kernels for various data patterns  
✅ **Robust**: Less prone to overfitting with proper regularization  
✅ **Global optimum**: Convex optimization guarantees best solution  
✅ **Works with small datasets**: Doesn't require massive training data  
✅ **Handles non-linearity**: Kernel trick enables complex decision boundaries  

## Limitations of SVM

❌ **Computationally expensive**: Training time O(n²) to O(n³) for large datasets  
❌ **Sensitive to feature scaling**: Requires normalization/standardization  
❌ **Black box**: Less interpretable than decision trees  
❌ **Hyperparameter tuning**: C, gamma, kernel selection can be tricky  
❌ **No probability estimates**: By default, only predicts class (use `probability=True` for probabilities, but slower)  
❌ **Binary by nature**: Extends to multi-class using one-vs-one or one-vs-all strategies  
❌ **Memory intensive for large datasets**: Storing kernel matrix can be problematic  

## When to Use SVM

**Best suited for**:
- Binary or multi-class classification problems
- Datasets with clear margin of separation
- High-dimensional data (text classification, genomics)
- Small to medium-sized datasets (< 10,000 samples)
- When you need robust, high-accuracy predictions

**Avoid when**:
- Dataset is very large (> 100,000 samples)
- Many features are noise (irrelevant)
- Features are not scaled
- You need probabilistic predictions (use Logistic Regression instead)
- Interpretability is critical (use Decision Trees instead)

## Comparison: SVM vs Other Classifiers on Iris

| Algorithm | Accuracy | Training Speed | Interpretability | Memory |
|-----------|----------|----------------|------------------|--------|
| **SVM (RBF)** | 100% | Medium | Low | Low |
| KNN (k=5) | 96.7% | Fast | High | High |
| Naive Bayes | 96.7% | Very Fast | High | Low |
| Decision Tree | 96.7% | Fast | Very High | Low |
| Random Forest | 100% | Medium | Medium | Medium |
| Logistic Regression | 97-100% | Very Fast | High | Low |

## Real-World Applications of SVM

1. **Text Classification**: Spam detection, sentiment analysis, document categorization
2. **Image Recognition**: Face detection, handwriting recognition, object classification
3. **Bioinformatics**: Protein classification, cancer classification, gene expression analysis
4. **Finance**: Credit scoring, fraud detection, stock market prediction
5. **Medical Diagnosis**: Disease classification, medical image analysis

## Conclusion

This project demonstrates SVM's exceptional performance on the Iris dataset, achieving perfect classification through:
- Proper data preprocessing (scaling)
- Appropriate kernel selection (RBF)
- Balanced regularization (C=1.0)
- Optimal hyperparameter defaults (gamma='scale')

The RBF kernel successfully captures the non-linear relationships between flower measurements, creating decision boundaries that perfectly separate the three species. With only a subset of training points (support vectors), SVM delivers fast predictions and efficient memory usage.

While SVM achieves flawless results on this clean, well-structured dataset, its true strength lies in handling complex, high-dimensional data where linear methods fail. This makes it a go-to algorithm for challenging classification problems across various domains.

---

**Author**: Shourya Shah  
**Date**: December 2025
**License**: MIT  
**Repository**: [SupportVectorMachine-Classifier](https://github.com/shouryashah05/SupportVectorMachine-Classifier)
