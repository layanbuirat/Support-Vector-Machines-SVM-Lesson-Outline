# Support Vector Machines (SVM) Lesson Outline

Support Vector Machines (SVM) is a powerful algorithm for classification which also finds the best boundary. This lesson covers the following topics:

- Minimizing distances
- Error functions and the use of the Perceptron algorithm
- The C parameter
- Polynomial Kernel
- RBF Kernel
- SVMs in sklearn

At a high level, SVM is still about "splitting" the data with a line, but it adds margins into the equation as a tool to further improve the accuracy of the training model. We will learn several tricks, errors, and strategies to maximize these margins.

---

## Learning Objectives

By the end of this lesson, you should be able to:

- Train a Support Vector Machine to separate data linearly.
- Use Kernel Methods to train SVMs on data that is not linearly separable.

---

## The Art of Splitting Data in Two

When drawing a line to separate two classes, the goal is to find the boundary that is as far away from the points as possible. This is the core concept of the Maximum Margin Classifier.

### Quiz Question
Which line better separates the points?
- **Solution:** The line with a wider margin is better. An SVM finds the line that maximizes the distance to the closest points from each class.

---

## Perceptron Algorithm & Error Functions

The perceptron algorithm can be seen as minimizing an error function. This error measures the sum of the distances of misclassified points to the boundary.

The error for a point is calculated as `|Wx + b|`, where `Wx + b = 0` is the equation of the line.

### Quiz Question
Why is the absolute value needed in the Perceptron error calculation?

---

## SVM Algorithm & Error Functions

The SVM algorithm introduces two additional lines to create a margin:
- `Wx + b = 1`
- `Wx + b = -1`

The error function now has two components:

1.  **Classification Error:** Points that are misclassified or lie within the margin are "punished" based on their distance from the margin boundaries.
2.  **Margin Error:** This encourages a wide margin. The margin error is `|W|^2`. A larger margin results in a smaller error, and vice versa.

The **total SVM error** is the sum of the classification error and the margin error. This is minimized using gradient descent.

---

## The C Parameter

The C parameter provides flexibility by attaching a constant to the classification error.

- **Large C:** The error is dominated by the classification error. The model focuses on correctly classifying all points, which may result in a small margin and potential overfitting.
- **Small C:** The error is dominated by the margin error. The model focuses on a wide margin, which may result in some misclassifications.

### Quiz Question
What is true about the C parameter?

---

## The Kernel Trick

Sometimes a line is not sufficient to separate data. The Kernel Trick allows SVMs to find non-linear boundaries by projecting data into a higher-dimensional space where it becomes linearly separable.

### When to use a polynomial solution?
- [ ] When the points can be divided vertically
- [ ] When the points can be divided horizontally
- [x] When the points cannot be divided by a straight line

### Which equation could come to our rescue?
For a dataset with points forming an inner circle (blue) and an outer ring (red), the equation `x² + y²` can separate them.

| Point | x + y | xy | x² + y² |
| :--- | :--- | :--- | :--- |
| (-3,-3) | -6 | 9 | 18 |
| (3,-3) | 0 | -9 | 18 |
| (-3,3) | 0 | -9 | 18 |
| (3,3) | 6 | 9 | 18 |
| (-1,-1) | -2 | 1 | 2 |
| (1,-1) | 0 | -1 | 2 |
| (-1,1) | 0 | -1 | 2 |
| (1,1) | 2 | 1 | 2 |

- **Quiz:** Which equation could come to our rescue?
    - [ ] x + y
    - [ ] xy
    - [x] x² + y²

---

## Polynomial Kernel

A polynomial kernel expands the feature space to include combinations like `x²`, `xy`, and `y²`. This allows us to create non-linear boundaries such as circles, parabolas, and hyperbolas.

The degree of the polynomial is a hyperparameter that can be tuned.

---

## Radial Basis Functions (RBF) Kernel

The RBF kernel builds a "mountain" (a radial basis function) on top of every point. By finding the right combination (weights) of these mountains, a plane can separate the lifted points. When projected back down, this plane creates complex, non-linear boundaries in the original space.

### Quiz Question
When drawing a graph using radial basis functions, the 'mountain peaks' should be located where?
- [x] Directly over the points
- [ ] Between the points

---

## The Gamma Parameter in RBF Kernel

Gamma (`γ`) is a hyperparameter that controls the width of the RBF "mountains." It is defined as `γ = 1 / (2σ²)`.

- **Large Gamma (γ):** Corresponds to a small sigma (`σ`), creating narrow, pointy mountains. This can lead to overfitting.
- **Small Gamma (γ):** Corresponds to a large sigma (`σ`), creating wide, smooth mountains. This can lead to underfitting.

### Quiz Question
Which of the following are true about 'Gamma'?
- [ ] if gamma is large, then sigma is large, so the curve is narrow.
- [ ] If gamma is small, then sigma is small, and the curve is wide.
- [x] If gamma is small, then sigma is large, and the curve is wide.
- [x] if gamma is large, then sigma is small, so the curve is narrow.

---

## Support Vector Machines in Scikit-learn

You can build an SVM model using scikit-learn's `SVC` class.

### Basic Workflow

```python
from sklearn.svm import SVC

# 1. Build a model
model = SVC()

# 2. Fit the model to the data
model.fit(X, y)

# 3. Predict using the model
y_pred = model.predict(X)

# 4. Calculate accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y, y_pred)
```

### Common Hyperparameters

- `C`: The regularization parameter.
- `kernel`: Specifies the kernel type to be used ('linear', 'poly', 'rbf').
- `degree`: Degree of the polynomial kernel function.
- `gamma`: Kernel coefficient for 'rbf', 'poly' and 'sigmoid'.

### Quiz Example
You are given a dataset and must find an SVM model that achieves 100% accuracy by tuning the hyperparameters.

---

## Key Terms

| Term | Definition |
| :--- | :--- |
| **C** | A hyperparameter that controls the trade-off between a wide margin and misclassification. A large C focuses on classification; a small C focuses on a wide margin. |
| **Classification Error** | An error in prediction caused by a false negative or false positive response. |
| **Error Function** | In SVM, the total error is `Classification Error + Margin Error`. |
| **Gamma (γ)** | A hyperparameter for the RBF kernel that controls the width of the influence of a single training example. |
| **Kernel Trick** | A method to transform data into higher dimensions to make it linearly separable, without explicitly computing the new coordinates. |
| **Margin Error** | The error term that encourages a wide margin, calculated as `|W|²`. |
| **Polynomial Kernel** | A kernel function that allows the learning of non-linear models by raising the feature space to a given degree. |
| **RBF** | Radial Basis Function; a kernel function that maps points to a higher-dimensional space, creating "mountains" over each point. |

---

## Resources

- **[Support Vector machine described in a textbook (page 337)](link-to-textbook)** - The chapter discusses the support vector machine (SVM) algorithm and explains why it is often considered one of the best “out of the box” classifiers.
- **[The Wikipedia page related to SVMs](link-to-wikipedia)** - Wikipedia goes into depth on how and why SVMs are one of the most robust prediction methods, based on statistical learning frameworks.
- **[The derivation of SVMs from Stanford's CS229 notes.](link-to-stanford-notes)** - Starting on page 11, Andrew Ng talks about margins, the optimal margin classifier, and kernels.
