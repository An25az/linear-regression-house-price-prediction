# House Price Prediction with Linear Regression (from scratch, MATLAB)

Linear regression built without any ML toolbox. The model predicts house price per unit area from the **UCI Real Estate Valuation** dataset. It is solved two ways, with the closed-form **normal equation** and with **batch gradient descent**, and the two are compared.

## What's implemented

| File | Purpose |
|---|---|
| `loadData.m` | Loads the spreadsheet, picks the features, and makes a reproducible 70/30 train/test split |
| `featureNormalize.m` | Z-score normalization (mean 0, std 1); the training-set statistics are reused for test data and new inputs |
| `normalEqn.m` | Closed-form solution `β = (XᵀX)⁻¹Xᵀy`, solved with `\` for numerical stability |
| `computeCost.m` | Mean squared error cost `J = 1/(2m) · Σ(Xβ − y)²` |
| `gradientDescent.m` | Vectorized batch gradient descent that records the cost at every iteration |
| `evaluateAccuracy.m` | Test-set mean squared error |
| `assignmentLinearR.m` | Main script: trains, evaluates, plots convergence, and predicts a new house |

**Features:** house age (years), distance to the nearest MRT station (m), number of nearby convenience stores
**Target:** price per unit area (10,000 TWD / ping)

## Results

The test split is 30% of the 414 records, with 1,500 gradient-descent iterations on normalized features.

| Method | Learning rate α | Test MSE | Predicted price* |
|---|---|---|---|
| Normal equation | n/a | **53.66** | 50.61 |
| Gradient descent | 0.1 | 53.66 | 50.61 |
| Gradient descent | 0.01 | 53.66 | 50.62 |
| Gradient descent | 0.001 | 110.70 (not converged) | 40.80 |

\*For a house that is 2 years old, 500 m from the MRT, with 8 convenience stores nearby.

**Takeaways**
- With a suitable learning rate (0.01 to 0.1), gradient descent reaches the same solution as the normal equation. With α = 0.001 it hadn't converged after 1,500 iterations.
- Feature scaling is essential here because MRT distance (hundreds to thousands) would otherwise dominate the gradient. The *training* mean and standard deviation are applied to the test data and to new inputs.
- The normal equation is simplest on a small dataset like this one. Gradient descent scales better when there are many features.

## Run it

Requires MATLAB (uses `readtable`).

```matlab
cd linear-regression-house-price-prediction
assignmentLinearR   % press Enter at each pause to move to the next part
```

## Data

Yeh, I-C. (2018). *Real Estate Valuation* [Dataset]. UCI Machine Learning Repository, CC BY 4.0.
https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set

---
Coursework for a university Machine Learning course. The course provided the script scaffolding; I wrote the algorithm implementations, ran the experiments and did the analysis.
