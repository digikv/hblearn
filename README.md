# hblearn

Machine learning basics for [Harbour](https://harbour.github.io/), like scikit-learn of
Python: regression, decision trees and random forests, groups of similar records (k-means),
principal components (PCA), with the same `Fit()` / `Predict()` / `Score()` for every model.

<img src="doc/groups.png" width="100%">

## Why

Harbour applications hold the history of customers, invoices, payments and stock: exactly
the data machine learning works on. Which customers are alike? Who will pay late? What decides
it? hblearn answers in the program itself, without Python on the side, and a decision tree
answers with rules a person can read:

```harbour
o := HLTree():New( "class", 3 ):Fit( aRows, aLate, { "TURNOVER", "INVOICES", "DAYS_LATE", "COMPLAINTS", "YEARS" } )
? o:ToText()
```
```
|--- DAYS_LATE <= 17.52
|   |--- class: on time  (248 of 248)
...
|--- DAYS_LATE >  17.52
|   |--- COMPLAINTS >  2.50
|   |   |--- class: late  (95 of 96)
```

## Build and use

hblearn uses [hbnumpy](https://github.com/digikv/hbnumpy), so clone both side by side:

```
git clone https://github.com/digikv/hbnumpy
git clone https://github.com/digikv/hblearn
cd hbnumpy && hbmk2 hbnumpy.hbp && cd ..
cd hblearn && hbmk2 hblearn.hbp && cd ..
hbmk2 myprog.prg hblearn\hblearn.hbc          (hbnumpy.hbc is included by it)
```

Tested with Harbour 3.2 on Windows (MinGW, MSVC 64-bit) and Linux (gcc 32 / 64-bit).

## Data

`X` is an array of rows (`{ { 120, 3, 0 }, { 80, 7, 1 }, ... }`), an hbnumpy matrix, or an
[hbframe](https://github.com/digikv/hbframe) table; for a table `aCols` names the columns
(default: all numeric ones). Logical values count as 1 / 0; texts are turned into 0 / 1
columns by `HL_OneHot()`. `y` is an array: classes (texts, numbers, logicals) or numbers.
`aCols` given with arrays names the features (used by `ToText()`).

## Models

| Class | Like scikit-learn | For |
|---|---|---|
| `HLLinear():New( [ nAlpha ] )` | `LinearRegression`, `Ridge` | a number from other numbers; `aCoef`, `nIntercept` |
| `HLLogistic():New( [ nC ] )` | `LogisticRegression` | probability of a class; one model per class (one against the rest) |
| `HLTree():New( cTask, [ nMaxDepth ], [ nMinLeaf ] )` | `DecisionTreeClassifier` / `Regressor` | rules; `cTask` `"class"` or `"reg"`; `ToText()`, `aImportance` |
| `HLForest():New( cTask, [ nTrees ], [ nMaxDepth ] )` | `RandomForestClassifier` / `Regressor` | many trees on random samples: more accurate than one tree |
| `HLKMeans():New( nK, [ nSeed ] )` | `KMeans` | groups of similar rows; `aLabels`, `aCenters`, `nInertia` |
| `HLPCA():New( [ nComponents ] )` | `PCA` | fewer columns that keep most of the differences; `aRatio` |
| `HLScaler():New()` | `StandardScaler` | every column to mean 0, deviation 1 (before k-means, PCA) |

| Method | |
|---|---|
| `:Fit( X, y [, aCols ] )` | learn (k-means, PCA, scaler: `:Fit( X [, aCols ] )`); returns the model |
| `:Predict( X )` | class or value of each row; k-means: the group |
| `:PredictProba( X )` | logistic, tree, forest: rows of probabilities, columns as in `:aClasses` |
| `:Score( X, y )` | share of right classes, or R² for numbers |
| `:Transform( X )`, `:Inverse( X )` | PCA and scaler |

## Functions

| | |
|---|---|
| `HL_TrainTestSplit( X, y [, nTest [, nSeed ] ] )` | `{ Xtrain, Xtest, ytrain, ytest }`; `nTest` a part (0.25) or a number of rows |
| `HL_CrossVal( bNewModel, X, y [, nFolds [, nSeed ] ] )` | the score of each fold: `HL_CrossVal( {\|\| HLTree():New( "class", 3 ) }, X, y, 5 )` |
| `HL_Accuracy`, `HL_Confusion`, `HL_Report( aTrue, aPred )` | classes: share right, confusion matrix, precision / recall / F1 |
| `HL_R2`, `HL_MAE`, `HL_RMSE( aTrue, aPred )` | numbers |
| `HL_Silhouette( X, aLabels )` | how well groups are separated, -1..1 (to choose `nK`) |
| `HL_OneHot( aValues [, cPrefix ] )` | `{ aNames, aRows }` of 0 / 1 columns |

Random choices (k-means starts, forest samples, the split) use hblearn's own generator, so a
seed gives the same result on every platform and Harbour version.

## Checked against scikit-learn

On the Iris data (`tests/iris.csv`, 150 flowers): PCA explains 92.46 / 5.31 / 1.71 / 0.52 % of
the variance, `KMeans( 3 )` reaches inertia 78.851 and silhouette 0.553, a tree of depth 2
splits at petal length 2.45 and petal width 1.75 with 96 % right, all as scikit-learn.

## Speed

The heavy loops (growing trees, k-means, silhouette, the logistic gradient) are in C
(`hlcore.c`), as in scikit-learn (Cython). 10,000 rows of 8 columns, 32-bit MinGW: a tree
0.1 s, a forest of 100 trees 1.4 s, k-means (5 groups, 10 starts) 0.3 s, logistic regression
0.1 s, PCA 0.15 s.

## Example

`tests/demo.prg`: 600 customers are put in groups by k-means, a tree and a forest learn who
pays late (97 % right on customers they did not see), PCA draws the groups with
[hbplot](https://github.com/digikv/hbplot) (the picture above).

## Tests

```
cd tests
hbmk2 test.prg && test                                 41 checks
hbmk2 demo.prg ../../hbplot/hbplot.hbc && demo         with hbplot next to hblearn
```

## License

The same license as Harbour: GPL 2 or later, with the Harbour exception, which allows linking
into programs under any license (see `LICENSE.txt`). `tests/iris.csv`: the Iris data of
R. A. Fisher (1936), from the UCI Machine Learning Repository, with the two corrections that
scikit-learn uses (rows 35 and 38).

## Support

This library is developed in my spare time. If it helps you in your work, a voluntary donation to support further development is warmly appreciated:

- **PayPal:** `digikv@yahoo.com` ([donate](https://www.paypal.com/donate/?business=digikv%40yahoo.com&currency_code=EUR))
