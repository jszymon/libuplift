"""==================================
Per quantile uplift report
==================================

:func:`libuplift.metrics.quantile_report` summarizes uplift model
performance in a table similar to scikit-learn's
``classification_report``.  Records are sorted by decreasing score and
split into quantiles (deciles by default); for each quantile the
observed uplift, i.e. the difference between success rates in the
treatment and control groups, is reported.  For a good model, uplift
should be highest in the top quantiles and decrease further down.

We compare three models on the Hillstrom dataset: a T-Learner with
logistic regression, the transformed target model with logistic
regression and an uplift decision tree.

"""

# %%
# The necessary imports
# ---------------------


import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from libuplift.datasets import fetch_Hillstrom
from libuplift.meta import TargetTransformUpliftClassifier, TLearnerUpliftClassifier
from libuplift.metrics import plot_quantile_report, quantile_report
from libuplift.tree import UpliftTreeClassifier

# %%
# Fetch and prepare data
# ----------------------

D = fetch_Hillstrom(as_frame=True)
trt = D.treatment

# encode categorical features, standardize numerical features
ct = ColumnTransformer([("ohe", OneHotEncoder(), list(D.categ_values.keys()))],
                       remainder=StandardScaler())
X = ct.fit_transform(D.data)

# keep only women's campaign
mask = ~(trt == 1)
X = X[mask]
y = D.target_visit[mask]
trt = (trt[mask] == 2)*1

X_train, X_test, y_train, y_test, trt_train, trt_test = train_test_split(
    X, y, trt, train_size=0.7, random_state=123)

# %%
# Fit the models
# --------------

models = {
    "T-Learner": TLearnerUpliftClassifier(
        base_estimator=LogisticRegression(max_iter=1000)),
    "Target transform": TargetTransformUpliftClassifier(
        base_estimator=LogisticRegression(max_iter=1000)),
    "Uplift tree": UpliftTreeClassifier(max_depth=4, min_samples_leaf=500),
}
scores = {}
for name, m in models.items():
    m.fit(X_train, y_train, trt_train, n_trt=1)
    # column 1 contains predicted uplift for the (only) treatment
    scores[name] = m.predict(X_test)[:, 1]

# %%
# Uplift in each decile
# ---------------------
#
# Passing a dict of scores prints tables for all models side by side.
# Rows are ordered from highest to lowest score; the ``overall`` row
# shows the average treatment effect on the whole test set, which is
# the same for all models.

print(quantile_report(y_test, scores, trt_test, n_trt=1))

# %%
# Plotting the report
# -------------------
#
# With ``output_dict=True`` the report is returned as a dict which
# can be plotted as a bar chart.  The dashed line marks the overall
# uplift; a good model has bars well above it in the top deciles and
# below it in the bottom ones.

report = quantile_report(y_test, scores, trt_test, n_trt=1, output_dict=True)
fig, ax = plt.subplots(figsize=(10, 5))
plot_quantile_report(report, ax=ax)
ax.set_title("Uplift in score deciles, Hillstrom (women's campaign, visit)")
fig.tight_layout()
plt.show()

# %%
# Success rates and group sizes
# -----------------------------
#
# Success rates in the control and treatment groups, as well as group
# sizes, can be displayed as well.  Here we use quintiles and two
# models.  This time scores are passed as a list with model names given
# separately.

print(quantile_report(y_test,
                      [scores["T-Learner"], scores["Target transform"]],
                      trt_test, n_trt=1, n_quantiles=5,
                      model_names=["T-Learner", "Target transform"],
                      show_outcomes=True, show_counts=True))

# %%
# Mean outcomes can be plotted as well.  Control (lighter) and
# treatment bars are shown side by side in each quantile; the dashed
# and dotted lines mark the overall control and treatment outcomes.

report5 = quantile_report(y_test,
                          [scores["T-Learner"], scores["Target transform"]],
                          trt_test, n_trt=1, n_quantiles=5,
                          model_names=["T-Learner", "Target transform"],
                          show_outcomes=True, output_dict=True)
fig, ax = plt.subplots(figsize=(10, 5))
plot_quantile_report(report5, column="outcomes", ax=ax)
ax.set_title("Mean outcomes in score quintiles")
fig.tight_layout()
plt.show()

# %%
# The tree predicts the same uplift for all records in a leaf, so
# many records have tied scores.  Quantile boundaries then fall within
# groups of tied records, so quantiles may have unequal sizes or even
# be empty (uplift is then reported as NaN).  Group counts make this
# visible.

print(quantile_report(y_test, scores["Uplift tree"], trt_test, n_trt=1,
                      show_counts=True))

# %%
# The dict can also be used for further processing:

print(report["T-Learner"]["0-10%"])
