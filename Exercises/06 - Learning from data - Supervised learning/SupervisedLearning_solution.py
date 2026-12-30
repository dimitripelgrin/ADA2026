#!/usr/bin/env python
# coding: utf-8

# # Applied Machine Learning with Scikit Learn
# 
# ### Libraries
# 
# - [scikit-learn](http://scikit-learn.org/stable/)
# - pandas
# - matplotlib
# 
# In this exercise we will learn how to use scikit-learn to train linear regression, K-NN and logistic regression models.

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
# from sklearn.preprocessing import OneHotEncoder
# from pandas.plotting import scatter_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, auc, roc_curve
# import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')


# # Linear Regression: Predicting sales from ads expense
# 
# <img src="img/ada_ads.jpg" width="300">

# Let's import the dataset:

# In[2]:


data = pd.read_csv('data/Advertising.csv', index_col=0)
data.head()


# What are the **features**?
# - TV: advertising dollars spent on TV for a single product in a given market (in thousands of dollars)
# - Radio: advertising dollars spent on Radio
# - Newspaper: advertising dollars spent on Newspaper
# 
# What is the **response**?
# - Sales: sales of a single product in a given market (in thousands of units)

# In[3]:


data.shape


# Visualize the relationship between the features and the response

# In[4]:


fig, axs = plt.subplots(1, 3, sharey=True)
data.plot(kind='scatter', x='TV', y='sales', ax=axs[0], figsize=(16, 5), grid=True)
data.plot(kind='scatter', x='radio', y='sales', ax=axs[1], grid=True)
data.plot(kind='scatter', x='newspaper', y='sales', ax=axs[2], grid=True)


# ## Estimating ("Learning") Model Coefficients
# 
# Generally speaking, coefficients are estimated using the **least squares criterion**, which means we find the line (mathematically) which minimizes the **sum of squared residuals** (or "sum of squared errors"):

# <img src="img/estimating_coefficients.png">

# What elements are present in the diagram?
# - The black dots are the **observed values** of x and y.
# - The blue line is our **least squares line**.
# - The red lines are the **residuals**, which are the distances between the observed values and the least squares line.
# 
# How do the model coefficients relate to the least squares line?
# - $\beta_0$ is the **intercept** (the value of $y$ when $x$=0)
# - $\beta_1$ is the **slope** (the change in $y$ divided by change in $x$)
# 
# Here is a graphical depiction:

# <img src="img/slope_intercept.png">

# ## Hands on!
# Let's create the feature matrix and the class vector (X and y):

# In[5]:


feature_cols = ['TV', 'radio', 'newspaper']
X = data[feature_cols]
y = data.sales

X.describe()


# **Scikit-learn** provides an easy way to train the model:

# In[6]:


lin_reg = LinearRegression()  # create the model
lin_reg.fit(X, y)  # train it


# Back to the theory! Let's see what the formula looks like:

# In[7]:


for f in range(len(feature_cols)):
    print("{0} * {1} + ".format(lin_reg.coef_[f], feature_cols[f]))
print(lin_reg.intercept_)


# 
# 
# $$y = \beta_0 + \beta_1  \times TV + \beta_2  \times radio + \beta_3  \times newspaper$$
# $$y = 2.938 + 0.045 \times TV + 0.18  \times radio + -0.001  \times newspaper$$

# Let's plot the predictions and the original values:

# In[8]:


lr = LinearRegression()

# cross_val_predict returns an array of the same size as `y` where each entry
# is a prediction obtained by cross validation:
predicted = cross_val_predict(lr, X, y, cv=5)

# Plot the results
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(y, predicted, edgecolors=(0, 0, 0))
ax.plot([min(y), max(y)], [min(y), max(y)], 'r--', lw=4)
ax.set_xlabel('Original')
ax.set_ylabel('Predicted')
plt.show()


# Cross validation? What is that?
# https://en.wikipedia.org/wiki/Cross-validation_(statistics)

# Print the MSE:

# In[9]:


mean_squared_error(y, predicted)


# ## Regularization

# In our dataset, we have only 3 features, but 200 records, which is enough for learning a good linear model. But what if we had much fewer records, say, 5?

# In[10]:


X = X[:5]
y = y[:5]


# In[11]:


lr = LinearRegression()

predicted = cross_val_predict(lr, X, y, cv=5)

# Plot the results
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(y, predicted, edgecolors=(0, 0, 0))
ax.plot([min(y), max(y)], [min(y), max(y)], 'r--', lw=4)
ax.set_xlabel('Original')
ax.set_ylabel('Predicted')
plt.show()


# In[12]:


mean_squared_error(y, predicted)


# **Problem**: The model remembers the training records (overfitting).
# 
# **Solution**: Regularization
# 
# Regularization refers to methods that help to reduce overfitting. Let's try Ridge Regression, which puts a penalty on large weights $\beta_i$ and forces them to be smaller in magnitude. This reduces the complexity of the model.

# In[13]:


ridge = Ridge(alpha=6)

# cross_val_predict returns an array of the same size as `y` where each entry
# is a prediction obtained by cross validation:
predicted_r = cross_val_predict(ridge, X, y, cv=5)

fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(y, predicted_r, edgecolors=(0, 0, 0))
ax.plot([min(y), max(y)], [min(y), max(y)], 'r--', lw=4)
ax.set_xlabel('Original')
ax.set_ylabel('Predicted')
plt.show()


# In[14]:


mean_squared_error(y, predicted_r)


# -------
# # Predicting Titanic survival with Logistic Regression
# 
# Let's use the data obtained by the _Encyclopedia Titanica_ to predict if a passenger survived the Titanic disaster.
# 
# <img src="img/titanic.jpg" width="600">

# Let's import the dataset:

# In[15]:


titanic = pd.read_excel('data/titanic.xls')
titanic.head(5)


# What are the **features**?
# - name: Name of the passenger
# - sex: Male or Female
# - age: Age in years
# - sibsp: # of siblings / spouses aboard the Titanic
# - parch: # of parents / children aboard the Titanic
# - ticket: Ticket number
# - fare: Ticket price
# - cabin: Cabin number
# - embarked: Port of Embarkation
# 
# What is the **response**?
# - survived: whether the passenger survived the disaster or not

# In[16]:


dead = titanic[titanic['survived']==0]
survived = titanic[titanic['survived']==1]

print("Survived {0}, Dead {1}".format(len(survived), len(dead)))
print("Survived {:.2%}".format(len(survived)/len(titanic)))


# Specify the columns to use as features:

# In[17]:


titanic_features = ['sex', 'age', 'sibsp', 'parch', 'fare']


# For the sake of this execise, we can assume the other features (name, cabin number, embarked) are not predictive.

# ### Let's prepare the feature vector for the training
# 
# The dataset contains one categorical variable: sex (male|female)
# 
# We need to convert it to a numerical variable. Pandas offers the method *get_dummies* that takes care of this:

# In[18]:


# The features vector
X = pd.get_dummies(titanic[titanic_features])
X.head()


# The categorical feature _sex_ is converted in 2 boolean features.
# 
# Titanic sank in 1912: it was a lot of time ago! Some data may be missing. Let's check if there are undefined values.

# In[19]:


len(X[X.isna().any(axis=1)])


# Let's try to fix the data with a basic imputation method: replacing the missing values with the mean.
# 
# More info: https://en.wikipedia.org/wiki/Imputation_(statistics)

# In[20]:


X = X.fillna(X.mean())

len(X[X.isna().any(axis=1)])


# The label used for the traning:

# In[21]:


y = titanic['survived']


# Let's train the model ...

# In[22]:


logistic = LogisticRegression(solver='lbfgs')


# ... and evaluate the precison/recall with a cross validation (10 splits).

# In[23]:


precision = cross_val_score(logistic, X, y, cv=10, scoring="precision")
recall = cross_val_score(logistic, X, y, cv=10, scoring="recall")

# Precision: avoid false positives
print("Precision: %0.2f (+/- %0.2f)" % (precision.mean(), precision.std() * 2))
# Recall: avoid false negatives
print("Recall: %0.2f (+/- %0.2f)" % (recall.mean(), recall.std() * 2))


# Logistic regression uses a threshold on the probability to decide at which class to assign a prediction. In some cases, we are interested to understand how the model behaves at different levels of this threshold.
# 
# Let's give a look at the ROC curve!
# https://en.wikipedia.org/wiki/Receiver_operating_characteristic

# In[24]:


# Predict the probabilities with a cross validationn
y_pred = cross_val_predict(logistic, X, y, cv=10, method="predict_proba")
# Compute the False Positive Rate and True Positive Rate
fpr, tpr, _ = roc_curve(y, y_pred[:, 1])
# Compute the area under the fpt-tpf curve
auc_score = auc(fpr, tpr)


# ... and plot the result:

# In[25]:


plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1],'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Area = {:.5f}".format(auc_score));


# ### Explore the model output
# 
# Let's train on the full dataset:

# In[26]:


logistic = LogisticRegression(solver='lbfgs')
logistic.fit(X.values, y)


# Of course, since we trained the whole dataset, we don't have new samples to predict, but we can predict the outcome and the relative probability for some artificial samples. Would you have survived?
# 
# Remember the features:

# In[27]:


X.columns


# Would a man, 25 years old without relative onboard, and with a fare of 100 survive?

# In[28]:


test = [25, 0, 0, 100, 0, 1]
"YES" if logistic.predict([test])[0] > 0 else "NO"


# What is the probability distribution behind this prediction?

# In[29]:


logistic.predict_proba([test])


# What about a woman, 35 years old, alone onboard and with the same fare?

# In[30]:


test = [35, 0, 0, 100, 1, 0]
"YES" if logistic.predict([test])[0] > 0 else "NO"

print(logistic.predict_proba([test])[0])


# ---------
# 
# # Overview on K-NN
# 
# Let's create some complex shapes to observe how K-NN behaves.

# In[31]:


from sklearn.datasets import make_moons, make_gaussian_quantiles
from sklearn.model_selection import train_test_split

X_moons, y_moons = make_moons(500, noise=0.2, random_state=0)
X_circles, y_circles = make_gaussian_quantiles(n_samples=100, random_state=0)


fig, axs = plt.subplots(1, 2, figsize=(9,4))

axs[0].scatter(X_moons[:,0], X_moons[:,1], c=y_moons)
axs[0].set_title('Moon Data')

axs[1].scatter(X_circles[:,0], X_circles[:,1], c=y_circles)
axs[1].set_title('Circles')


# Plotting function to predict the class of different areas of the features space.

# In[32]:


# Plotting helper 
# Source: https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html
from matplotlib.colors import ListedColormap

def plot_prediction(model, X, y, ax, K):
    # step size in the mesh
    h = .02
    # Create color maps
    cmap_light = ListedColormap(['orange', 'cyan', 'cornflowerblue'])
    cmap_bold = ListedColormap(['darkorange', 'c', 'darkblue'])

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])

    # Put the result into a color plot
    Z = Z.reshape(xx.shape)
    ax.pcolormesh(xx, yy, Z, cmap=cmap_light, shading='auto')

    # Plot also the training points
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold,
                edgecolor='k', s=20)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_title("K = {}".format(K))


# Create the models for both dataset with K=1 and K=15.

# In[33]:


# K = 1
clf_moons_1 = KNeighborsClassifier(1)
clf_moons_1.fit(X_moons, y_moons)
clf_circles_1 = KNeighborsClassifier(1)
clf_circles_1.fit(X_circles, y_circles)

# K = 15
clf_moons_15 = KNeighborsClassifier(15)
clf_moons_15.fit(X_moons, y_moons)
clf_circles_15 = KNeighborsClassifier(15)
clf_circles_15.fit(X_circles, y_circles)


# In[34]:


fig, axs = plt.subplots(2, 2, figsize=(12,9))

plot_prediction(clf_moons_1, X_moons, y_moons, axs[0][0], 1)
plot_prediction(clf_circles_1, X_circles, y_circles, axs[0][1], 1)

plot_prediction(clf_moons_15, X_moons, y_moons, axs[1][0], 15)
plot_prediction(clf_circles_15, X_circles, y_circles, axs[1][1], 15)


# -------
# # Exercises
# 
# 

# ### Question 1: Which of the following classification models fulfills all three characteristics: i) it is the quickest to train, ii) it is able to handle complex decision boundaries, and iii) it doesn’t require additional retraining to make predictions that take into account freshly obtained data points?
# 
#  - a) logistic regression
#  - **b) k nearest neighbors**
#  - c) random forest
#  - d) deep neural network
#  
# Answer: b)

# ### Question 2: A logistic regression model...
# 
#  - a) is trained by minimizing the least-squares error
#  - **b) makes predictions in the range [0,1]**
#  - c) makes predictions in the range [0,+inf] 
#  - d) Can perfectly separate white from gray dots as a linear function of x = [x1, x2]  when x1, x2 ∈ {0, 1} and y = x1 XOR x2, as in the following picture: 
# 
# <img src="img/q4.png" width="250">
# 
# Answer: b)

# ### Question 4: Train a Random Forest model to predict the if a passenger of Titanic survived.
# 
# - Use random forest classifier with max tree depth of 3 (and random_state=0)
# - Train the classifier by variating the number of trees from 1 to 20 (N)
# - For each step estimate precision/recall with cross validation (10-folds)
# - Plot 2 curves for different values of N

# In[35]:


# Load the data
titanic = pd.read_excel('data/titanic.xls')
titanic_features = ['sex', 'age', 'sibsp', 'parch', 'fare']
X = pd.get_dummies(titanic[titanic_features])
X = X.fillna(X.mean())
y = titanic['survived']


# In[36]:


from sklearn.ensemble import RandomForestClassifier

number_trees = [n for n in range(1, 21)]
precision_scores = []
recalls_scores = []


for nt in number_trees:
    clf = RandomForestClassifier(max_depth=3, random_state=0, n_estimators=nt)
    clf.fit(X, y)
    precision = cross_val_score(clf, X, y, cv=10, scoring="precision")
    precision_scores.append(precision.mean())
    recall = cross_val_score(clf, X, y, cv=10, scoring="recall")
    recalls_scores.append(recall.mean())


# In[37]:


fig, ax = plt.subplots(1, figsize=(6,4))

ax.plot(number_trees, precision_scores, label="Precision")
ax.plot(number_trees, recalls_scores, label="Recall")

ax.set_ylabel("Score value")
ax.set_xlabel("Number of trees")
ax.legend()

