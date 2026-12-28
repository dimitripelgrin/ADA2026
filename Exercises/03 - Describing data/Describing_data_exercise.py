#!/usr/bin/env python
# coding: utf-8

# # Describing Data
# 
# ### What do you find in this notebook?
# 
# In this exercise, first, you will familiarize yourself with the Python libraries 'statsmodels' and 'SciPy' that let you do statistical analysis: calculate descriptive statistics, sample datapoints, study relationships between variables, and perform hypothesis testing. Then, second, you will work on a set of exercises that will let you practice your skills.
# 
# Here we show a couple of examples of how to do common analyses, but there are many more useful probability distributions and statistical tests. In the linked documentation, you will find complete information, and a lot more details compared to what is outlined in this notebook:
# - [statsmodels](https://www.statsmodels.org/stable/examples/index.html), [more complete documentation](https://www.statsmodels.org/stable/stats.html)
# - [SciPy](https://docs.scipy.org/doc/scipy/reference/stats.html)

# # Tutorial: How to use the libraries
# 
# - You will be working with the full US 2015 census dataset (acs2015_county_data.csv, available at https://www.kaggle.com/muonneutrino/us-census-demographic-data#acs2015_county_data.csv). Here we load it. Take some time to familiarize yourself with the contents. One row represents one county.

# In[1]:


import pandas as pd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
import seaborn as sns
import math

#load the statistical libraries
from statsmodels.stats import diagnostic
from scipy import stats


# In[2]:


data_folder = './data/'
df = pd.read_csv(data_folder + 'acs2015_county_data.csv')


# In[3]:


df.columns


# In[4]:


df.sample(10)


# - We will focus first on income per capita across counties.

# In[5]:


df['IncomePerCap'].hist(bins = 50)


# ### 1. Calculating descriptive statisctics
# 
# - Let's calculate basic descriptive statistics of the income per capita.

# In[6]:


df['IncomePerCap'].describe()


# - What distribution does the data come from? Here is how we can test the goodness of the fit.

# In[7]:


# does the data come from a normal distrbution?
diagnostic.kstest_normal(df['IncomePerCap'].values, dist = 'norm')


# - p_value < 0.05 -> we can reject the null hypothesis that the data comes from a normal distribution!

# In[8]:


#how about exponential?
diagnostic.kstest_normal(df['IncomePerCap'].values, dist = 'exp')


# - p < 0.05 -> not exponential either!

# ### 2. How to sample the data

# - Often we need to find random samples from the dataset. We can do so conveniently with pandas wrappers.

# In[9]:


#make 10 samples with replacement
sample1_counties = df.sample(n = 10, replace = True)

#make 10 samples without replacement
sample1_counties = df.sample(n = 10, replace = False)

#sometimes we want to sample in an ublanaced way, so that we upsample datapoints of certain characteristic,
#and downsample the others. this can be acieved with weights parameter
#here we sample by upsampling counties with large population
sample2_counties = df.sample(n = 10, replace = False, weights = df['TotalPop'])


# In[10]:


#on avergage, the samples in the sample produce with reveighting now have higher population, as we wanted!
print(sample1_counties['TotalPop'].mean())
print(sample2_counties['TotalPop'].mean())


# ### 3. Examining relationship between two variables

# - Is income per capita of a county correlated with the unemployment?

# In[11]:


stats.pearsonr(df['IncomePerCap'],df['Employed'])


# - There is a small (0.26), but significant (p < 0.05) positive correlation.

# In[12]:


stats.spearmanr(df['IncomePerCap'],df['Employed'])


# - Spearman rank coorrelation is also significant.

# ### 4. Hypothesis testing

# - Is income per capita higher in New York counties compared to California counties?

# In[13]:


df.loc[df['State'] == 'New York']['IncomePerCap'].mean()


# In[14]:


df.loc[df['State'] == 'California']['IncomePerCap'].mean()


# - We see that there is a ~300$ gap. Quite a lot!
# - But is it significantly higher? Let's use a t-test. This is a two-sided test for the null hypothesis that the two independent samples have identical average (expected) values. 

# In[15]:


stats.ttest_ind(df.loc[df['State'] == 'New York']['IncomePerCap'], df.loc[df['State'] == 'California']['IncomePerCap'])


# - p is not smaller than 0.05 -> we cannot reject the null hypothesis that the income is the same -> there is no significant difference

# ### 5. How to measure uncertainty
# - Now we see the importance of mesuring uncertainty and indicating it on data visualizations.
# - Visual inspection of 95% confidence intervals lets us see that the difference is not significant (the errorbars are overlapping).

# In[16]:


ax = sns.barplot(x="State", y="IncomePerCap", data=df.loc[df['State'].isin(['New York','California'])])
plt.ylim([25000,32000])


# # Exercise 1: Boosting the economy by incentivizing self-employment
# 
# Assume the biggest priority of the local government in 2018 is to increase per-capita income. To do so, the officials plan to adopt a strategy for incentivizing self-employment through a series of campaigns, educational programs, and dedicated funds.
# 
# Since it is unethical and impossible in this setting to run a controlled experiment involving citizens (e.g., fire employees and force them to self-employ), the officials have asked you, the data scientist, to establish the effect of self-employment on the economy, relying on observational data.
# 
# **A)** Using suitable methods, determine and quantify the dependency between the percentage of self-employed citizens and per capita income across all 3,212 US counties. Do citizens in counties that have a higher percentage of self-employed people earn more per capita?

# In[ ]:


### your code and or answer here ###


# **B)** The pilot program will involve all counties within a limited set of three US states. Set A includes Wisconsin, Tennessee, and  Minnesota. Quantify the dependency of per-capita income on self-employment rates across all the counties in set A.

# In[ ]:


### your code and or answer here ###


# **C)** In which state within set A is the observed effect of self-employment on per-capita income the strongest?

# In[ ]:


### your code and or answer here ###


# **D)** Set B includes New Jersey, Kansas, and Rhode Island. Repeat the analysis from steps B and C above, but now for set B. In which of the two sets A and B (if any) would you recommend incentivizing self-employment? Explain your reasoning. Hint: It is useful to add a notion of confidence to your results and explore the data visually.

# In[ ]:


### your code and or answer here ###


# # Exercise 2. Data visualization and read the stats comprehension and interpretation questions.
# 
# - As part of the quizes, two homeworks and the final exam, you will be at times asked to interpret your result based on the understanding of underlying concepts. The questions below can help you practice and get a sense of how well you understand the concepts covered in the class so far. Can you answer these questions confidently?

# ### Question 1. The yearly salaries (in thousands of CHF) of 7000 people are summarized in the following box plot. If the 20th percentile of the salaries is 110,000, how many people earn between 110,000 and 114,000?
# 
# - a) 2100
# - b) 700
# - c) 350
# - d) 70

# <img src="boxplot.png" style="width: 400px;" align="left"/>

# In[ ]:


### your code and or answer here ###


# ### Question 2. What visualizations are suitable for getting insights about the distribution of a single continuous variable?
# 
# - a) Barplot and histogram
# - b) Boxplot and histogram
# - c) Scatterplot and boxplot
# - d) Barplot, boxplot, and histogram

# In[ ]:


### your code and or answer here ###


# ### Question 3. In a new groundbreaking study, 28 out of 100 patients reported improvements after taking a new medicine. It is known that, when given a placebo, 20% of the patients report feeling better. What is the p-value assuming the null hypothesis that the probability of successful treatment in this groundbreaking study is the same as the probability of reporting feeling better under placebo, according to a one-sided binomial test? Hint: you may use the statsmodels.stats.proportion.binom_test function.
# 
# - a) 0.00034
# - b) 0.0034
# - c) 0.034
# - d) 0.34

# In[ ]:


### your code and or answer here ###


# ### Question 4. The 95% confidence interval of the average height of 1000 people using bootstrap resampling with 10000 bootstrap samples is calculated by:
# 
# - a) Sampling 1000 height values with replacement and computing the mean. This is repeated 10000 times to create a sorted list of the 10000 means. The CI is defined by the 500th and the 9500th value in sorted order.
# - b) Sampling 10000 height values without replacement and computing the mean. This is repeated 1000 times to create a sorted list of the 1000 means. The CI is defined by the 25th and the 975th value in sorted order.
# - c) Sampling 1000 height values with replacement and computing the mean. This is repeated 10000 times to create a sorted list of the 10000 means. The CI is defined by the 250th and the 9750th value in sorted order.
# - d) Sampling 1000 height values without replacement and computing the mean. This is repeated 10000 times to create a sorted list of the 10000 means. The CI is defined by the 500th and the 9500th value in sorted order.
# 
# ### Implement your bootstrapping function that you will use in the rest of the course. It should take an array and the number of iterations as inputs, and output 95% confidence intervals of the mean.

# In[ ]:


### your code and or answer here ###


# ### Question 5. A study conducted at EPFL revealed a negative Spearman’s correlation between GPA and entry-level job salary. Which of the following statements is true?
# 
# - a) There could be a positive Spearman’s correlation between GPA and entry-level job salary in every single department of EPFL.
# - b) Spearman correlation between GPA and entry-level job salary in every single department has to be positive.
# - c) Across all levels, as opposed to entry-level only, higher GPA scores are associated with higher job salaries.
# - d) We can infer that finishing EPFL with a higher GPA causes you to have a lower entry-level job salary.

# In[ ]:


### your code and or answer here ###


# ### Question 6. The average number of requests per page during a day on a large website is 200, while the median is 15. 
# 
# - a) You can assume that the distribution is heavy-tailed.
# - b) You are dealing with a left-skewed distribution.
# - c) Half of the pages get more than 200 requests.
# - d) None of the above.

# In[ ]:


### your code and or answer here ###

