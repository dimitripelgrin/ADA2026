#!/usr/bin/env python
# coding: utf-8

# ## Data from World Happiness Report
# 
# The World Happiness Report is an annual publication of the United Nations Sustainable Development Solutions Network. It contains articles, and rankings of national happiness based on respondent ratings of their own lives, which the report also correlates with various life factors.
# 
# In this notebook we will explore the happiness of different countries and the features associated.
# The datasets that we will use are available in *Data*: **happiness2020.pkl** and **countries_info.csv**.
# 
# Although the features are self-explanatory, here a summary: 
# 
# **happiness2020.pkl**
# * country: *Name of the country*
# * happiness_score: *Happiness score*
# * social_support: *Social support (mitigation the effects of inequality)*
# * healthy_life_expectancy: *Healthy Life Expectancy*
# * freedom_of_choices: *Freedom to make life choices*
# * generosity: *Generosity (charity, volunteers)*
# * perception_of_corruption: *Corruption Perception*
# * world_region: *Area of the world of the country*
# 
# **countries_info.csv**
# * country_name: *Name of the country*
# * area: *Area in sq mi*
# * population: *Number of people*
# * literacy: *Literacy percentage*

# In[1]:


get_ipython().system('head Data/countries_info.csv')


# In[2]:


import pandas as pd
get_ipython().run_line_magic('matplotlib', 'inline')

DATA_FOLDER = 'Data/'

HAPPINESS_DATASET = DATA_FOLDER+"happiness2020.csv"
COUNTRIES_DATASET = DATA_FOLDER+"countries_info.csv"


# ## Task 1: Load the data
# 
# Load the 2 datasets in Pandas dataframes (called *happiness* and *countries*), and show the first rows.
# 
# 
# **Hint**: Use the correct reader and verify the data has the expected format.

# In[3]:


happiness = pd.read_csv(HAPPINESS_DATASET)
happiness.head()


# In[4]:


countries = pd.read_csv(COUNTRIES_DATASET, decimal=',')
countries.head()


# ## Task 2: Let's merge the data
# 
# Create a dataframe called *country_features* by merging *happiness* and *countries*. A row of this dataframe must describe all the features that we have about a country.
# 
# **Hint**: Verify that all the rows are in the final dataframe.

# In[5]:


happiness['country_name'] = happiness['country'].apply(lambda r: r.lower())
country_features = happiness.merge(countries, on="country_name").drop("country_name", axis=1)
country_features.head()


# In[6]:


print("happiness = {}".format(len(happiness)))
print("countries = {}".format(len(countries)))
print("country_features = {}".format(len(country_features)))

len(happiness) == len(countries) == len(country_features)


# ## Task 3: Where are people happier?
# 
# Print the top 10 countries based on their happiness score (higher is better).

# In[7]:


country_features.sort_values("happiness_score", ascending=False)[['country', 'happiness_score']].head(10)


# We are interested to know in what world region people are happier. 
# 
# Create and print a dataframe with the (1) average happiness score and (2) the number of contries for each world region.
# Sort the result to show the happiness ranking.

# In[8]:


average_by_region = country_features.groupby("world_region")['happiness_score'].agg(['mean','size'])
average_by_region.sort_values("mean", ascending=False)


# The first region has only a few countries! What are they and what is their score?

# In[9]:


country_features[country_features.world_region=='North America and ANZ'][['country', 'happiness_score']]


# ## Task 4: How literate is the world?
# 
# Print the names of the countries with a level of literacy of 100%. 
# 
# For each country, print the name and the world region in the format: *{region name} - {country name} ({happiness score})*

# In[10]:


for idx, row in country_features[country_features.literacy==100].iterrows():
    print("{} - {} ({})".format(row.world_region, row.country, row.happiness_score))


# What is the global average?

# In[11]:


country_features.literacy.mean()


# Calculate the proportion of countries with a literacy level below 50%. Print the value in percentage, formatted with 2 decimals.

# In[12]:


percentage = len(country_features[country_features.literacy<50])/len(country_features)
print("Percentage of countries with literacy level < 50%: {:.2%}".format(percentage))


# Print the raw number and the percentage of world population that is illiterate.

# In[13]:


illiterate_people = country_features.population * (100 - country_features.literacy)/100
illiterate_fraction = illiterate_people.sum() / country_features.population.sum()

print("Illiterate people: {:.0f} ({:.2%})".format(illiterate_people.sum(), illiterate_fraction))


# ## Task 5: Population density
# 
# Add to the dataframe a new field called *population_density* computed by dividing *population* by *area*.

# In[14]:


country_features["population_density"] = country_features['population']/country_features['area']
country_features.head()


# What is the happiness score of the 3 countries with the lowest population density?

# In[15]:


country_features.sort_values("population_density", ascending=True)[['country', 'happiness_score']].head(3)


# ## Task 6: Healty and happy?
# 
# Plot in a scatter plot the happiness score (x) and healthy life expectancy (y).

# In[16]:


country_features.plot(x="happiness_score", y="healthy_life_expectancy", kind="scatter")


# Feel free to continue the exploration of the dataset! We'll release the solutions next week.
# 
# ----
# Enjoy EPFL and be happy, next year Switzerland must be #1.
