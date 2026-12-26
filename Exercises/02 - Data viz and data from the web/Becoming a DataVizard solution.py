#!/usr/bin/env python
# coding: utf-8

# ## Becoming a DataVizard exercise 
# 
# This is an exercise about data visualization, welcome! You will use common python libraries, Matplotlib and Seaborn to create effective and clear visualizations. You will work with two datasets: a dataset containing information about the top ten grossing movies in each year, and a dataset with information about the population in Swiss communes. 
# 
# These are the visualizations we will make, and that you will use to solve the exercise:
# - [Histogram](https://matplotlib.org/3.3.1/api/_as_gen/matplotlib.pyplot.hist.html)
# - [Boxplot](https://matplotlib.org/api/_as_gen/matplotlib.pyplot.boxplot.html)
# - [Scatterplot](https://matplotlib.org/api/_as_gen/matplotlib.pyplot.scatter.html)
# - [Plot](https://matplotlib.org/api/_as_gen/matplotlib.pyplot.plot.html)
# - [Jointplot](https://seaborn.pydata.org/generated/seaborn.jointplot.html)
# - [Barplot](https://seaborn.pydata.org/generated/seaborn.barplot.html)
# - [Violinplot](https://seaborn.pydata.org/generated/seaborn.violinplot.html)
# - [Errorbar](https://matplotlib.org/3.1.1/api/_as_gen/matplotlib.pyplot.errorbar.html)
# - [Filled plot](https://matplotlib.org/api/_as_gen/matplotlib.pyplot.fill_between.html)
# - [Panels](https://matplotlib.org/api/_as_gen/matplotlib.pyplot.subplots.html)
# - [Heatmap](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
# - [Log-log](https://matplotlib.org/3.1.1/api/_as_gen/matplotlib.pyplot.loglog.html)
# 
# In the linked documentation, you will find complete information, and a lot more details compared to what is outlined in this notebook. We will make simple visualizations, but you will notice that all of the visualizations consider many optional parameters. You are encouraged to explore them, and modify them to make the most efficient visualizations, and match your desired style.
# 
# Beyond Matplotlib and Seaborn, there are many more resources that might be useful for you, for example:
# - [ggplot](http://ggplot.yhathq.com/)
# - [plotly](https://plotly.com/python/)
# - [Geopy](https://geopy.readthedocs.io/en/stable/) and [Folium](https://python-visualization.github.io/folium/)
# 
# Create your custom signature colorpalettes:
# - [coolors](https://coolors.co/)

# In[1]:


# Let's load necessary libraries and the datasets
# "pip install seaborn" if necessary

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
import seaborn as sns
import math

data_folder = './Data/'


movies = pd.read_csv(data_folder+'blockbusters.csv')
movies['worldwide_gross'] = movies['worldwide_gross'].str.replace('$', '', regex=False).str.replace(',', '', regex=False).astype(float)

commune_pop = pd.read_excel(data_folder+'communes_pop.xls',skiprows=5,skipfooter=7,
                            sheet_name='2017',names=['commune','population_Jan',
                                                     'birth_alive','death','natrual_increase',
                                                     'arrivals','departure','migratory_balance',
                                                     'divergence_statistic','population_Dec','variation_num',
                                                     'variation_ratio'])

pop_per_commune = commune_pop[[name.startswith('......') for name in commune_pop.commune]].copy()


# # 1. Tutorial: Using data visualization libraries

# We will use the blockbusters dataset. Summary of the features:
# - *Main_Genre*: the primary genre of the movie
# - *Genre_2*
# - *Genre_3*
# - *imdb_rating*
# - *length*: movie length in minutes
# - *rank_in_year*: rank among the top 10 movies released that year
# - *rating*: audience rating
# - *studio*: the studio that produced the movie
# - *title*: movie title
# - *worldwide_gross*: total worldwide revenue in dollars
# - *year*: year of release
# 

# ## Visualizing a single variable
# 
# - First we will see how to visualize a single variable using matplotlib library. Let's focus on "Worldwide gross revenue" column of the dataframe and inspect the distribution, using histogram and boxplot.
# - Notice the use of  plt.xlabel(), plt.ylabel(), plt.title() - every visualization should have axis labeled, and a title!
# - plt.hist() takes a couple of important arguments: bins - the number of bins, and range - the range of values considered in the histogram.

# In[2]:


#we use pandas wrapper
movies['worldwide_gross'].hist(bins = 100)

#alternatively, we can use matplotlib directly
#plt.hist(movies['worldwide_gross'].values, bins = 100)

plt.xlabel('Worldwide gross revenue')
plt.ylabel('Number of movies')
plt.title('Gross revenue, histogram');


# In[3]:


plt.boxplot(movies['worldwide_gross'])
plt.xticks([])
plt.title('Worldwide gross revenue');


# ## Visualizing two continuous variables
# 
# - Let's see if blockbusters with higher ratings also make more revenue!
# - There are many ways how a relationship between two variables can be examined. The simplest one is a scatterplot, using plt.scatterplot().

# In[4]:


plt.scatter(movies['worldwide_gross'], movies['imdb_rating'])

plt.xlabel('Worldwide gross revenue')
plt.ylabel('IMDB rating')


# - Visually examining the plot, how do you interpret the relationship between revenue and IMDB rating?
# - Markers indicatig the datapoints seem too large, and we cannot get a sense of the distribution in the area of the plot where the markers are overlapping.
# - We'll try to make the markers smaller by specifying a small "s" size parameter.

# In[5]:


plt.scatter(movies['worldwide_gross'], movies['imdb_rating'], s = 2)

plt.xlabel('Worldwide gross revenue')
plt.ylabel('IMDB rating')


# - Do you notice anything strange? What could be the reason?

# Scatterplots are not useful when the number of datapoints is very large, as it becomes hard to interpret it. Seaborn library offers many alternative effective ways of visualizing join distributions. 

# In[6]:


sns.jointplot(x=movies['worldwide_gross'], y=movies['imdb_rating'], kind="hex")


# In[7]:


sns.jointplot(data = movies, x = 'worldwide_gross', y = 'imdb_rating', kind="kde")


# In[8]:


sns.jointplot(data = movies, x = 'worldwide_gross', y = 'imdb_rating', kind="reg")


# ## Visualizing two variables, continuous and categorical
# 
# - Let's consider the five most prevalent genres, and examine the revenue
# - We'll show barplot (we get errorbars by default, how neat!), boxplot, and violinplot. Seaborn offers many more compelling visualizations. We will stop here, but see the gallery for more examples: https://seaborn.pydata.org/examples/index.html

# In[9]:


ax = sns.barplot(x="Main_Genre", y="worldwide_gross", data=movies.loc[movies['Main_Genre'].isin(['Thriller','Comedy',
                                                                                      'Fantasy','Sci-Fi','Romance'])])


# In[10]:


ax = sns.boxplot(x="Main_Genre", y="worldwide_gross", data=movies.loc[movies['Main_Genre'].isin(['Thriller','Comedy',
                                                                                      'Fantasy','Sci-Fi','Romance'])])


# In[11]:


ax = sns.violinplot(x="Main_Genre", y="worldwide_gross", data=movies.loc[movies['Main_Genre'].isin(['Thriller','Comedy',
                                                                                      'Fantasy','Sci-Fi','Romance'])])


# # 2. Exercises: Making more advanced visualizations
# 
# 
# To make a good data visualization, we first need a clear idea of what we want to visualize! Do we aggregate the data, and how? What quantity should be on the different axis? How to use colors and item sizes? It often helps to sketch the visualization by hand before coding it up. By doing that, we can also give ourselves a moment to speculate what the visualization could look like under different hypotheses.
# 
# In the next three excercises, you are provided with descriptions and rough sketches of visualizations that are possibly useful to understand the movies dataset.
# 
# 
# ## 2.1 Visualizing uncertainty
# 
# - How did the average revenue of blockbusters evolve? Visualize the average yearly worldwide gross revenue, together with the standard deviation. Below, you are provided with two rough sketches of how the visualization could look like. We could indicate the margin of error with lines with caps, or by contouring between the upper and lower bound.
# 
# - Hints: use Matplotlib errorbar and fill_between functions.
# 
# - Did the average revenue increase/decrease over time? What do you observe?
# 
# 
# <img src="figure0.jpg" style="width: 400px;" align="left" />
# <img src="figure1.jpg" style="width: 400px;" align="left"/>
# 
# 
# <br>
# 

# In[12]:


# Calculate yearly stats across movies here

stats_by_year = movies.groupby(movies['year']).apply(lambda x: pd.Series({
        'average_worldwide_gross': x['worldwide_gross'].mean(),
        'std_dev_worldwide_gross': x['worldwide_gross'].std()
    }))


# In[13]:


# Write your code to make plot with errorbars here

plt.errorbar(stats_by_year.index, stats_by_year.average_worldwide_gross,
             yerr = stats_by_year.std_dev_worldwide_gross,
             capsize= 3)
plt.xlabel('Year')
plt.ylabel('Worldwide gross revenue')


# In[14]:


# Write your code to make filled plot here

plt.fill_between(stats_by_year.index, stats_by_year.average_worldwide_gross - stats_by_year.std_dev_worldwide_gross,
                 stats_by_year.average_worldwide_gross + stats_by_year.std_dev_worldwide_gross, alpha = 0.5, color = 'gray')
plt.plot(stats_by_year.average_worldwide_gross, color = 'black')

plt.xlabel('Year')
plt.ylabel('Worldwide gross revenue')


# In[15]:


# Write your interpretation here


# ## 2.2 Creating panels
# 
# - Next, we want to understand how long the blockbusters are in the different genres. When working with a large number of categories (we have 16 genres in the movies dataset), the visualizations easily become cluttered, and it becomes useful to make panels with small subplots.
# 
# - Make a 4x4 panel for the 16 genres. In each subplot, show a histogram with the distribution of movie lengths for different categories. Below, find a skets of how this visualization could look like. Note the same x- and y-scale that allows comparison between categories!
# 
# - Hints: use Matplotlib subplots function to initialize the subplotting axes.
# 
# - What genres do the longest movies belong too? What can you say about the length of Comedy and animation movies?
# 
# - How could we assign different color to each subplot (each genre)? What type of palette would be the best choice? Make a variation of the visualzation where each genre is visualized in a different color.
# 
# <img src="figure3.jpg" style="width: 500px;" align="left">

# In[16]:


# Calculate stats by genre here

stats_by_genre = movies.groupby('Main_Genre').apply(lambda x: pd.Series({
        'length': x['length'].values
    }))


# In[17]:


# Write your code to make 4x4 panel here

fig, ax = plt.subplots(4,4,figsize= (8,6), sharey = True, sharex = True)

for i in range(16):
    sbplt = ax[i%4, math.floor(i/4)]
    sbplt.hist(stats_by_genre.iloc[i].values,range = [0,200],bins = 20)
    sbplt.set_title(stats_by_genre.index[i])

fig.tight_layout()

fig.text(0.4,0, "Movie length in minutes")
fig.text(0,0.6, "Number of movies", rotation = 90)


# In[18]:


# Write your interpretation here


# ## 2.3 Heatmaps
# 
# - What studios make blockbusters in which genre? 
# 
# - There are many studios and many genres. When working with two variables that both have many different categories, there is often no space for representing each combination of two categories with a detailed plot (such as barplot of boxplot). It becomes useful to represent each stratum with one number, indicated with color in a heatmap. Such visualizations are useful to quickly understand the data.
# 
# - Visualize the number of blockbusters made by each studio, of each genre. You will find below a rough sketch. Hint: use Seaborn heatmap function. 
# 
# - Finally, with a heatmap we can represent three variables, by coding a third variable with color. Try to understand what is the relationship between genres by understanding the co-occurence patterns between the main and secondary genre. What is the average worldwide gross revenue for movies with different combinations of main and second genre?
# 
# - You should be able to easily answer the following questions from the two visualizations: What genres do the majority of movies made by Warner Bros studio fall into? What is the most successful genre of Walt Disney pictures movies? What studio made the largest number of Romance blockbusters? Which combination of genres brings the highest revenue?
# 
# 
# 
# <img src="figure4.jpg" style="width: 500px;" align="left">

# In[19]:


# Write your code to make the first heatmap here

df2 = pd.crosstab(movies['Main_Genre'],movies['studio'])
sns.heatmap(df2, annot=True, vmin = 0, vmax = 20)


# In[20]:


# Write your code to make the second heatmap here

df3 = pd.crosstab(movies['Main_Genre'],movies['Genre_2'], values = movies['worldwide_gross'],
                  margins=False, aggfunc='mean')

sns.heatmap(df3, annot=False)


# In[21]:


# Write your interpretations here


# ## 2.4 Be a show-off
# 
# Finally, we did not explore the impact of the rank of the movie among the top ten. How is the rank among the top ten related to the genres? What kind of visualization can be suitable to understand this better? To practice your data viz skills, sketch a potential visualization on a piece of paper, and then implement it using the appropriate type of visualization.

# In[22]:


# Write your dataviz show-off code here


# ## Part 3: Visualizing skewed distributions
# 
# __3.A__ Familiarize yourself with the "pop_per_commune" dataframe, that contains information about each commune, and its population. Plot a histogram of the population counts (population_Dec) and explain your observations. Do not use a log-scale plot for now. What does this histogram tell you about urban and rural communes in Switzerland? Are there any clear outliers on either side, and if so, which communes?

# In[23]:


# Write your code here

#plot out the histogram of population Counts in December
plt.hist(pop_per_commune.population_Dec,bins=100,histtype='step')
plt.title('Histogram of Population')
plt.ylabel('Number of cantons')
plt.xlabel('Population')
plt.show()


# 
# 
# __3.B__ The figure below represents 4 types of histogram. At this stage, your distribution should look like Fig.(a). A common way to represent [power-laws](https://en.wikipedia.org/wiki/Power_law) is to use a histogram using a log-log scale. 
# 
# *Remember: the x-axis of an histogram is segmented in bins of equal sizes and y-values are the average of each bin.*
# 
# As shown in Fig.(b), small bins sizes might introduce artifacts. Fig.(b) and Fig.(c) are examples of histograms with two different bin sizes. Another great way to visualize such distribution is to use a cumulative representation, as shown in Fig.(d), in which the y-axis represents the number of data points with values greater than y. 
# 
# **Create the figures (b) and (d)** using the data extracted for task 1A. For Fig.(b), represent two histograms using two different bin sizes and provide a brief description of the results. What does this tell you about the relationship between the two variables, namely the frequency of each bin and the value (i.e. population in case of the communal data) for each bin?
# 
# <img src="plaw.png" style="width: 600px;" align="left">
#   
# The figure is extracted from [this paper](https://arxiv.org/pdf/cond-mat/0412004.pdf) that contains more information about this family of distributions.

# In[24]:


# Write your code here

array_100 = plt.hist(pop_per_commune.population_Dec,bins=100,log=True,histtype='step')
plt.title('Histogram of Population')
plt.ylabel('# of cantons (in log scale)')
plt.xlabel('population')
plt.show()


# In[25]:


plt.loglog(array_100[1][1:],array_100[0])
plt.title('Histogram of Population')
plt.ylabel('# of cantons (in log scale)')
plt.xlabel('population (in log scale)')
plt.show()


# In[26]:


array_1000 = plt.hist(pop_per_commune.population_Dec,bins=1000,log=True,histtype='step')
plt.title('Histogram of Population')
plt.ylabel('# of cantons (in log scale)')
plt.xlabel('population')
plt.show()


# In[27]:


plt.loglog(array_1000[1][1:],array_1000[0])
plt.title('Histogram of Population')
plt.ylabel('# of cantons (in log scale)')
plt.xlabel('population (in log scale)')
plt.show()


# In[28]:


array_cumulative=plt.hist(pop_per_commune.population_Dec,bins=100,log=True,cumulative=-1,histtype='step')
plt.title('Histogram of Population (cumulative)')
plt.ylabel('# of cantons (in log scale)')
plt.xlabel('population')
plt.show()


# In[29]:


plt.loglog(array_cumulative[1][1:],array_cumulative[0])
plt.title('Histogram of Population (cumulative)')
plt.ylabel('# of cantons (in log scale)')
plt.xlabel('population (in log scale)')
plt.show()


# In[30]:


# Write your interpretations here

