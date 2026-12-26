#!/usr/bin/env python
# coding: utf-8

# <h1>Table of Contents<span class="tocSkip"></span></h1>
# <div class="toc"><ul class="toc-item"><li><span><a href="#Introduction-to-Pandas" data-toc-modified-id="Introduction-to-Pandas-1">Introduction to Pandas</a></span><ul class="toc-item"><li><span><a href="#Pandas-Data-Structures" data-toc-modified-id="Pandas-Data-Structures-1.1">Pandas Data Structures</a></span><ul class="toc-item"><li><span><a href="#Series" data-toc-modified-id="Series-1.1.1">Series</a></span></li><li><span><a href="#DataFrame" data-toc-modified-id="DataFrame-1.1.2">DataFrame</a></span></li><li><span><a href="#Exercise-1" data-toc-modified-id="Exercise-1-1.1.3">Exercise 1</a></span></li><li><span><a href="#Exercise-2" data-toc-modified-id="Exercise-2-1.1.4">Exercise 2</a></span></li></ul></li><li><span><a href="#Importing-data" data-toc-modified-id="Importing-data-1.2">Importing data</a></span><ul class="toc-item"><li><ul class="toc-item"><li><span><a href="#Missing-Values" data-toc-modified-id="Missing-Values-1.2.0.1">Missing Values</a></span></li><li><span><a href="#Microsoft-Excel" data-toc-modified-id="Microsoft-Excel-1.2.0.2">Microsoft Excel</a></span></li></ul></li></ul></li><li><span><a href="#Indexing-and-Selection" data-toc-modified-id="Indexing-and-Selection-1.3">Indexing and Selection</a></span><ul class="toc-item"><li><span><a href="#Exercise-3" data-toc-modified-id="Exercise-3-1.3.1">Exercise 3</a></span></li><li><span><a href="#Exercise-4" data-toc-modified-id="Exercise-4-1.3.2">Exercise 4</a></span></li></ul></li><li><span><a href="#Hierarchical-indexing" data-toc-modified-id="Hierarchical-indexing-1.4">Hierarchical indexing</a></span></li><li><span><a href="#Operations" data-toc-modified-id="Operations-1.5">Operations</a></span></li><li><span><a href="#Sorting" data-toc-modified-id="Sorting-1.6">Sorting</a></span><ul class="toc-item"><li><span><a href="#Exercise-5" data-toc-modified-id="Exercise-5-1.6.1">Exercise 5</a></span></li></ul></li><li><span><a href="#Missing-data" data-toc-modified-id="Missing-data-1.7">Missing data</a></span></li><li><span><a href="#Data-summarization" data-toc-modified-id="Data-summarization-1.8">Data summarization</a></span></li><li><span><a href="#Plotting" data-toc-modified-id="Plotting-1.9">Plotting</a></span></li><li><span><a href="#Writing-Data-to-Files" data-toc-modified-id="Writing-Data-to-Files-1.10">Writing Data to Files</a></span></li><li><span><a href="#References" data-toc-modified-id="References-1.11">References</a></span></li></ul></li></ul></div>

# # Introduction to Pandas
# 
# **pandas** is a Python package providing fast, flexible, and expressive data structures designed to work with *relational* or *labeled* data both. It is a fundamental high-level building block for doing practical, real world data analysis in Python. 
# 
# pandas is well suited for:
# 
# - Tabular data with heterogeneously-typed columns, as in an SQL table or Excel spreadsheet
# - Ordered and unordered (not necessarily fixed-frequency) time series data.
# - Arbitrary matrix data (homogeneously typed or heterogeneous) with row and column labels
# - Any other form of observational / statistical data sets. The data actually need not be labeled at all to be placed into a pandas data structure
# 
# 
# Key features:
#     
# - Easy handling of **missing data**
# - **Size mutability**: columns can be inserted and deleted from DataFrame and higher dimensional objects
# - Automatic and explicit **data alignment**: objects can be explicitly aligned to a set of labels, or the data can be aligned automatically
# - Powerful, flexible **group by functionality** to perform split-apply-combine operations on data sets
# - Intelligent label-based **slicing, fancy indexing, and subsetting** of large data sets
# - Intuitive **merging and joining** data sets
# - Flexible **reshaping and pivoting** of data sets
# - **Hierarchical labeling** of axes
# - Robust **IO tools** for loading data from flat files, Excel files, databases, and HDF5
# - **Time series functionality**: date range generation and frequency conversion, moving window statistics, moving window linear regressions, date shifting and lagging, etc.

# In[1]:


import pandas as pd
import numpy as np
pd.options.mode.chained_assignment = None  # default='warn', Mutes warnings when copying a slice from a DataFrame.


# ## Pandas Data Structures

# ### Series
# 
# A **Series** is a single vector of data (like a NumPy 1-d array) with an *index* that labels each element in the vector.

# In[2]:


counts = pd.Series([632, 1638, 569, 115])
counts


# If an <b>index</b> is not specified, a default sequence of integers is assigned as the index. A NumPy array comprises the values of the `Series`, while the index is a pandas `Index` object.

# In[3]:


counts.values


# In[4]:


counts.index


# We can assign meaningful labels to the index, if they are available:

# In[5]:


bacteria = pd.Series([632, 1638, 569, 115], 
    index=['Firmicutes', 'Proteobacteria', 'Actinobacteria', 'Bacteroidetes'])

bacteria


# These labels can be used to refer to the values in the `Series`.

# In[6]:


bacteria['Actinobacteria'] #dictionary style


# In[7]:


bacteria[[name.endswith('bacteria') for name in bacteria.index]]


# In[8]:


[name.endswith('bacteria') for name in bacteria.index] #mask


# Notice that the indexing operation preserved the association between the values and the corresponding indices.
# 
# We can still use <b>positional indexing</b> if we wish.

# In[9]:


bacteria[0]


# We can give both the array of values and the index <b>meaningful labels</b> themselves:

# In[10]:


bacteria.name = 'counts'
bacteria.index.name = 'phylum'
bacteria


# NumPy's math functions and other operations can be applied to Series without losing the data structure.

# In[11]:


np.log(bacteria)


# In[12]:


bacteria.apply(np.log)


# We can also filter according to the values in the `Series`:

# In[13]:


bacteria[bacteria>1000]


# A `Series` can be thought of as an ordered key-value store. In fact, we can create one from a `dict`:

# In[14]:


bacteria_dict = { 'Firmicutes': 632, 
                  'Proteobacteria': 1638, 
                  'Actinobacteria': 569,
                  'Bacteroidetes': 115 }
pd.Series(bacteria_dict)


# Notice that the `Series` is created in key-sorted order.
# 
# If we pass a custom index to `Series`, it will select the corresponding values from the dict, and treat indices without corrsponding values as missing. Pandas uses the `NaN` (not a number) type for missing values.

# In[15]:


bacteria2 = pd.Series(bacteria_dict, 
                      index=['Cyanobacteria','Firmicutes',
                             'Proteobacteria','Actinobacteria'])
bacteria2


# In[16]:


bacteria2.isnull()


# Critically, the labels are used to **align data** when used in operations with other Series objects:

# In[17]:


bacteria + bacteria2


# Contrast this with NumPy arrays, where arrays of the same length will combine values <b>element-wise</b>; adding Series combined values with the same label in the resulting series. Notice also that the missing values were propagated by addition.

# ### DataFrame
# 
# Inevitably, we want to be able to store, view and manipulate data that is *multivariate*, where for every index there are multiple fields or columns of data, often of varying data type.
# 
# A `DataFrame` is a tabular data structure, encapsulating multiple series like columns in a spreadsheet. Data are stored internally as a 2-dimensional object, but the `DataFrame` allows us to represent and manipulate higher-dimensional data.

# In[18]:


data = pd.DataFrame({'value':[632, 1638, 569, 115, 433, 1130, 754, 555],
                     'patient':[1, 1, 1, 1, 2, 2, 2, 2],
                     'phylum':['Firmicutes', 'Proteobacteria', 'Actinobacteria', 
    'Bacteroidetes', 'Firmicutes', 'Proteobacteria', 'Actinobacteria', 'Bacteroidetes']})
data


# Notice the `DataFrame` is sorted by column name. We can change the order by indexing them in the order we desire:

# In[19]:


data[['phylum','value','patient']]


# A `DataFrame` has a second index, representing the columns:

# In[20]:


data.index


# The `dtypes` attribute reveals the data type for each column in our DataFrame. 
# 
# - `int64` is numeric integer values 
# - `object` strings (letters and numbers)
# - `float64` floating-point values

# In[21]:


data.dtypes


# If we wish to access columns, we can do so either by dict-like indexing or by attribute:

# In[22]:


data['patient']


# In[23]:


data.value


# In[24]:


data[['value']]


# In[25]:


type(data[['value']])


# In[26]:


type(data.value)


# Notice this is different than with `Series`, where dict-like indexing retrieved a particular element (row). 
# 
# If we want access to a row in a `DataFrame`, we index its `loc` attribute.

# In[27]:


data.loc[3]


# ### Exercise 1
# 
# Find the size of the first dimension of `data`.

# In[28]:


data.shape[0]


# An alternative way of initializing a `DataFrame` is with a list of dicts:

# In[29]:


data = pd.DataFrame([{'patient': 1, 'phylum': 'Firmicutes', 'value': 632},
                    {'patient': 1, 'phylum': 'Proteobacteria', 'value': 1638},
                    {'patient': 1, 'phylum': 'Actinobacteria', 'value': 569},
                    {'patient': 1, 'phylum': 'Bacteroidetes', 'value': 115},
                    {'patient': 2, 'phylum': 'Firmicutes', 'value': 433},
                    {'patient': 2, 'phylum': 'Proteobacteria', 'value': 1130},
                    {'patient': 2, 'phylum': 'Actinobacteria', 'value': 754},
                    {'patient': 2, 'phylum': 'Bacteroidetes', 'value': 555}])
data


# It's important to note that the `Series` returned when a `DataFrame` is indexed is merely a **view** on the `DataFrame`, and not a copy of the data itself. So you must be cautious when manipulating this data:

# In[30]:


vals = data.value
vals


# In[31]:


vals[5] = 0
data.value


# If we plan on modifying an extracted Series, its a good idea to make a copy.

# In[32]:


vals = data.value.copy()
vals[5] = 1000
data.value


# We can create or modify columns by assignment:

# In[33]:


data.value[[3,4,6]] = [14, 21, 5]
data


# In[34]:


data['year'] = 2013
data


# But note we cannot use the attribute indexing method to add a new column:

# In[35]:


data.treatment = 1
data


# In[36]:


data.treatment


# ### Exercise 2
# 
# From the `data` table above, return all rows for which the phylum name ends in "bacteria" and the value is greater than 1000.

# In[37]:


data[data['phylum'].apply(lambda x: x.endswith('bacteria')) & data['value'].apply(lambda x: x>1000)]


# Specifying a `Series` as a new column causes its values to be added according to the `DataFrame`'s index:

# In[38]:


treatment = pd.Series([0]*4 + [1]*2)
treatment


# In[39]:


data['treatment'] = treatment
data


# We can use the `drop` method to remove rows or columns, which by <b>default drops rows</b>. We can be explicit by using the `axis` argument:

# In[40]:


data_nomonth = data.drop('treatment', axis=1)
data_nomonth


# In[41]:


data_nomonth.drop(0)


# The dtype is automatically chosen to be as general as needed to accommodate all the columns.

# In[42]:


df = pd.DataFrame({'foo': [1,2,3], 'bar':[0.4, -1.0, 4.5]})
df.values


# In[43]:


df.values.dtype


# `Index` objects are **immutable**:

# In[44]:


#data.index[0] = 15 #that doesn't work


# This is so that `Index` objects can be shared between data structures without fear that they will be changed.

# In[45]:


bacteria2.index = bacteria.index


# In[46]:


bacteria2


# ## Importing data

# A key, but often under-appreciated, step in data analysis is importing the data that we wish to analyze. Though it is easy to load basic data structures into Python using built-in tools or those provided by packages like NumPy, it is non-trivial to import structured data well, and to easily convert this input into a robust data structure:
# 
#     genes = np.loadtxt("genes.csv", delimiter=",", dtype=[('gene', '|S10'), ('value', '<f4')])
# 
# Pandas provides a convenient set of functions for importing tabular data from a number of formats directly into a `DataFrame` object. These functions include a slew of options to perform type inference, indexing, parsing, iterating and cleaning automatically as data are imported.

# Let's start with some more bacteria data, stored in csv format.

# In[47]:


get_ipython().system('head Data/microbiome.csv')


# This table can be read into a DataFrame using `read_csv`:

# In[48]:


mb = pd.read_csv("Data/microbiome.csv", sep=',')
mb.head()


# Notice that `read_csv` automatically considered the first row in the file to be a header row.
# 
# We can override default behavior by customizing some the arguments, like `header`, `names` or `index_col`.

# In[49]:


pd.read_csv("Data/microbiome.csv", header=None).head()


# `read_csv` is just a convenience function for `read_table`, since csv is such a common format:

# In[50]:


mb = pd.read_csv("Data/microbiome.csv", sep=',')


# The `sep` argument can be customized as needed to accomodate arbitrary separators. For example, we can use a regular expression to define a variable amount of whitespace, which is unfortunately very common in some data formats: 
#     
#     sep='\s+'

# For a more useful index, we can specify the first two columns, which together provide a unique index to the data.

# In[51]:


mb = pd.read_csv("Data/microbiome.csv", index_col=['Patient','Taxon'])
mb.head()


# This is called a *hierarchical* index, which we will revisit later in the section.

# If we have sections of data that we do not wish to import (for example, known bad data), we can populate the `skiprows` argument:

# In[52]:


pd.read_csv("Data/microbiome.csv", skiprows=[3,4,6]).head()


# If we only want to import a small number of rows from, say, a very large data file we can use `nrows`:

# In[53]:


pd.read_csv("Data/microbiome.csv", nrows=4)


# #### Missing Values
# 
# Most real-world data is incomplete, with values missing due to incomplete observation, data entry or transcription error, or other reasons. Pandas will automatically recognize and parse common missing data indicators, including `NA` and `NULL`.

# In[54]:


get_ipython().system('head -n 10 Data/microbiome_missing.csv')


# In[55]:


pd.read_csv("Data/microbiome_missing.csv").head(10)


# Above, Pandas recognized `NA` and an empty field as missing data.

# In[56]:


pd.isnull(pd.read_csv("Data/microbiome_missing.csv")).head(10)


# Unfortunately, there will sometimes be inconsistencies in the conventions for missing data. In this example, there is a question mark "?" and a large negative number where there should have been a positive integer. We can specify additional symbols with the `na_values` argument:
#    

# In[57]:


pd.read_csv("Data/microbiome_missing.csv", na_values=['?', -99999]).head(10)


# These can be specified on a column-wise basis using an appropriate dict as the argument for `na_values`.

# #### Microsoft Excel
# 
# Since so much financial and scientific data ends up in Excel spreadsheets (regrettably), Pandas' ability to directly import Excel spreadsheets is valuable. This support is contingent on having one or two dependencies (depending on what version of Excel file is being imported) installed: `xlrd` and `openpyxl` (these may be installed with either `pip` or `easy_install`).
# 
# The `read_excel` convenience function in pandas imports a specific sheet from an Excel file

# In[58]:


mb = pd.read_excel('Data/microbiome_MID2.xls', sheet_name='Sheet 1', header=None)
mb.head()


# There are several other data formats that can be imported into Python and converted into `DataFrames`, with the help of buitl-in or third-party libraries. These include JSON, XML, HDF5, relational and non-relational databases, and various web APIs. These are beyond the scope of this tutorial, but are covered in [Python for Data Analysis](http://shop.oreilly.com/product/0636920023784.do).

# ## Indexing and Selection

# This section introduces the new user to the key functionality of Pandas that is required to use the software effectively.
# 
# For some variety, we will leave our digestive tract bacteria behind and employ some baseball data.

# In[59]:


baseball = pd.read_csv("Data/baseball.csv", index_col='id')
baseball.head()


# Notice that we specified the `id` column as the index, since it appears to be a unique identifier. We could try to create a unique index ourselves by combining `player` and `year`:

# In[60]:


baseball.index.is_unique


# In[61]:


player_id = baseball.player + baseball.year.astype(str)
baseball_newind = baseball.copy()
baseball_newind.index = player_id
baseball_newind.head()


# This looks okay, but let's check:

# In[62]:


baseball_newind.index.is_unique


# So, indices need not be unique. Our choice is not unique because some players change teams within years.

# The most important consequence of a non-unique index is that indexing by label will return multiple values for some labels:

# In[63]:


baseball_newind.loc['wickmbo012007']


# We will learn more about indexing below.

# We can create a truly unique index by combining `player`, `team` and `year`:

# In[64]:


player_unique = baseball.player + baseball.team + baseball.year.astype(str)
baseball_newind = baseball.copy()
baseball_newind.index = player_unique
baseball_newind.head()


# In[65]:


baseball_newind.index.is_unique


# We can create meaningful indices more easily using a hierarchical index; for now, we will stick with the numeric `id` field as our index.

# ### Exercise 3
# Build another unique index without using the same columns as `player_unique`.

# In[66]:


player_unique = baseball.team + baseball.year.astype(str) + baseball.player
player_unique.is_unique


# 
# Indexing works analogously to indexing in NumPy arrays, except we can use the labels in the `Index` object to extract values in addition to arrays of integers.

# In[67]:


# Numpy-style indexing
baseball_newind[:3]


# We can also slice with data labels, since they have an intrinsic order within the Index:

# In[68]:


baseball_newind['womacto01CHN2006':'gonzalu01ARI2006']


# In[69]:


baseball_newind['womacto01CHN2006':'gonzalu01ARI2006'] = 5
baseball_newind.head(10)


# For a more concise (and readable) syntax, we can use the new `query` method to perform selection on a `DataFrame`. Instead of having to type the fully-specified column, we can simply pass a string that describes what to select. The query above is then simply:

# In[70]:


baseball_newind.query('ab > 500')


# The `DataFrame.index` and `DataFrame.columns` are placed in the query namespace by default. If you want to refer to a variable in the current namespace, you can prefix the variable with `@`:

# In[71]:


min_ab = 500


# In[72]:


baseball_newind.query('ab > @min_ab')


# The indexing field `loc` allows us to select subsets of rows and columns in an intuitive way:

# In[73]:


baseball_newind.loc['gonzalu01ARI2006', ['h','X2b', 'X3b', 'hr']]


# In[74]:


baseball_newind.loc[:'myersmi01NYA2006', 'hr']


# In addition to using `loc` to select rows and columns by **label**, pandas also allows indexing by **position** using the `iloc` attribute.
# 
# So, we can query rows and columns by absolute position, rather than by name:

# In[75]:


baseball_newind.iloc[:5, 5:8]


# ### Exercise 4
# 
# You can use the `isin` method query a DataFrame based upon a list of values as follows: 
# 
#     data['phylum'].isin(['Firmicutes', 'Bacteroidetes'])
# 
# Use `isin` on `baseball`to find all players that played for the Los Angeles Dodgers (LAN) or the San Francisco Giants (SFN). How many records contain these values?

# In[76]:


len(baseball[baseball.team.isin(['LAN', 'SFN'])])


# ## Hierarchical indexing
# 
# In the baseball example, it was necessary to combine 3 fields to obtain a unique index that was not simply an integer value. A more elegant way to have done this would be to create a hierarchical index from the three fields.

# In[77]:


baseball_h = baseball.set_index(['year', 'team', 'player'])
baseball_h.head(10)


# In[78]:


baseball_h.index.is_unique


# Try using this hierarchical index to retrieve Julio Franco (`francju01`), who played for the Atlanta Braves (`ATL`) in 2007:

# In[79]:


baseball_h.loc[(2007, 'ATL', 'francju01')]


# Recall earlier we imported some microbiome data using two index columns. This created a 2-level hierarchical index:

# In[80]:


mb = pd.read_csv("Data/microbiome.csv", index_col=['Taxon','Patient'])


# In[81]:


mb.head(10)


# With a hierachical index, we can select subsets of the data based on a *partial* index:

# In[82]:


mb.loc['Proteobacteria']


# Hierarchical indices can be created on either or **both axes**. Here is a trivial example:

# In[83]:


frame = pd.DataFrame(np.arange(12).reshape(( 4, 3)), 
                  index =[['a', 'a', 'b', 'b'], [1, 2, 1, 2]], 
                  columns =[['Ohio', 'Ohio', 'Colorado'], ['Green', 'Red', 'Green']])

frame


# If you want to get fancy, both the row and column indices themselves can be given names:

# In[84]:


frame.index.names = ['key1', 'key2']
frame.columns.names = ['state', 'color']
frame


# Additionally, the order of the set of indices in a hierarchical `MultiIndex` can be changed by swapping them pairwise:

# In[85]:


frame.columns = frame.columns.swaplevel('state', 'color')
frame


# ## Operations
# 
# `DataFrame` and `Series` objects allow for several operations to take place either on a single object, or between two or more objects.
# 
# For example, we can perform arithmetic on the elements of two objects, such as combining baseball statistics across years. First, let's (artificially) construct two Series, consisting of home runs hit in years 2006 and 2007, respectively:

# In[86]:


hr2006 = baseball.loc[baseball.year==2006, 'hr']
hr2006.index = baseball.player[baseball.year==2006]

hr2007 = baseball.loc[baseball.year==2007, 'hr']
hr2007.index = baseball.player[baseball.year==2007]


# In[87]:


hr2007.head(10)


# Now, let's add them together, in hopes of getting 2-year home run totals:

# In[88]:


hr_total = hr2006 + hr2007
hr_total.head(20)


# Pandas' data alignment places `NaN` values for labels that do not overlap in the two Series. In fact, there are only 6 players that occur in both years.

# In[89]:


hr_total[hr_total.notnull()]


# While we do want the operation to honor the data labels in this way, we probably do not want the missing values to be filled with `NaN`. We can use the `add` method to calculate player home run totals by using the `fill_value` argument to insert a zero for home runs where labels do not overlap:

# In[90]:


hr2007.add(hr2006, fill_value=0).head(20)


# Operations can also be **broadcast** between rows or columns.
# 
# For example, if we subtract the maximum number of home runs hit from the `hr` column, we get how many fewer than the maximum were hit by each player:

# In[91]:


(baseball.hr - baseball.hr.max()).head(20)


# ## Sorting
# 
# Pandas objects include methods for re-ordering data.

# In[92]:


baseball_newind.sort_index().head()


# In[93]:


baseball_newind.sort_index(ascending=False).head()


# Try sorting the **columns** instead of the rows, in ascending order:

# In[94]:


baseball_newind.sort_index(axis=1).head()


# We can also use `sort_values` to sort a `Series` by value, rather than by label.

# In[95]:


baseball.hr.sort_values(ascending=False).head(10)


# For a `DataFrame`, we can sort according to the values of one or more columns using the `by` argument of `sort_values`:

# In[96]:


baseball[['player','sb','cs']].sort_values(ascending=[False,True], 
                                           by=['sb', 'cs']).head(10)


# ### Exercise 5
# 
# Calculate **on base percentage** for each player, and return the ordered series of estimates.
# 
# $$obp = \frac{h + bb + hbp}{ab + bb + hbp + sf}$$

# In[97]:


baseball['obp']=baseball.apply(lambda p: (p.h+p.bb+p.hbp)/(p.ab+p.bb+p.hbp+p.sf) if (p.ab+p.bb+p.hbp+p.sf) != 0.0 else 0.0, axis=1)


# ## Missing data
# 
# The occurence of missing data is so prevalent that it pays to use tools like Pandas, which seamlessly integrates missing data handling so that it can be dealt with easily, and in the manner required by the analysis at hand.
# 
# Missing data are represented in `Series` and `DataFrame` objects by the `NaN` floating point value. However, `None` is also treated as missing, since it is commonly used as such in other contexts (*e.g.* NumPy).

# In[98]:


foo = pd.Series([np.nan, -3, None, 'foobar'])
foo


# In[99]:


foo.isnull()


# Missing values may be dropped or indexed out:

# In[100]:


foo.dropna()


# In[101]:


foo[foo.notnull()]


# By default, `dropna` drops entire rows in which one or more values are missing.

# In[102]:


data.dropna()


# This can be overridden by passing the `how='all'` argument, which only drops a row when every field is a missing value.

# In[103]:


data.dropna(how='all')


# Rather than omitting missing data from an analysis, in some cases it may be suitable to fill the missing value in, either with a default value (such as zero) or a value that is either imputed or carried forward/backward from similar data points. We can do this programmatically in Pandas with the `fillna` argument.

# In[104]:


bacteria2.fillna(0)


# In[105]:


data.fillna({'year': 2013, 'treatment':2})


# Notice that `fillna` by default returns a new object with the desired filling behavior, rather than changing the `Series` or  `DataFrame` **in place**.

# We can alter values in-place using `inplace=True`.

# In[106]:


data['treatment'].fillna(2, inplace=True)
data


# Missing values can also be interpolated, using any one of a variety of methods:

# In[107]:


bacteria2.fillna(method='bfill')


# ## Data summarization
# 
# We often wish to summarize data in `Series` or `DataFrame` objects, so that they can more easily be understood or compared with similar data. The NumPy package contains several functions that are useful here, but several summarization or reduction methods are built into Pandas data structures.

# In[108]:


baseball.sum()


# Clearly, `sum` is more meaningful for some columns than others. For methods like `mean` for which application to string variables is not just meaningless, but impossible, these columns are <b>automatically exculded</b>:

# In[109]:


baseball.mean(numeric_only=True)


# The important difference between NumPy's functions and Pandas' methods is that the latter have built-in support for handling missing data.

# In[110]:


bacteria2


# In[111]:


bacteria2.mean()


# Sometimes we may not want to ignore missing values, and allow the `nan` to propagate.

# In[112]:


bacteria2.mean(skipna=False)


# Passing `axis=1` will summarize over rows instead of columns, which only makes sense in certain situations.

# In[113]:


extra_bases = baseball[['X2b','X3b','hr']].sum(axis=1)
extra_bases.sort_values(ascending=False).head(20)


# A useful summarization that gives a quick snapshot of multiple statistics for a `Series` or `DataFrame` is `describe`:

# In[114]:


baseball.describe()


# `describe` can detect non-numeric data and sometimes yield useful information about it.

# In[115]:


baseball.player.describe()


# We can also calculate summary statistics *across* multiple columns, for example, correlation and covariance.
# 
# $$cov(x,y) = \sum_i (x_i - \bar{x})(y_i - \bar{y})$$

# In[116]:


baseball.hr.cov(baseball.X2b)


# $$corr(x,y) = \frac{cov(x,y)}{(n-1)s_x s_y} = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2 \sum_i (y_i - \bar{y})^2}}$$

# In[117]:


baseball.hr.corr(baseball.X2b)


# In[118]:


baseball.ab.corr(baseball.h)


# ## Plotting
# Sometimes the correlation between two attributes is obvious when we plot them in the 2-d space. Also other kinds of plots (e.g., histograms) help us understand whether our data follows a particular law (e.g., a power law). Thus, it is crucial, not only to know how to select the appropriate slice of our dataset, but also how to properly visualize it. 

# In[119]:


baseball.plot.scatter(x='hr', y='X2b')


# In[120]:


baseball.plot.scatter(x='ab', y='h')


# Do you understand which of the above has better correlation?

# In[121]:


baseball['ab'].hist()


# In[122]:


baseball['h'].hist()


# What do you observe in the distributions of the two attributes? Is it safe to say that they correlate based on the last two plots? Why we need also the scatterplots?

# 
# ## Writing Data to Files
# 
# As well as being able to read several data input formats, Pandas can also export data to a variety of storage formats. We will bring your attention to just a couple of these.

# In[123]:


mb.to_csv("mb.csv")


# The `to_csv` method writes a `DataFrame` to a comma-separated values (csv) file. You can specify custom delimiters (via `sep` argument), how missing values are written (via `na_rep` argument), whether the index is writen (via `index` argument), whether the header is included (via `header` argument), among other options.

# An efficient way of storing data to disk is in **binary format**. Pandas supports this using Python’s built-in pickle serialization.

# In[124]:


baseball.to_pickle("baseball_pickle")


# The complement to `to_pickle` is the `read_pickle` function, which restores the pickle to a `DataFrame` or `Series`:

# In[125]:


pd.read_pickle("baseball_pickle").head()


# As Wes warns in his book [1], it is recommended that binary storage of data via pickle only be used as a temporary storage format, in situations where speed is relevant. This is because there is no guarantee that the pickle format will not change with future versions of Python.

# ## References
# 
# [1] [Python for Data Analysis](http://shop.oreilly.com/product/0636920023784.do) Wes McKinney
