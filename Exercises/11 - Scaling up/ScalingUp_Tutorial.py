#!/usr/bin/env python
# coding: utf-8

# # EPFL ADA 2026 - PySpark Tutorial

# In[1]:


import os

os.environ["JAVA_HOME"] = r"C:\Users\Dimitri\anaconda3\envs\ada\Library"

print(os.path.exists(os.path.join(
    os.environ["JAVA_HOME"], "bin", "java.exe"
)))


# In[2]:


# Let's import the libraries we need
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')

from pyspark.sql import *
from pyspark.sql.functions import *
from pyspark import SparkContext


# Let's initialize the Spark context:

# In[3]:


# create the session
spark = SparkSession.builder.getOrCreate()

# create the context
sc = spark.sparkContext


# You can easily check the current version and get the link of the web interface. In the Spark UI, you can monitor the progress of your job and debug the performance bottlenecks:

# In[4]:


spark


# # Vietnam War (Nov 1, 1955 – Apr 30, 1975)
# 
# **Pres. Johnson**: _What do you think about this Vietnam thing? I’d like to hear you talk a little bit._
# 
# **Sen. Russell**: _Well, frankly, Mr. President, it’s the damn worse mess that I ever saw, and I don’t like to brag and I never have been right many times in my life, but I knew that we were going to get into this sort of mess when we went in there._
# 
# May 27, 1964
# 
# ![banner](img/banner.jpg)

# ----
# 
# The Vietnam War, also known as the Second Indochina War, and in Vietnam as the Resistance War Against America or simply the American War, was a conflict that occurred in Vietnam, Laos, and Cambodia from 1 November 1955 to the fall of Saigon on 30 April 1975. It was the second of the Indochina Wars and was officially fought between North Vietnam and the government of South Vietnam.
# 
# **The dataset describes all the air force operation in during the Vietnam War.**
# 
# **Bombing_Operations** [Get the dataset here](https://drive.google.com/a/epfl.ch/file/d/11cUKbpt-CZY-IVsAkaGXqwZlEzPvf0j5/view?usp=sharing)
# 
# - AirCraft: _Aircraft model (example: EC-47)_
# - ContryFlyingMission: _Country_
# - MissionDate: _Date of the mission_
# - OperationSupported: _Supported War operation_ (example: [Operation Rolling Thunder](https://en.wikipedia.org/wiki/Operation_Rolling_Thunder))
# - PeriodOfDay: _Day or night_
# - TakeoffLocation: _Take off airport_
# - TimeOnTarget
# - WeaponType
# - WeaponsLoadedWeight
# 
# **Aircraft_Glossary** [Get the dataset here](https://drive.google.com/a/epfl.ch/file/d/1lrG1gt6Zz3T0Oe_MTpzNoU-S6gaTfonC/view?usp=sharing)
# 
# - AirCraft: _Aircraft model (example: EC-47)_
# - AirCraftName
# - AirCraftType
# 
# **Dataset Information:**
# 
# THOR is a painstakingly cultivated database of historic aerial bombings from World War I through Vietnam. THOR has already proven useful in finding unexploded ordnance in Southeast Asia and improving Air Force combat tactics:
# https://www.kaggle.com/usaf/vietnam-war-bombing-operations

# Load the datasets:

# In[8]:


Bombing_Operations = spark.read.json("Bombing_Operations.json.gz")
Aircraft_Glossary = spark.read.json("Aircraft_Glossary.json.gz")


# Check the schema:

# In[9]:


Bombing_Operations.printSchema()


# In[10]:


Aircraft_Glossary.printSchema()


# Get a sample with `take()`:

# In[11]:


Bombing_Operations.take(3)


# Get a formatted sample with `show()`:

# In[12]:


Aircraft_Glossary.show()


# In[13]:


print("In total there are {0} operations".format(Bombing_Operations.count()))


# ## Question 1: Which countries are involved and in how many missions? 
# 
# Keywords: `Dataframe API`, `SQL`, `group by`, `sort`

# Let's group the missions by `ContryFlyingMission` and count how many records exist:

# In[14]:


missions_counts = Bombing_Operations.groupBy("ContryFlyingMission")\
                                    .agg(count("*").alias("MissionsCount"))\
                                    .sort(desc("MissionsCount"))
missions_counts.show()


# In this case we used the DataFrame API, but we could rewite the `groupBy` using pure SQL:

# In[15]:


Bombing_Operations.registerTempTable("Bombing_Operations")

query = """
SELECT ContryFlyingMission, count(*) as MissionsCount
FROM Bombing_Operations
GROUP BY ContryFlyingMission
ORDER BY MissionsCount DESC
"""

missions_counts = spark.sql(query)
missions_counts.show()


# The Dataframe is small enough to be moved to Pandas:

# In[16]:


missions_count_pd = missions_counts.toPandas()
missions_count_pd.head()


# Let's plot a barchart with the number of missions by country:

# In[17]:


pl = missions_count_pd.plot(kind="bar", 
                            x="ContryFlyingMission", y="MissionsCount", 
                            figsize=(10, 7), log=True, alpha=0.5, color="olive")
pl.set_xlabel("Country")
pl.set_ylabel("Number of Missions (Log scale)")
pl.set_title("Number of missions by contry")


# ----

# ## Questions 2: Show the number of missions in time for each of the countries involved.
# 
# Keywords: `group by`, `parse date`, `plot`
# 
# Let's select the relevant columns:

# In[18]:


missions_countries = Bombing_Operations.selectExpr(["to_date(MissionDate) as MissionDate", "ContryFlyingMission"])
missions_countries


# The filed MissionDate is converted to a Python `date` object.
# 
# Now we can group by `MissionDate` and `ContryFlyingMission` to get the count:

# In[19]:


missions_by_date = missions_countries\
                    .groupBy(["MissionDate", "ContryFlyingMission"])\
                    .agg(count("*").alias("MissionsCount"))\
                    .sort(asc("MissionDate")).toPandas()
missions_by_date.head()


# Now we can plot the content with a different series for each country:

# In[20]:


fig = plt.figure(figsize=(10, 6))

# iterate the different groups to create a different series
for country, missions in missions_by_date.groupby("ContryFlyingMission"): 
    plt.plot(missions["MissionDate"], missions["MissionsCount"], label=country)

plt.legend(loc='best')


# We can observe how South Vietnam increased its missions starting from 1970. The drop in 1973 is motivated by the [Paris Peace Accords](https://en.wikipedia.org/wiki/Paris_Peace_Accords) that took place on January 27th, 1973, to establish peace in Vietnam and end the war.

# ----

# ## Question 3: Who bombed this location?
# 
# Keywords: `RDD map reduce` `cache` `save results`
# 
# <img style="float: right;" src="img/Hanoi_POL1966.jpg">
# 
# This picture is the Hanoi POL facility (North Vietnam) burning after it was attacked by the U.S. Air Force on 29 June 1966 in the context of the Rolling Thunder operation. 
# 
# We are interested in discovering what was the most common take-off location during that day.

# In[21]:


jun_29_operations = Bombing_Operations.where("MissionDate = '1966-06-29' AND TargetCountry='NORTH VIETNAM'")


# Which coutries scheduled missions that day?

# In[22]:


jun_29_operations.groupBy("ContryFlyingMission").agg(count("*").alias("MissionsCount")).toPandas()


# Most of the operation that day were performed by USA airplanes.

# In[23]:


jun_29_operations.take(1)


# You can specify to cache the content in memory:

# In[24]:


jun_29_operations.cache()


# Now you can count the number of rows and move the content to the cache:

# In[25]:


get_ipython().run_line_magic('time', 'jun_29_operations.count()')


# The second time the content is cached and it is faster:

# In[26]:


get_ipython().run_line_magic('time', 'jun_29_operations.count()')


# I can also save the results on a file...

# In[27]:


jun_29_operations.write.mode('overwrite').json("jun_29_operations.json")


# ... and read from the file:

# In[28]:


jun_29_operations = spark.read.json("jun_29_operations.json")


# We can use the simple DataFrame API...

# In[29]:


TakeoffLocationCounts = jun_29_operations\
                            .groupBy("TakeoffLocation").agg(count("*").alias("MissionsCount"))\
                            .sort(desc("MissionsCount"))
TakeoffLocationCounts.show()


# ... or the explicit Map/Reduce format with RDDs.
# 
# First we emit a pair in the format (Location, 1):

# In[30]:


all_locations = jun_29_operations.rdd.map(lambda row: (row.TakeoffLocation, 1))
all_locations.take(3)


# Then, we sum counters in the reduce step, and we sort by count:

# In[31]:


locations_counts_rdd = all_locations.reduceByKey(lambda a, b: a+b).sortBy(lambda r: -r[1])
locations_counts_rdd.take(3)


# Now we can convent the RDD in dataframe by mapping the pairs to objects of type `Row`

# In[32]:


locations_counts_with_schema = locations_counts_rdd.map(lambda r: Row(TakeoffLocation=r[0], MissionsCount=r[1]))
locations_counts = spark.createDataFrame(locations_counts_with_schema)
locations_counts.show()


# <img style="float: right;" src="img/USS_Constellation.jpg">
# 
# 
# That day the most common take-off location was the ship USS Constellation (CV-64). We cannot univocally identify one take off location, but we can reduce the possible candidates. Next step could be: explore TimeOnTarget feature.
# 
# _USS Constellation (CV-64), a Kitty Hawk-class supercarrier, was the third ship of the United States Navy to be named in honor of the "new constellation of stars" on the flag of the United States. One of the fastest ships in the Navy, as proven by her victory during a battlegroup race held in 1985, she was nicknamed "Connie" by her crew and officially as "America's Flagship"._

# ----

# ## Questions 4: What is the most used aircraft type during the Vietnam war (number of missions)?
# 
# Keywords: `join` `group by`

# Let's check the content of `Aircraft_Glossary`:

# In[33]:


Aircraft_Glossary.show(5)


# We are interested in the filed `AirCraftType`.

# In[34]:


Bombing_Operations.select("AirCraft").show(5)


# We can join on the column `AirCraft` of both dataframes.

# With Dataframe API:

# In[35]:


missions_joined = Bombing_Operations.join(Aircraft_Glossary, 
                                          Bombing_Operations.AirCraft == Aircraft_Glossary.AirCraft)
missions_joined


# We can select only the field we are interested in:

# In[36]:


missions_aircrafts = missions_joined.select("AirCraftType")
missions_aircrafts.show(5)


# And finally we can group by `AirCraftType` and count:

# In[37]:


missions_aircrafts.groupBy("AirCraftType").agg(count("*").alias("MissionsCount"))\
                  .sort(desc("MissionsCount"))\
                  .show()


# In alternative we can rewrite this in pure SQL:

# In[38]:


Bombing_Operations.registerTempTable("Bombing_Operations")
Aircraft_Glossary.registerTempTable("Aircraft_Glossary")

query = """
SELECT AirCraftType, count(*) MissionsCount
FROM Bombing_Operations bo
JOIN Aircraft_Glossary ag
ON bo.AirCraft = ag.AirCraft
GROUP BY AirCraftType
ORDER BY MissionsCount DESC
"""

spark.sql(query).show()


# The aircrafts of type `Fighter Jet Bomber` participated in most of the missions in the Vietnam war.
# 
# Note: This data need cleaning and normalization. See `Fighter Jet Bomber`, `Jet Fighter Bomber`, `Fighter bomber jet`

# In[ ]:




