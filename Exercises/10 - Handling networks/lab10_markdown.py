# %% [markdown]
# ## Installation
# 
# ```
# pip install networkx python-louvain
# ```

# %%
import networkx as nx

import pandas as pd
from operator import itemgetter
import matplotlib.pyplot as plt
import collections
from community import community_louvain
from networkx.algorithms.community.centrality import girvan_newman
import itertools
%matplotlib inline

import warnings
warnings.filterwarnings('ignore')

# %%
nx.__version__

# %% [markdown]
# ## Introducting Networkx

# %% [markdown]
# NetworkX has a broad range of example networks that you can load with just a function call ([more examples here](https://networkx.github.io/documentation/stable/auto_examples/index.html)).
# 
# .. and a super friendly API that you can use to conviently build networks.
# 
# In order to get used to NetworkX API, let's just construct a simple **undirected graph**

# %% [markdown]
# ### Creating and Visualizing a simple Undirected Graph

# %%
G = nx.Graph() # for a directed graph use nx.DiGraph()
G.add_node(1)
G.add_nodes_from(range(2,9))  # add multiple nodes at once

# add edges 
G.add_edge(1,2)
edges = [(2,3), (1,3), (4,1), (4,5), (5,6), (5,7), (6,7), (7,8), (6,8)]
G.add_edges_from(edges)
G.nodes()

# %% [markdown]
# Did you like to get a quick overview of your dataset using `.describe()` in pandas ?
# Here is the equivalent in NetworkX:

# %%
print(G)

# %% [markdown]
# The library also has a built-in plotting engine (based on matplotlib).

# %%
# plot it out
# for different layouts, please see: https://networkx.github.io/documentation/stable/reference/drawing.html#module-networkx.drawing.layout
nx.draw_spring(G, with_labels=True,  alpha = 0.8)

# %%
# Helper function for plotting the degree distribution of a Graph
def plot_degree_distribution(G):
    degrees = {}
    for node in G.nodes():
        degree = G.degree(node)
        if degree not in degrees:
            degrees[degree] = 0
        degrees[degree] += 1
    sorted_degree = sorted(degrees.items())
    deg = [k for (k,v) in sorted_degree]
    cnt = [v for (k,v) in sorted_degree]
    fig, ax = plt.subplots()
    plt.bar(deg, cnt, width=0.80, color='b')
    plt.title("Degree Distribution")
    plt.ylabel("Frequency")
    plt.xlabel("Degree")
    ax.set_xticks([d+0.05 for d in deg])
    ax.set_xticklabels(deg)

# %%
# Helper function for printing various graph properties
def describe_graph(G):
    print(G)
    if nx.is_connected(G):
        print("Avg. Shortest Path Length: %.4f" %nx.average_shortest_path_length(G))
        print("Diameter: %.4f" %nx.diameter(G)) # Longest shortest path
    else:
        print("Graph is not connected")
        print("Diameter and Avg shortest path length are not defined!")
    print("Sparsity: %.4f" %nx.density(G))  # #edges/#edges-complete-graph
    # #closed-triplets(3*#triangles)/#all-triplets
    print("Global clustering coefficient aka Transitivity: %.4f" %nx.transitivity(G))

# %%
# Helper function for visualizing the graph
def visualize_graph(G, with_labels=True, k=None, alpha=1.0, node_shape='o'):
    #nx.draw_spring(G, with_labels=with_labels, alpha = alpha)
    pos = nx.spring_layout(G, k=k)
    if with_labels:
        lab = nx.draw_networkx_labels(G, pos, labels=dict([(n, n) for n in G.nodes()]))
    ec = nx.draw_networkx_edges(G, pos, alpha=alpha)
    nc = nx.draw_networkx_nodes(G, pos, nodelist=G.nodes(), node_color='g', node_shape=node_shape)
    plt.axis('off')

# %% [markdown]
# ### Creating and Visualizing an Erdős–Rényi graph

# %%
n = 10  # 10 nodes
m = 20  # 20 edges

erG = nx.gnm_random_graph(n, m)

describe_graph(erG)
visualize_graph(erG, k=0.05, alpha=0.8)
plot_degree_distribution(erG)

# %% [markdown]
# ### Creating and Visualizing the Zachary's Karate Club Network

# %%
karateG = nx.karate_club_graph()
describe_graph(karateG)
visualize_graph(karateG, k=0.05, alpha=0.8)
plot_degree_distribution(karateG)

# %%
# Draw the graph with a circular layout instead?
nx.draw_circular(karateG, with_labels=True,  node_color='g', alpha = 0.8)

# %% [markdown]
# ## Section 2: Quakers !

# %% [markdown]
# Let's now go beyond toy examples and load real data! 
# 
# England, in the mid-17th century. A novel group of Protestant Christians, called "Religious Society of Friends" dissent from the main doctrine. Their members are known as the "Quakers". This dataset is derived from the ["Oxford Dictionary of National Biography"](http://www.oxforddnb.com/) and from the ongoing work of the *"Six Degrees of Francis Bacon project"*, which is reconstructing the social networks of early modern Britain (1500-1700) to trace the personal relationships among figures like **Bacon**, **Shakespeare**, **Sir Isaac Newton** and many others.
# 
# [Credits](https://programminghistorian.org/en/lessons/exploring-and-analyzing-network-data-with-python)

# %% [markdown]
# ### Meet the Quakers

# %%
data_folder = './data/quakers/'
nodes = pd.read_csv(data_folder + 'quakers_nodelist.csv')
nodes.head(10)

# %%
nodes.Gender = nodes.Gender.astype('category')
nodes = nodes.rename({'Historical Significance': 'Role'}, axis = 1)
print('There are ', len(nodes), 'quakers')

# %%
nodes['Role'].isna().sum()

# %%
# some don't have a known 'historical significance' or 'role'
nodes['Role'].fillna('Unknown', inplace=True)

# %%
# check if the names are unique
len(nodes['Name'].unique()) == len(nodes)

# %%
# since the names are unique, index based on names
nodes.set_index('Name', inplace=True)

# %%
# let's also add a new attribute based on the role column. Is (s)he a directly involved Quaker or not? 
nodes['Quaker'] = nodes['Role'].str.contains('quaker', case=False, na=False)
nodes.head()

# %%
# let's see which quaker knows whom, this will translate into edges in our graph
edges = pd.read_csv(data_folder + 'quakers_edgelist.csv')
edges.head()

# %%
print('There are',len(edges), 'edges')

# %% [markdown]
# ### The Quaker network

# %% [markdown]
# Now we have all the ingredients and more to translate this data into a network: nodes are the quakers and there exists an edge between two quakers if they know each other. Since being acquainted or friends is a symmetric relation, we will build an undirected graph.
# 
# Another bonus of NetworkX is the smooth integration with panda dataframes, which makes loading the network a one-liner.   
# *Note: Only if you don't have isolated nodes*

# %%
quakerG =nx.from_pandas_edgelist(edges, 'Source', 'Target', edge_attr=None, create_using= nx.Graph())
describe_graph(quakerG)

# %%
# add node attributes by passing dictionary of type name -> attribute
nx.set_node_attributes(quakerG, nodes['Role'].to_dict(), 'Role' )
nx.set_node_attributes(quakerG, nodes['Gender'].to_dict(), 'Gender' )
nx.set_node_attributes(quakerG, nodes['Birthdate'].to_dict(), 'Birthdate' )
nx.set_node_attributes(quakerG, nodes['Deathdate'].to_dict(), 'Deathdate' )
nx.set_node_attributes(quakerG, nodes['Quaker'].to_dict(), 'Quaker' )

# %%
# You can easily get the attributes of a node
quakerG.nodes['William Penn']

# %% [markdown]
# ### How connected is the quaker network ?  

# %% [markdown]
# To get a feel of the network, we could start by visually inspecting the graph. 

# %%
visualize_graph(quakerG, False, k=0.05, alpha=0.4)

# %% [markdown]
# Let's try to make the visualization a bit better...

# %%
visualize_graph(quakerG, False, k=0.2, alpha=0.4, node_shape='.')

# %% [markdown]
# Still not a very pretty visualisation (.. install  [Gephy](https://gephi.org/) for some better-looking plots). However, a few things come across:
# 
# * The graph is not connected (there are a few isolated communities)
# * There seem to be a few nodes with many connections (i.e. hubs)
# 
# That's as far as we can get, let's revert to **numbers and graph properties** for more insights!

# %% [markdown]
# ### Sparsity
# "Sparsity" of a graph with $n$ nodes is defined as follows: 
# 
# $ L = \frac{|E|}{|E_{max}|}$, where $E_{max} = \frac{n * (n-1)}{2}$

# %%
# 174 * (2) / ( 119* 118)
print("Network sparsity: %.4f" %nx.density(quakerG))

# %% [markdown]
# ### Connected Components
# If the graph is not connected, how many "connected components" are there ?

# %%
print(nx.is_connected(quakerG))
comp = list(nx.connected_components(quakerG))
print('The graph contains', len(comp), 'connected components')

# %%
largest_comp = max(comp, key=len)
percentage_lcc = len(largest_comp)/quakerG.number_of_nodes() * 100
print('The largest component has', len(largest_comp), 'nodes', 'accounting for %.2f'% percentage_lcc, '% of the nodes') 

# %% [markdown]
# From visually inspecting the graph, we already saw that most of the nodes are in the largest component, which is often the case in a graph. That is why we usually call this component as a **giant component**.

# %% [markdown]
# ### Diameter and Shortest Paths
# Suppose I want to find the shortest path between two quakers, given that they are in the same connected component

# %%
fell_whitehead_path = nx.shortest_path(quakerG, source="Margaret Fell", target="George Whitehead")
print("Shortest path between Fell and Whitehead:", fell_whitehead_path)

# %%
# take the largest component and analyse its diameter = longest shortest-path
lcc_quakerG = quakerG.subgraph(largest_comp)
print("The diameter of the largest connected component is", nx.diameter(lcc_quakerG))
print("The avg shortest path length of the largest connected component is", nx.average_shortest_path_length(lcc_quakerG))

# %% [markdown]
# ### A more social look at the network!
# 
# **Triadic Closure:**   
#     A *friend* of my *friend* is my *friend*   
#     OR   
#     *quaker_1* knows *quaker_2* and *quaker_2* knows *quaker_3*, how likely is that *quaker_1* and *quaker_3* know each other?
# 
# Employ a **global** measure called **transitivity** (aka global clustering coefficient), or the ratio of all existing triangles (closed triples) over all possible triangles (open and closed triplets).

# %%
print('%.4f' %nx.transitivity(quakerG))

# %% [markdown]
# Employ a **local** measure called **clustering coefficient**, which quantifies for a node how close its neighbours are to being a clique (complete graph). Measured as the ratio of, the number of edges to the number of all possible edges, among the neighbors of a node.

# %%
# Similar measure but for individual nodes called clustering coefficient
print(nx.clustering(quakerG, ['Alexander Parker', 'John Crook']))

# %%
# Lets check by looking at the subgraphs induced by Alex and John
subgraph_Alex = quakerG.subgraph(['Alexander Parker']+list(quakerG.neighbors('Alexander Parker')))
subgraph_John = quakerG.subgraph(['John Crook']+list(quakerG.neighbors('John Crook')))

# %%
nx.draw_spring(subgraph_Alex, with_labels=True)

# %%
nx.draw_circular(subgraph_John, with_labels=True)

# %% [markdown]
# ### Which quakers are the most important ?
# 
# As always, the answer is ... it depends. There are many ways to detect important nodes in a graph, for example based on:
# 
# * **Degree** (generalized by **Katz**)
# * **Betweeness centrality**
# * More ...

# %% [markdown]
# #### Degree: the more people you know, the more important you are!

# %%
degrees = dict(quakerG.degree(quakerG.nodes()))
sorted_degree = sorted(degrees.items(), key=itemgetter(1), reverse=True)

# And the top 5 most popular quakers are.. 
for quaker, degree in sorted_degree[:5]:
    print(quaker, 'who is', quakerG.nodes[quaker]['Role'], 'knows', degree, 'people')

# %% [markdown]
# Let's also analyze the *degree distribution*. 
# We can see that most of the people know less than 5 quakers and there are some *leaders that are comparatively very popular*. 

# %%
degree_seq = [d[1] for d in sorted_degree]
degreeCount = collections.Counter(degree_seq)
degreeCount = pd.DataFrame.from_dict( degreeCount, orient='index').reset_index()
fig = plt.figure()
ax = plt.gca()
ax.plot(degreeCount['index'], degreeCount[0], 'o', c='blue', markersize= 4)
plt.ylabel('Frequency')
plt.xlabel('Degree')
plt.title('Degree distribution for the Quaker network')

# %%
# As a bar plot
plot_degree_distribution(quakerG)

# %% [markdown]
# #### What about the Katz Centrality (the generalization over degree centrality)?

# %%
degrees = dict(quakerG.degree(quakerG.nodes()))

katz = nx.katz_centrality(quakerG)
nx.set_node_attributes(quakerG, katz, 'katz')
sorted_katz = sorted(katz.items(), key=itemgetter(1), reverse=True)

# And the top 5 most popular quakers are.. 
for quaker, katzc in sorted_katz[:5]:
    print(quaker, 'who is', quakerG.nodes[quaker]['Role'], 'has katz-centrality: %.3f' %katzc)

# %% [markdown]
# Note: this is an undirected graph. If you were to have a **directed** one, use separate metrics for **indegree** and **outdegree**.

# %% [markdown]
# #### Betweeness centrality: the more shortest paths pass through a node, the more important it is!

# %%
# Compute betweenness centrality
betweenness = nx.betweenness_centrality(quakerG)
# Assign the computed centrality values as a node-attribute in your network
nx.set_node_attributes(quakerG, betweenness, 'betweenness')
sorted_betweenness = sorted(betweenness.items(), key=itemgetter(1), reverse=True)

for quaker, bw in sorted_betweenness[:5]:
    print(quaker, 'who is', quakerG.nodes[quaker]['Role'], 'has betweeness: %.3f' %bw)

# %% [markdown]
# Let's analyze the betweeness centrality values for all the nodes in the network. As in the case with degree, there are a *few nodes with very high betweeness centrality*, while most of them have a low value.

# %%
# similar pattern
list_nodes =list(quakerG.nodes())
list_nodes.reverse()   # for showing the nodes with high betweeness centrality 
pos = nx.spring_layout(quakerG)
ec = nx.draw_networkx_edges(quakerG, pos, alpha=0.1)
nc = nx.draw_networkx_nodes(quakerG, pos, nodelist=list_nodes, node_color=[quakerG.nodes[n]["betweenness"] for n in list_nodes], 
                            alpha=0.8, node_shape = '.')
plt.colorbar(nc)
plt.axis('off')
plt.show()

# %% [markdown]
# At this point you might be tempted to think the measures are very similar, but let's revisit the original graph (G)

# %%
nx.set_node_attributes(G, nx.betweenness_centrality(G), 'betweenness')
pos = nx.spring_layout(G)
ec = nx.draw_networkx(G, pos, nodelist=G.nodes(),
                         node_color=[G.nodes[n]["betweenness"] for n in G.nodes()], 
                         node_shape = '.', node_size=1200, font_color="white", font_weight="bold")
plt.colorbar(nc)
plt.axis('off')
plt.show()

# %% [markdown]
# The node with the **lowest degree** is the one with the **highest betweeness centrality**. 
# 
# This concept also translates to edges. In particular, edge betweeness is the number of shortest paths that pass through an edge. This brings us to ...

# %% [markdown]
# ### The quaker communities
# 
# Community detection is a common class of methods applied to graphs. 
# Two important algorithms:
# * **Girvan Newman**
# * **Louvain**

# %% [markdown]
# #### Girvan Newman
# **Idea:** Edges possessing high betweeness centrality separate communities. Let's apply this on our toy sample graph (G) to get a better understanding of the idea.
# 
# The algorithm starts with the entire graph and then it iteratively removes the edge with the highest betweeness.

# %%
comp = girvan_newman(G)
it = 0
for communities in itertools.islice(comp, 3):
    it +=1
    print('Iteration', it)
    print(tuple(sorted(c) for c in communities)) 

# %%
visualize_graph(G,alpha=0.7)

# %% [markdown]
# #### The [Louvain method](https://en.wikipedia.org/wiki/Louvain_Modularity)
# 
# Another clustering algorithm and has become a standard algorithm in the data scientist toolbox.   
# **Idea:** It proceeds the other way around: initially every node is considered as a community. The communities are traversed, and for each community it is tested whether by joining it to a neighboring community, we can obtain a better clustering. 

# %%
partition = community_louvain.best_partition(quakerG)
# add it as an attribute to the nodes
for n in quakerG.nodes:
    quakerG.nodes[n]["louvain"] = partition[n]

# %%
# plot it out
pos = nx.spring_layout(quakerG,k=0.2)
ec = nx.draw_networkx_edges(quakerG, pos, alpha=0.2)
nc = nx.draw_networkx_nodes(quakerG, pos, nodelist=quakerG.nodes(), node_color=[quakerG.nodes[n]["louvain"] for n in quakerG.nodes], 
                            node_size=100, cmap=plt.cm.jet)
plt.axis('off')
plt.show()

# %% [markdown]
# Let's get a closer look at a few clusters and show their member's role and period in which they lived

# %%
cluster_James = partition['James Nayler']
# Take all the nodes that belong to James' cluster
members_c = [q for q in quakerG.nodes if partition[q] == cluster_James]
# get info about these quakers
for quaker in members_c:
    print(quaker, 'who is', quakerG.nodes[quaker]['Role'], 'and died in ',quakerG.nodes[quaker]['Deathdate'])

# %%
cluster_Lydia = partition['Lydia Lancaster']
# Take all the nodes that belong to Lydia's cluster
members_c = [q for q in quakerG.nodes if partition[q] == cluster_Lydia]
# get info about these quakers
for quaker in members_c:
    print(quaker, 'who is', quakerG.nodes[quaker]['Role'], 'and died in ',quakerG.nodes[quaker]['Deathdate'])

# %% [markdown]
# ### Homophily in quakers 
# How likely is it that two quakers who have the same attribute are linked?
# 
# Try to measure the similarity of connections in the graph with respect to a given attribute.   
# *Intuition: Like correlation, but translated to graphs.*

# %%
# for categorical attributes
nx.attribute_assortativity_coefficient(quakerG, 'Gender')

# %%
nodes.groupby('Gender').size()

# %% [markdown]
# There is no notion of *gender homophily* in this network, which makes sense due to the following:
# * Couples
# * Gender imbalance

# %% [markdown]
# However, there exists **age homophily**: quakers that died in the same period are more likely to be linked

# %%
# for numerical attributes, values must be integers
nx.numeric_assortativity_coefficient(quakerG, 'Deathdate')

# %% [markdown]
# ## Section 3: Exercises

# %% [markdown]
# ### Exercise 1: Coding questions

# %% [markdown]
# 1. Visually determine the diameter of the small graph we built at the beginning (G) and then check you got it right.

# %%
nx.draw_spring(G, with_labels=True)
print(f"Diameter of the graph: {nx.diameter(G)}")

# %% [markdown]
# 2. Experiment with the Girvan Newman algorithm on the Quaker (quakerG) network.

# %%
# We need to extract the largest subgraph that is connected
G_lcc = quakerG.subgraph(max(nx.connected_components(quakerG), key=len))

# %%
comp = girvan_newman(G_lcc)
best_mod = -1
best_partition = None

# Check the first 15 splits to find the peak modularity
for communities in itertools.islice(comp, 15):
    partition = tuple(sorted(c) for c in communities)
    mod = nx.community.modularity(G_lcc, partition)
    if mod > best_mod:
        best_mod = mod
        best_partition = partition

print(f"Best Modularity: {best_mod:.4f}, Communities: {len(best_partition)}")

# %%
# Create a mapping {node_name: community_id}
gn_map = {node: cid for cid, comm in enumerate(best_partition) for node in comm}
nodes['GN_Community'] = nodes.index.map(gn_map)

# Inspect alignment with attributes (e.g., Quaker status or Birthdate)
print(pd.crosstab(nodes['GN_Community'], nodes['Quaker']))
print(nodes.groupby('GN_Community')['Birthdate'].mean())

# %%
louvain_map = community_louvain.best_partition(G_lcc)
louvain_mod = community_louvain.modularity(louvain_map, G_lcc)

print(f"Louvain Modularity: {louvain_mod:.4f}, Communities: {len(set(louvain_map.values()))}")

# %%
# Compute edge betweenness before the first split
edge_btw = nx.edge_betweenness_centrality(G_lcc)
top_bridges = sorted(edge_btw.items(), key=lambda x: x[1], reverse=True)[:5]

for edge, score in top_bridges:
    print(f"{edge}: {score:.4f}")

# %% [markdown]
# 3. Compute role homophily in the Quaker network.   
# *Hint: You can either do it based on the given roles you have or develop a more coarse categorisation of roles and repeat your analysis after.*

# %%
# 1. Assign the 'Role' attribute from the nodes DataFrame to the graph
nx.set_node_attributes(quakerG, nodes['Role'].to_dict(), 'Role')

# 2. Compute role assortativity (homophily)
role_homophily = nx.attribute_assortativity_coefficient(quakerG, 'Role')
print(f"Role Assortativity (Homophily): {role_homophily:.4f}")

# %% [markdown]
# ### Exercise 2: Quiz 

# %% [markdown]
# **Quiz A: Given the following adjacency matrix of a graph:**
# 
# <img src="imgs/quizA.png">
# 
# 1. **A is a directed graph with average in-degree 4/3**
# 2. A is an undirected graph with average degree 4/3
# 3. A is a directed graph with average in-degree 1
# 4. A is an undirected graph with average degree 1

# %% [markdown]
# **Quiz B: In a horror scenario, your lost luggage is landing at an airport and being loaded to another random flight and transferred to another airport. This has been going on for months. Given a very large number of iterations, which of the following metrics gives you the probability that your luggage ends up in Geneva airport?**
# 
# 1. Closeness centrality
# 2. **Page rank**
# 3. Betweenness centrality
# 4. Katz similarity

# %% [markdown]
# ### Exercise 3: More coding tasks suggested by AI

# %% [markdown]
# ## Appendix: Take it further 
# Course at Stanford taught by Jure Leskovec: http://web.stanford.edu/class/cs224w/
# 
# (Better) alternative to NetworkX, see igraph: http://igraph.org/python/
# 
# For larger graph analysis:
# 
# * Apache GraphX: https://spark.apache.org/graphx/
# * Apache Giraph: http://giraph.apache.org
# * Webgraph: http://webgraph.di.unimi.it/
# * SNAP: http://snap.stanford.edu/snap/
# * Graph tool: https://graph-tool.skewed.de
# * Network kit: https://networkit.iti.kit.edu/api/structures.html
# * Pajek: http://mrvar.fdv.uni-lj.si/pajek/
# * Network Workbench: http://nwb.cns.iu.edu


