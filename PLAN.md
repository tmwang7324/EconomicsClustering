Cluster World Economics Project

# Overview
- This project aims to analyze and visualize economic data from various countries to identify trends, insights, comparisons, and potential areas for economic growth and development utilizing embedding and k-means clustering. The final visualizations will be displayed on a web page created using React, allowing users to interact with the data, change the clustering technique, how many clusters to use, features to cluster, and centroid explorers. The project will be structured in multiple phases, starting with setting up the environment and collecting economic data, followed by data analysis and visualization.
- Use './Screenshot.webp' as a reference for the desired layout and design of the web page. 

## Phase 1: Setup environment and Country Economic Data

### 1.1
- Utilize uv to create a virtual environment for the project if a valid environment does not exist.
- This project will require the following Python libraries:
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - statsmodels
- Install the required libraries using pip if they are not already installed in the environment.
- setup a React project with create-react-app and npm for the frontend visualization of the economic data. Ensure that the React project is properly configured and ready for development.

### 1.2
- Collect economic data for various countries from reliable sources such as the World Bank, International Monetary Fund (IMF), and United Nations.
- Focus on key economic indicators such as GDP, inflation rate, unemployment rate, trade balance, and foreign direct investment (FDI).
- Store the collected data in a structured format (e.g., CSV files or a database, preferably CSV) for easy access and analysis.
- Ensure that the data is cleaned and preprocessed, handling any missing values or inconsistencies appropriately.
- I believe there is a python package that can be used to access the World Bank API directly, which can simplify the data collection process. Consider using this package to automate the retrieval of economic data for the countries of interest. Also, tell me the name of the package and how to use it to access the World Bank API.

## Phase 2: Data Analysis and Visualization

- Dimensionally reducing the collected economic data using an appropriate technique (e.g., PCA, t-SNE) to reduce dimensionality and capture the underlying structure of the data. Of course, download all necessary packages to complete this task.
- Applying k-means clustering to the dimensionally reduced data to identify clusters of countries with similar economic characteristics.
- Visualizing the clusters with a global heat map to show the economic similarities and differences between countries. The heatmap should be interactive, allowing users to hover over countries to see specific economic indicators and cluster assignments. Furthermore, create a scatter plot to visualize the clusters in a two-dimensional space, with different colors representing different clusters. The scatter plot should also be interactive, allowing users to click on points to see detailed information about the corresponding countries and their economic indicators.
- Create a webpage using React to display the visualizations, allowing users to interact with the data and explore the clusters. The webpage should include options for users to change the clustering technique, the number of clusters, and the features used for clustering. Additionally, implement a centroid explorer that allows users to see the centroids of each cluster and how they relate to the economic indicators of the countries in that cluster.
- Most likely needs to use FastAPI API to serve the data to the React frontend, so set up a FastAPI backend that can handle requests from the React frontend and provide the necessary data for visualization. Ensure that the FastAPI API is properly configured and can efficiently serve the economic data to the frontend.

