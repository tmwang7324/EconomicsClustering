import urllib.request, json
url = "http://localhost:8000/api/cluster?features=gdp_per_capita_current_usd,life_expectancy_years,unemployment_total_pct&k=3&algorithm=kmeans"
with urllib.request.urlopen(url) as r:
    data = json.loads(r.read())
print(f"Countries: {len(data['countries'])}")
print(f"Components: {data['n_pca_components']}")
print(f"Variance explained: {data['variance_explained']*100:.1f}%")
c = data['countries'][0]
print(f"Sample: {c['iso3']} '{c['name']}' cluster={c['cluster']} pca_x={c['pca_x']} pca_y={c['pca_y']}")
