import utils.session
import geopandas as gpd
import numpy as np

gdf_5yr = gpd.read_file("./data/Flood/5yr/Laguna.shp")
gdf_25yr = gpd.read_file("./data/Flood/25yr/Laguna.shp")
gdf_100yr = gpd.read_file("./data/Flood/100yr/Laguna.shp")

gdf_25yr = gdf_25yr.to_crs(gdf_5yr.crs)
gdf_100yr = gdf_100yr.to_crs(gdf_5yr.crs)

gdf_5yr['hazard'] = gdf_5yr['Var'].astype(int) - 1
gdf_25yr['hazard'] = gdf_25yr['Var'].astype(int) - 1
gdf_100yr['hazard'] = gdf_100yr['Var'].astype(int) - 1

joined = gpd.sjoin(gdf_5yr[['hazard', 'geometry']], gdf_25yr[['hazard', 'geometry']], how='inner', rsuffix='_25yr')
joined = gpd.sjoin(joined, gdf_100yr[['hazard', 'geometry']], how='inner', rsuffix='_100yr')

X = joined[['hazard_left', 'hazard_25yr']].to_numpy()
y = joined['hazard_100yr'].to_numpy()

np.save("X_laguna.npy", X)
np.save("y_laguna.npy", y)

print(f"Dataset createdm, X shape: {X.shape}, y shape: {y.shape}")