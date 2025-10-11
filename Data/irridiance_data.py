import pandas as pd
import requests
import time
from sklearn.cluster import KMeans

API_KEY = "IPVus0IYcyyoRkgznGfQBkpLKfghKMoqi4f2Ifan"
INPUT_FILE = "sunroof_cities.csv"
OUTPUT_FILE = "solar_irradiance_data.csv"
YEAR = "2020"
INTERVAL = 60
EMAIL = "abbostrnv178@gmail.com"

df = pd.read_csv(INPUT_FILE)

if not {"lat", "lon"}.issubset(df.columns):
    raise ValueError("CSV должен содержать колонки lat и lon")

# Количество кластеров (уменьшаем количество запросов)
NUM_CLUSTERS = 200

coords = df[["lat", "lon"]].to_numpy()
kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42).fit(coords)
df["cluster"] = kmeans.labels_

results = []

for cluster_id in range(NUM_CLUSTERS):
    cluster_points = df[df["cluster"] == cluster_id]
    centroid_lat, centroid_lon = cluster_points[["lat", "lon"]].mean()

    wkt = f"POINT({centroid_lon} {centroid_lat})"
    url = "https://developer.nrel.gov/api/solar/nsrdb_psm3_download.csv"
    params = {
        "api_key": API_KEY,
        "wkt": wkt,
        "names": YEAR,
        "interval": INTERVAL,
        "utc": "true",
        "attributes": "dni,dhi,ghi",
        "email": EMAIL
    }

    print(f"[{cluster_id+1}/{NUM_CLUSTERS}] Запрашиваю данные для кластера {cluster_id}...")

    r = requests.get(url, params=params)
    if r.status_code != 200:
        print(f"Ошибка для кластера {cluster_id}: {r.text}")
        continue

    lines = r.text.splitlines()
    try:
        header_idx = [i for i, line in enumerate(lines) if line.startswith("Year")][0]
    except IndexError:
        print(f"Не найден заголовок данных для кластера {cluster_id}")
        continue

    header = lines[header_idx].split(",")
    data = [l.split(",") for l in lines[header_idx+1:]]
    df_solar = pd.DataFrame(data, columns=header)

    for col in ["DNI", "DHI", "GHI"]:
        df_solar[col] = pd.to_numeric(df_solar[col], errors="coerce")

    # Присваиваем координаты каждой точке кластера
    for idx, point in cluster_points.iterrows():
        temp = df_solar.copy()
        temp["lat"] = point["lat"]
        temp["lon"] = point["lon"]
        results.append(temp)

    time.sleep(2)

if results:
    final_df = pd.concat(results, ignore_index=True)
    final_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Данные успешно сохранены в {OUTPUT_FILE}")
else:
    print("Не удалось получить данные ни для одной точки")
