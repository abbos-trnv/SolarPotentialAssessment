import math
import os
import pandas as pd
from OSMPythonTools.api import Api
from shapely.geometry import Polygon
from PIL import Image, ImageDraw

# Инициализируем API для работы с OpenStreetMap
api = Api()

input_file = "D:\SolarPotential\deeproof-release\data\sunroof_cities.csv"
df = pd.read_csv(input_file)


def get_latlon(wayid):
    # Получаем широту и долготу для указанного идентификатора здания (wayid)
    df_sel = df[df["wayid"] == wayid].iloc[0]
    lat = float(df_sel["lat"])
    lon = float(df_sel["lon"])

    return lat, lon


def get_lat_lon_point(lat, lon, point_lat, pointlon, width=512, height=512, zoom=20):
    # Преобразуем координаты (широта/долгота) в пиксельные координаты на изображении
    parallel_multiplier = math.cos(lat * math.pi / 180)
    degrees_per_pixel_x = 360 / math.pow(2, zoom + 8)
    degrees_per_pixel_y = 360 / math.pow(2, zoom + 8) * parallel_multiplier

    y = (lat - point_lat) / degrees_per_pixel_y + (height / 2.)
    x = (pointlon - lon) / degrees_per_pixel_x + (width / 2.)

    return (x, y)


def get_polygon_mask(wayid, centerlat, centerlon, width=512, height=512, zoom=20):
    # Получаем координаты вершин полигона здания по его идентификатору (wayid)
    way = api.query('way/{}'.format(wayid))
    nodes = way.nodes()
    poly = [get_lat_lon_point(centerlat, centerlon, float(node.lat()), float(node.lon())) for node in nodes]

    return poly


def load_building_mask(wayid):
    # Загружаем контур (маску) здания по его идентификатору (wayid)
    df_sel = df[df["wayid"] == wayid]
    if len(df_sel) > 0:
        lat = float(df_sel["lat"])
        lon = float(df_sel["lon"])
        poly = get_polygon_mask(wayid, lat, lon)
    else:
        raise Exception("Идентификатор wayid не найден")

    return poly


def apply_mask(image, mask):
    """Применяем заданную маску к изображению."""
    image = Image.fromarray(image * mask)

    return image


if __name__ == "__main__":
    # Пример вызова: загрузка маски для конкретного здания
    print(load_building_mask(213264090))
