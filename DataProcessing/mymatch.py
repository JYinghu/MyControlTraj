import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from itertools import islice
import matplotlib.pyplot as plt

from DataProcessing.utils import plot_2d_csv


# Haversine公式计算两点间的距离（单位：千米）
def haversine(lon1, lat1, lon2, lat2):
    R = 6371  # 地球半径（千米）
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

# 文件路径
traj_csv_path = "ChengDu/dataset/save/linear_traj_200num.csv"
road_csv_path = "ChengDu/dataset/base/chengdu_road.csv"
match_road_path = "ChengDu/dataset/save/match_road.csv"

# 加载数据
traj = pd.read_csv(traj_csv_path)
road = pd.read_csv(road_csv_path)

# 获取所有道路点
road_points = road[['lon', 'lat']].values

# # 按轨迹ID分组
traj_grouped = traj.groupby('id')
# 按轨迹 id 分组，只取前三条
# traj_grouped = islice(traj.groupby("id"), 3)  # 限制为前 3 个分组

# 存储结果
result_rows = []
# 为每条轨迹找到最接近的道路点
for traj_id, group in traj_grouped:
    for _, row in group.iterrows():
        traj_lon, traj_lat = row['lon'], row['lat']
        min_dist = float('inf')
        closest_point = None
        for road_lon, road_lat in road_points:
            dist = haversine(traj_lon, traj_lat, road_lon, road_lat)
            if dist < min_dist:
                min_dist = dist
                closest_point = (road_lon, road_lat)
        # 添加到结果列表
        result_rows.append({
            'id': traj_id,
            'lon': closest_point[0],
            'lat': closest_point[1]
        })

# 转换为DataFrame
result_df = pd.DataFrame(result_rows, columns=['id', 'lon', 'lat'])

# 保存到CSV
result_df.to_csv(match_road_path, index=False)

print("匹配的道路点序列已保存到 match_road.csv")

# 绘制
plot_2d_csv(traj_2d_csv=match_road_path,
            save_img_dir='./',
            img_name='match_road',)