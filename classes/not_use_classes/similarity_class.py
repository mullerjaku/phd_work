import numpy as np
import umap
from json_class import GoalManager
from itertools import combinations
from sklearn.metrics.pairwise import rbf_kernel

def get_longest_path(paths):
    return max(paths, key=lambda p: len(p)) if paths else []

def truncate_path(path, target_len):
    return path[-target_len:] if len(path) >= target_len else []

def flatten_path(path):
    return np.array(path).reshape(-1)

# Načtení goal_vectors z Goals.txt
goal_vectors = np.loadtxt("/home/citic_gii/my_intrinsic_motivation/data/Goals.txt")

json_manager = GoalManager("/home/citic_gii/my_intrinsic_motivation/data/Data.json")
target_goal_index = 9

paths, *_ = json_manager.collect_similar_goals(goal_vectors[target_goal_index], tolerance=0.05)
paths = [truncate_path(path, 9) for path in paths]
similar_goals_in_all_paths = []

for i, goal_vec in enumerate(goal_vectors):
    if i == target_goal_index:
        continue  # přeskoč aktuální cíl

    found_in_all = True
    for path in paths:
        found = False
        for step in path:
            # Porovnej podobnost pomocí rbf_kernel (vyšší = podobnější)
            similarity = rbf_kernel([step], [goal_vec])[0, 0]
            if similarity > 0.9:  # nastav threshold podle potřeby
                found = True
                break
        if not found:
            found_in_all = False
            break

    if found_in_all:
        similar_goals_in_all_paths.append([i, similarity])

if similar_goals_in_all_paths:
    print("Podobné cíle, které se objevují v každé cestě:")
    for idx, sim in similar_goals_in_all_paths:
        print(f"Goal index: {idx} - Similarity: {sim:.4f}")
else:
    print("Žádný podobný cíl se neobjevuje ve všech cestách.")
