import torch
import torch.nn as nn
import torch.nn.functional as F
from json_class import GoalManager
import numpy as np

class PerceptionImportanceANN(nn.Module):
    def __init__(self, perception_size, goal_size, hidden_size=64):
        super().__init__()
        self.perception_size = perception_size
        self.goal_size = goal_size

        # Kódování cíle
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_size, hidden_size),
            nn.ReLU()
        )

        # Kódování jednotlivých kroků v cestě
        self.step_encoder = nn.Sequential(
            nn.Linear(perception_size, hidden_size),
            nn.ReLU()
        )

        # Sloučení všech zakódovaných kroků a cíle
        self.joint_processor = nn.Sequential(
            nn.Linear(hidden_size * 9 + hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, perception_size),  # Výstupní maska
            nn.Sigmoid()  # V rozsahu 0–1: významnost jednotlivých percepčních dimenzí
        )

    def forward(self, goal, paths): 
        """
        goal: [batch_size, goal_size]
        paths: [batch_size, 9, perception_size]
        """
        goal_encoded = self.goal_encoder(goal)  # [batch_size, hidden_size]

        steps_encoded = self.step_encoder(paths.view(-1, self.perception_size))  # [batch_size * 9, hidden_size]
        steps_encoded = steps_encoded.view(-1, 9 * steps_encoded.shape[-1])  # [batch_size, 9*hidden_size]

        combined = torch.cat([goal_encoded, steps_encoded], dim=1)  # [batch_size, hidden + 9*hidden]
        mask = self.joint_processor(combined)  # [batch_size, perception_size]
        return mask
    
# # === 1. Inicializace cíle a načtení cest ===
# goal_vector = [
# 0.4036368550095304, 0.001303687810843571, 0.11230509538457473, 0.3382152238515139, 0.40467702736804617, 1.0, 0.0,  1.0 
# ]

# json_manager = GoalManager("/home/citic_gii/my_intrinsic_motivation/data/Data.json")
# paths, *_ = json_manager.collect_similar_goals(goal_vector, tolerance=0.05)

# # === 2. Předzpracování dat ===
# # Předpokládáme, že každá cesta je list 9 kroků, každý krok je vektor percepčního stavu (např. 32 dimenzí)
# # Uprav dle skutečné struktury dat
# goal_tensor = torch.tensor(goal_vector, dtype=torch.float32).unsqueeze(0)  # [1, goal_size]

# # Konverze cest do tensoru: [batch_size, 9, perception_size]
# path_tensors = []
# for path in paths:
#     # Každý path má 9 kroků, každý krok je vektor (např. 32 dimenzí)
#     path_array = np.array([step["perception"] for step in path])  # úprava podle struktury
#     path_tensors.append(torch.tensor(path_array, dtype=torch.float32))

# paths_tensor = torch.stack(path_tensors)  # [batch_size, 9, perception_size]

# # === 3. Inicializace modelu ===
# perception_size = paths_tensor.shape[-1]
# goal_size = len(goal_vector)
# model = PerceptionImportanceANN(perception_size=perception_size, goal_size=goal_size)

# # === 4. Výpočet důležitostní masky ===
# with torch.no_grad():
#     mask_output = model(goal_tensor.expand(paths_tensor.size(0), -1), paths_tensor)

# # === 5. Zobrazení výsledku ===
# for i, mask in enumerate(mask_output):
#     print(f"Maska pro cestu {i}: {mask.numpy()}")

class PerceptionImportanceANN(nn.Module):
    def __init__(self, perception_size=8, goal_size=8, hidden_size=64):
        super().__init__()
        # perception_size: počet pozic v percepčním prostoru
        # goal_size: velikost vektoru cíle
        self.fc1 = nn.Linear(perception_size + goal_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, perception_size)
    
    def forward(self, goal, path):
        """
        goal: torch.Tensor tvaru (goal_size,)
        path: torch.Tensor tvaru (num_steps, perception_size)
        """
        # Průměr přes všechny kroky v cestě
        path_mean = path.mean(dim=0)  # (perception_size,)
        x = torch.cat([goal, path_mean], dim=-1)
        x = F.relu(self.fc1(x))
        importance = torch.sigmoid(self.fc2(x))  # (perception_size,)
        return importance  # hodnoty 0-1 pro každou pozici v perception space
    
goal_vector = [
0.4036368550095304, 0.001303687810843571, 0.11230509538457473, 0.3382152238515139, 0.40467702736804617, 1.0, 0.0,  1.0 
]

json_manager = GoalManager("/home/citic_gii/my_intrinsic_motivation/data/Data.json")
paths, *_ = json_manager.collect_similar_goals(goal_vector, tolerance=0.05)
model = PerceptionImportanceANN()
goal_tensor = torch.tensor(goal_vector, dtype=torch.float32)
path_tensor = torch.tensor(paths[0], dtype=torch.float32)
print(model.forward(goal_tensor, path_tensor))
