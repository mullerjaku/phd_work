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

        # Goal encoding
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_size, hidden_size),
            nn.ReLU()
        )

        # Encoding of the individual path steps
        self.step_encoder = nn.Sequential(
            nn.Linear(perception_size, hidden_size),
            nn.ReLU()
        )

        # Concatenate all encoded steps and the goal
        self.joint_processor = nn.Sequential(
            nn.Linear(hidden_size * 9 + hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, perception_size),  # output mask
            nn.Sigmoid()  # 0-1: importance of each perception dimension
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
    


class PerceptionImportanceANN(nn.Module):
    def __init__(self, perception_size=8, goal_size=8, hidden_size=64):
        super().__init__()
        # perception_size: number of positions in the perception space
        # goal_size: size of the goal vector
        self.fc1 = nn.Linear(perception_size + goal_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, perception_size)
    
    def forward(self, goal, path):
        """
        goal: torch.Tensor tvaru (goal_size,)
        path: torch.Tensor tvaru (num_steps, perception_size)
        """
        # Mean over all path steps
        path_mean = path.mean(dim=0)  # (perception_size,)
        x = torch.cat([goal, path_mean], dim=-1)
        x = F.relu(self.fc1(x))
        importance = torch.sigmoid(self.fc2(x))  # (perception_size,)
        return importance  # values 0-1 for each position in the perception space
    
goal_vector = [
0.4036368550095304, 0.001303687810843571, 0.11230509538457473, 0.3382152238515139, 0.40467702736804617, 1.0, 0.0,  1.0 
]

json_manager = GoalManager("/home/citic_gii/my_intrinsic_motivation/data/Data.json")
paths, *_ = json_manager.collect_similar_goals(goal_vector, tolerance=0.05)
model = PerceptionImportanceANN()
goal_tensor = torch.tensor(goal_vector, dtype=torch.float32)
path_tensor = torch.tensor(paths[0], dtype=torch.float32)
print(model.forward(goal_tensor, path_tensor))
