import gymnasium as gym
import gymnasium_robotics
import numpy as np
import time

# Vytvoření prostředí
env = gym.make('FetchReach-v4', render_mode='human')
obs, info = env.reset()

# Definujeme cíl
desired_pos = np.array([1.3, 0.75, 0.5])
env.unwrapped.goal = desired_pos.copy()
obs["desired_goal"] = desired_pos.copy()

# Délka jednoho kroku
dt = 0.04  # FetchReach používá 25 Hz → dt ~0.04 s

print("Spouštím lineární predikci...\n")

for step in range(50):
    print(f"STEP {step}")

    # Náhodná akce [-1,1] pro každou osu + gripper
    action = np.random.uniform(low=-1, high=1, size=4)

    # Skutečná aktuální pozice end-effectoru
    current_pos = obs["achieved_goal"].copy()
    print("Current position:", current_pos)

    # 🔮 Lineární predikce: Δp ≈ action * dt
    predicted_pos = current_pos + action[:3] * dt
    print("Predicted next position:", predicted_pos)

    # Skutečný krok v env
    obs, reward, terminated, truncated, info = env.step(action)
    real_pos = obs["achieved_goal"].copy()
    print("Real next position:", real_pos)

    # Porovnání predikce a reality
    error = np.linalg.norm(predicted_pos - real_pos)
    print("Prediction error:", error)
    print("-------------------------\n")

    time.sleep(1.0)

    if terminated or truncated:
        obs, info = env.reset()
        env.unwrapped.goal = desired_pos.copy()
        obs["desired_goal"] = desired_pos.copy()
        print("Environment reset.\n")

env.close()
 