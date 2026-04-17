import argparse
import imageio
import pygame
import os
import numpy as np
from stable_baselines3 import PPO
from environment import DoublePendulumEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--save_gif', type=str, default=None)
    args = parser.parse_args()

    env = DoublePendulumEnv()
    
    if os.path.exists(args.model_path) or os.path.exists(args.model_path + '.zip'):
        model = PPO.load(args.model_path, env=env)
    else:
        model = None
        print("Model not found. Running random actions.")

    obs, info = env.reset()
    frames = []
    
    for _ in range(500):
        if model is not None:
            action, _states = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()
            
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        if args.save_gif:
            frame = pygame.surfarray.array3d(env.screen)
            frame = np.transpose(frame, (1, 0, 2))
            frames.append(frame)
            
        if terminated or truncated:
            obs, info = env.reset()
            
    env.close()

    if args.save_gif and len(frames) > 0:
        os.makedirs(os.path.dirname(args.save_gif), exist_ok=True)
        imageio.mimsave(args.save_gif, frames, fps=60)

if __name__ == "__main__":
    main()
