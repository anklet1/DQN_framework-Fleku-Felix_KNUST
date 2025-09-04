# evaluate file for DQN-based database repair agent
import torch
from dqn_agent import DQNetwork
from db_env import DBRepairEnv
import numpy as np
import time

def evaluate(model, env, episodes=1):
    total_correct = 0
    total_attempts = 0
    total_time = 0

    state = env.reset()
    total_corrupted_rows = len(env.corrupted_rows)

    for ep in range(episodes):
        state = torch.FloatTensor(state).unsqueeze(0)
        done = False
        row_index = 0

        while not done:
            start_time = time.time()
            with torch.no_grad():
                q_values = model(state)
                action = torch.argmax(q_values).item()
            elapsed = time.time() - start_time
            total_time += elapsed

            next_state, reward, done = env.step(action)

            if reward > 0:
                total_correct += 1
            if reward != 0:
                total_attempts += 1

            row_index += 1
            if next_state is not None:
                state = torch.FloatTensor(next_state).unsqueeze(0)

    accuracy = total_correct / total_attempts if total_attempts > 0 else 0
    recall = total_correct / total_corrupted_rows if total_corrupted_rows > 0 else 0
    avg_time = total_time / total_attempts if total_attempts > 0 else 0

    print(f"\nEvaluation Results:")
    print(f"Total Corrupted Rows (Ground Truth): {total_corrupted_rows}")
    print(f"Total Correct Repairs (TP): {total_correct}")
    print(f"Total Attempts: {total_attempts}")
    print(f"Accuracy: {accuracy:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"Avg Time per Repair: {avg_time:.6f} sec")

    # ✅ Save results to a text file
    with open("evaluation_results.txt", "w") as f:
        f.write("Evaluation Results:\n")
        f.write(f"Total Corrupted Rows (Ground Truth): {total_corrupted_rows}\n")
        f.write(f"Total Correct Repairs (TP): {total_correct}\n")
        f.write(f"Total Attempts: {total_attempts}\n")
        f.write(f"Accuracy: {accuracy:.2f}\n")
        f.write(f"Recall: {recall:.2f}\n")
        f.write(f"Avg Time per Repair: {avg_time:.6f} sec\n")

    # ✅ Save repaired output
    env.df.to_csv("data/repaired_output.csv", index=False)

if __name__ == "__main__":
    env = DBRepairEnv() #(data_path="data/mydata.csv") 
    model = DQNetwork(input_dim=env.state_dim, output_dim=len(env.action_space))
    model.load_state_dict(torch.load("trained_dqn.pth"))
    model.eval()

    evaluate(model, env, episodes=1)


    # Saves repaired data to CSV
    env.df.to_csv("data/repaired_output.csv", index=False)
