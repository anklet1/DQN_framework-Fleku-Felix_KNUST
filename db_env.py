# environment for database repair tasks

import pandas as pd
import numpy as np


class DBRepairEnv:
    def __init__(self, data_path="data/dummy_data.csv", error_rate=0.1):
        self.original_df = pd.read_csv(data_path)
        self.df = self.original_df.copy()
        self.error_rate = error_rate
        self.current_index = 0

        self.corrupted_rows = set()  

        self.inject_errors()

        self.num_columns = len(self.df.columns)
        self.action_space = [0, 1]
        self.state_dim = self.num_columns

    def inject_errors(self):
        self.corrupted_rows.clear()
        for idx, row in self.df.iterrows():
            for col in self.df.columns:
                if self.df[col].dtype in [np.float64, np.int64]:
                    if np.random.rand() < self.error_rate:
                        self.df.at[idx, col] = self.df[col].mean() * np.random.rand()
                        self.corrupted_rows.add(idx)

    def reset(self):
        self.df = self.original_df.copy()
        self.current_index = 0
        self.inject_errors()
        return self.df.iloc[self.current_index].values

    def step(self, action):
        reward = 0
        done = False

        row_idx = self.current_index
        is_corrupted = row_idx in self.corrupted_rows

        if action == 1:  # Agent chooses to repair
            if is_corrupted:
                reward = 1  # Correct repair
            else:
                reward = -1  # Unnecessary repair

        self.current_index += 1
        if self.current_index >= len(self.df):
            done = True
            return None, reward, done

        next_state = self.df.iloc[self.current_index].values
        return next_state, reward, done
