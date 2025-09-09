import pandas as pd
import torch
list = pd.read_table("data/label.txt", header=None, dtype=str)
print(torch.cuda.is_available())
print(list[0])