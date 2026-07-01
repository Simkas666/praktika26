import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Устройство:", device)

x = torch.rand(5000, 5000).to(device)
y = torch.rand(5000, 5000).to(device)

z = torch.matmul(x, y)

print("Готово")