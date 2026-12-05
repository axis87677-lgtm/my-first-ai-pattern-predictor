from torch import nn, optim, torch



x = torch.tensor([[3],[4], [5], [6], [7]], dtype=torch.float32)
y = torch.tensor([[0],[0],[1],[1],[1]], dtype=torch.float32)

class AI(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x)


myAI = AI()

loss_func = nn.BCEWithLogitsLoss()
optimizer = optim.SGD(myAI.parameters(), lr=0.01)

for epoch in range(1000):
    predicitions =myAI(x)
    loss = loss_func(predicitions, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss.item():.4f}")

myAI.eval()

with torch.no_grad():
    test = torch.tensor([[8]], dtype=torch.float32)
    prediction = myAI(test)
    probability = prediction.sigmoid()
    print("answer", round(probability.item()))
