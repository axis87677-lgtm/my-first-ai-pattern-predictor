from torch import nn, optim, torch



X = torch.tensor([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
    [7],
    [8]
], dtype=torch.float32)


Y = torch.tensor([
    [0],
    [0],
    [0],
    [0],
    [1],
    [1],
    [1],
    [1]
], dtype=torch.float32)

class Ai(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x)

loss_function = nn.MSELoss()
myAI = Ai()

optimizer = optim.SGD(myAI.parameters(), lr=0.01)

for epoch in range(1000):

    predictions = myAI(X)
    loss = loss_function(predictions, Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(epoch, loss.item())
myAI.eval()

with torch.no_grad():
    test = torch.tensor([[9]], dtype=torch.float32)
    prediction = myAI(test)
    print("prediction:", int(prediction.item()))
