from torch import nn, optim, torch



X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
])

Y = torch.tensor([
    [5.0],
    [7.0],
    [9.0],
    [11.0],
    [13.0],
])

class MyAI(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer = nn.Linear(1,1)

    def forward(self, x):
        return self.layer(x)

loss_function = nn.MSELoss()


ai = MyAI()

optimizer = optim.SGD(ai.parameters(), lr=0.01)


for epoch in range(1000):

    predictions = ai(X)

    loss = loss_function(predictions, Y)

    optimizer.zero_grad()

    loss.backward()


    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, Loss: {loss.item()}")

ai.eval()


with torch.no_grad():
    test_input = torch.tensor([[10.0]])
    prediction = ai(test_input)

    print("prediction:", prediction.item())
    print("Weight:", ai.layer.weight.item())
    print("Bias:", ai.layer.bias.item())
