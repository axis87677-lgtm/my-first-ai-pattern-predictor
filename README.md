# learning to build AI

DAY 2:
I'm building somethign slightly each day with new challgneges to learn how ai works and have the skills to make them using pytorch.


with my second ai i learned the squarded loss  equation for helping me understand how the loss function works 
loss = (prediction - Y)^2

derivation prediction = (old_weight x input) + old_bias
new weight = old_weight - (lr x 2(prediction - correct_answer) x input)
new bias = old_bias - (lr x 2(prediction - correct_answer))


I've also been learning what the optimizer SGD and the nn.Module is for what a layer is and how tensor objects work like I learned they aren't recognized as normal python numbers so I had to use dtype and make it a 32bit float number like no the basic chain of loss -> backpropogation -> SGD -> optimized



I'm having fun I plan to implement this into a quantum circuit tomorrow or day after depending how I feel

