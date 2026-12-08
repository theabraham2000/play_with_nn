Let's build this from scratch using **PyTorch**, step by step. By the end, you'll have a working neural network that recognizes handwritten digits (0–9) from the MNIST dataset, trains on the images, evaluates its accuracy, and displays its predictions.

We'll use a simple **Fully Connected Neural Network (FCNN)** with one hidden layer containing 500 neurons and ReLU activation.

# **1. Understand what we're building**

[Simple Neural Network on MNIST](https://images.openai.com/static-rsc-4/VypHoVb1Bi60nI9tBawEgs0tajE88uhVPaEHPpqwr567GbbkQeuumVML2vQlGgCCxGFweYAjUjMoKWM8q15keSueC-PP2kXv-OakxAhTGhsl0dOSCDRAgRzI_BVWwEz3fUQTsrdRppFmubeJpyIaumnIU2-HnZ9PVP_dEHiQc2g?purpose=inline)

[olm.vn](https://olm.vn/chu-de/simple-neural-network-on-mnist-2277546750?utm_source=chatgpt.com)

MNIST contains:

- 60,000 training images.
- 10,000 testing images.
- Each image is 28 × 28 pixels.
- Each image represents a digit from 0 to 9.
- Each pixel has a grayscale intensity between 0 and 255.

Our neural network will have this architecture:

## **Neural network architecture**

**Input layer**

28 × 28 image = 784 input features

**Hidden layer**

500 neurons

ReLU activation

**Output layer**

10 neurons

One for each digit (0–9)

Prediction

Digit with the highest output score

Mathematically:

\\[ 784 \xrightarrow{\text{Linear}} 500 \xrightarrow{\text{ReLU}} 500 \xrightarrow{\text{Linear}} 10 \\]

# **2. Install and import libraries**

Install PyTorch and torchvision:

```
pip install torch torchvision matplotlib
```

Import the required libraries:

```
import torchimport torch.nn as nnimport torch.optim as optimimport torchvisionimport torchvision.transforms as transformsimport matplotlib.pyplot as plt
```

Let's also check whether a GPU is available:

```
device = torch.device(    "cuda" if torch.cuda.is_available() else "cpu")print("Using device:", device)
```

**Why do we need these libraries?**

| Library     | Purpose                 |
| ----------- | ----------------------- |
| torch       | Tensor operations       |
| torch.nn    | Neural network layers   |
| torch.optim | Optimization algorithms |
| torchvision | MNIST dataset           |
| matplotlib  | Visualization           |

# **3. Load the MNIST dataset**

First, define a transformation.

```
transform = transforms.ToTensor()
```

`ToTensor()` does two important things:

1. Converts an image into a PyTorch tensor.
2. Converts pixel values from `[0, 255]` into `[0, 1]`.

Now download and load MNIST:

```
train_dataset = torchvision.datasets.MNIST(    root="./data",    train=True,    transform=transform,    download=True)test_dataset = torchvision.datasets.MNIST(    root="./data",    train=False,    transform=transform,    download=True)
```

Let's create DataLoaders:

```
train_loader = torch.utils.data.DataLoader(    dataset=train_dataset,    batch_size=64,    shuffle=True)test_loader = torch.utils.data.DataLoader(    dataset=test_dataset,    batch_size=64,    shuffle=False)
```

**What is a DataLoader?**

Instead of feeding all 60,000 images into the network simultaneously, we divide them into batches.

For example:

- Total training images: 60,000
- Batch size: 64
- Approximately 938 batches per epoch.

`shuffle=True` randomizes the training images at the beginning of each epoch.

Let's inspect the dataset:

```
print("Training samples:", len(train_dataset))print("Testing samples:", len(test_dataset))images, labels = next(iter(train_loader))print("Image batch shape:", images.shape)print("Label batch shape:", labels.shape)
```

Expected output:

```
Training samples: 60000
Testing samples: 10000

Image batch shape: torch.Size([64, 1, 28, 28])
Label batch shape: torch.Size([64])
```

Notice that the image shape is:

\\[ (64,1,28,28) \\]

This represents:

- 64 images.
- 1 color channel (grayscale).
- 28 pixels in height.
- 28 pixels in width.

# **4. Visualize the MNIST dataset**

Before training, let's see what our data looks like.

```
images, labels = next(iter(train_loader))fig, axes = plt.subplots(2, 5, figsize=(10, 5))for i, ax in enumerate(axes.flat):    ax.imshow(images[i].squeeze(), cmap="gray")    ax.set_title(f"Label: {labels[i].item()}")    ax.axis("off")plt.tight_layout()plt.show()
```

[Azure Machine Learning Service for Kubernetes Architects: Deploy Your First Model on AKS with AZ CLI v2 | by Joseph Masengesho | Medium](https://images.openai.com/static-rsc-4/zSYpDmvjS4B8Djc7mP0nIPhYGTlUhvk760DLrCZ-T25bh8H_xueEB5TVqvMXPQJE8k-djRHwVNJ_urvPzMqNgSF3WjyvzyC3URRJMau_z_f9yNmhfQqbMeK8Lw3TF8M6QQaKC21TdCPFjrsbvRcCQJff_1yhfUUoncOh3fMEiQw?purpose=inline)

[medium.com](https://medium.com/%40jmasengesho/azure-machine-learning-service-for-kubernetes-architects-deploy-your-first-model-on-aks-with-az-440ada47b4a0?utm_source=chatgpt.com)

A few things to understand:

- `squeeze()` removes the unnecessary channel dimension.
- `imshow()` displays the image.
- `labels[i]` gives us the correct digit.

# **5. Create the neural network**

This is the most important part.

We will create a neural network using `nn.Module`.

```
class NeuralNetwork(nn.Module):    def __init__(self):        super(NeuralNetwork, self).__init__()        self.flatten = nn.Flatten()        self.fc1 = nn.Linear(784, 500)        self.relu = nn.ReLU()        self.fc2 = nn.Linear(500, 10)    def forward(self, x):        x = self.flatten(x)        x = self.fc1(x)        x = self.relu(x)        x = self.fc2(x)        return x
```

Let's understand each component.

**A. Flatten**

```
self.flatten = nn.Flatten()
```

Our original image has dimensions:

\\[ 28 \times 28 = 784 \\]

A fully connected layer expects a one-dimensional feature vector per image.

Therefore:

```
Before: [64, 1, 28, 28]
After:  [64, 784]
```

**B. First fully connected layer**

```
self.fc1 = nn.Linear(784, 500)
```

This connects 784 input features to 500 neurons.

Mathematically:

\\[ h = Wx+b \\]

Where:

- \\(x\\): input vector (784 features).
- \\(W\\): weight matrix (500 × 784).
- \\(b\\): bias vector (500 values).
- \\(h\\): hidden layer output.

**C. ReLU activation**

```
self.relu = nn.ReLU()
```

ReLU is defined as:

\\[ ReLU(x)=\max(0,x) \\]

It replaces negative values with zero and keeps positive values unchanged.

**D. Output layer**

```
self.fc2 = nn.Linear(500, 10)
```

This produces 10 values, corresponding to the 10 possible digits.

We don't explicitly apply softmax here because we'll use `CrossEntropyLoss`, which handles the necessary log-softmax operation internally.

Instantiate the model:

```
model = NeuralNetwork().to(device)print(model)
```

Expected architecture:

```
NeuralNetwork(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (fc1): Linear(in_features=784, out_features=500)
  (relu): ReLU()
  (fc2): Linear(in_features=500, out_features=10)
)
```

# **6. Define the loss function and optimizer**

We need two things before training.

**Loss function**

```
criterion = nn.CrossEntropyLoss()
```

Cross entropy measures how far the model's predictions are from the correct labels.

For example:

```
Actual digit: 7

Predicted scores:
0: 0.02
1: 0.01
2: 0.03
3: 0.04
4: 0.02
5: 0.01
6: 0.03
7: 0.80
8: 0.02
9: 0.02
```

A high score for the correct digit generally results in a lower loss.

**Optimizer**

```
optimizer = optim.Adam(    model.parameters(),    lr=0.001)
```

Adam updates the weights and biases to minimize the loss.

Our learning rate is:

\\[ \alpha=0.001 \\]

# **7. Train the neural network**

Now let's implement the training loop.

```
num_epochs = 5for epoch in range(num_epochs):    model.train()    running_loss = 0.0    for images, labels in train_loader:        images = images.to(device)        labels = labels.to(device)        # Forward pass        outputs = model(images)        # Calculate loss        loss = criterion(outputs, labels)        # Clear previous gradients        optimizer.zero_grad()        # Backpropagation        loss.backward()        # Update weights        optimizer.step()        running_loss += loss.item()    epoch_loss = running_loss / len(train_loader)    print(        f"Epoch [{epoch+1}/{num_epochs}], "        f"Loss: {epoch_loss:.4f}"    )
```

Let's understand the training process.

## **Training loop**

1. **Forward pass**

   `outputs = model(images)`

   The images pass through the network and produce predictions.
2. **Calculate loss**

   `loss = criterion(outputs, labels)`

   Compare predictions against actual labels.
3. **Zero gradients**

   `optimizer.zero_grad()`

   Clear gradients from the previous iteration.
4. **Backpropagation**

   `loss.backward()`

   Calculate gradients of the loss with respect to model parameters.
5. **Update weights**

   `optimizer.step()`

   Adam uses the gradients to update the network parameters.

This entire process happens for every batch.

One epoch means the network has processed the entire training dataset once.

With five epochs, the network sees all 60,000 training images five times.

# **8. Test the neural network**

Training is complete. Now let's evaluate its performance on the 10,000 test images.

Important: The test dataset was not used to update the network weights.

```
model.eval()correct = 0total = 0with torch.no_grad():    for images, labels in test_loader:        images = images.to(device)        labels = labels.to(device)        outputs = model(images)        _, predicted = torch.max(outputs, 1)        total += labels.size(0)        correct += (predicted == labels).sum().item()accuracy = 100 * correct / totalprint(f"Test Accuracy: {accuracy:.2f}%")
```

Understand these two lines:

```
_, predicted = torch.max(outputs, 1)
```

The model generates 10 scores per image.

`torch.max(outputs, 1)` finds the index of the highest score.

That index is our predicted digit.

For example:

```
Output:    [0.1, 0.2, 0.1, 0.8, 0.1, ...]
Prediction: 3
```

`torch.no_grad()` disables gradient calculations because we are only evaluating the model.

You should generally achieve accuracy in the high 97% range after five epochs, although the actual result depends on initialization and training conditions.

# **9. Visualize predictions**

Now for the fun part: let's see what our network actually predicts.

We'll display 10 test images with their actual and predicted labels.

```
model.eval()images, labels = next(iter(test_loader))images = images.to(device)with torch.no_grad():    outputs = model(images)    _, predictions = torch.max(outputs, 1)images = images.cpu()predictions = predictions.cpu()fig, axes = plt.subplots(2, 5, figsize=(12, 5))for i, ax in enumerate(axes.flat):    ax.imshow(images[i].squeeze(), cmap="gray")    actual = labels[i].item()    predicted = predictions[i].item()    ax.set_title(        f"Actual: {actual} | Predicted: {predicted}"    )    ax.axis("off")plt.tight_layout()plt.show()
```

You can inspect whether the predicted digit matches the actual digit.

# **10. Complete code in one place**

Once you understand each section, here's the complete implementation you can copy into a single Python file or Jupyter notebook.

```
import torchimport torch.nn as nnimport torch.optim as optimimport torchvisionimport torchvision.transforms as transformsimport matplotlib.pyplot as plt# ----------------------------------# 1. Device# ----------------------------------device = torch.device(    "cuda" if torch.cuda.is_available() else "cpu")print("Device:", device)# ----------------------------------# 2. Load MNIST# ----------------------------------transform = transforms.ToTensor()train_dataset = torchvision.datasets.MNIST(    root="./data",    train=True,    transform=transform,    download=True)test_dataset = torchvision.datasets.MNIST(
```

# **11. Understand what the network has learned**

There are three important concepts worth remembering.

| Concept             | What it does              |
| ------------------- | ------------------------- |
| Forward propagation | Computes predictions      |
| Loss function       | Measures prediction error |
| Backpropagation     | Computes gradients        |
| Optimizer           | Updates weights           |

Your network has the following number of trainable parameters:

**First layer:**

\\[ 784 \times 500 + 500 = 392,500 \\]

**Output layer:**

\\[ 500 \times 10 + 10 = 5,010 \\]

**Total:**

\\[ \boxed{397,510 \text{ parameters}} \\]

That's nearly 400,000 parameters in a relatively simple neural network!

## **12. What to learn next**

After completing this experiment, I recommend progressing in this order:

1. **Experiment with hidden neurons:** Change 500 to 128, 256, or 1024. Observe how accuracy and training time change.
2. **Experiment with learning rates:** Try 0.01, 0.001, and 0.0001.
3. **Add another hidden layer:** Try `784 → 500 → 256 → 10`.
4. **Understand overfitting:** Compare training accuracy against testing accuracy.
5. **Build a CNN:** Replace the fully connected architecture with convolutional layers.

**One particularly important exercise:** Try changing `nn.ReLU()` to `nn.Sigmoid()` and train the network again. Compare the results. This will help you understand why ReLU is commonly used in hidden layers of modern neural networks.