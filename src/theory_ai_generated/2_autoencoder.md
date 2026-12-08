# **Implementing a 3D Autoencoder for MNIST in PyTorch**

This is a great project for understanding how autoencoders learn compressed representations of data.

We'll build a **3-dimensional latent-space autoencoder** that learns to reconstruct handwritten MNIST digits.

The interesting part is that we won't just reconstruct images. We'll also explore the latent space and observe how the generated digits change as we move through its three dimensions.

## **1. What we are building**

## **MNIST input**

[Introduction to a machine learning project: Handwritten Digit Recognition | by Md. Tariqul Islam | Medium](https://images.openai.com/static-rsc-4/kez9QBC3JOhXNyWkNiizVyC50IOuE5rijQPlUUkrEmZMBghuDJa_IRujzsm8u-b0iYxzgN_5ZtOTkELAQzHSsf5_q8rBIdH0Q51Qozmu_AzB93S2PtvQ_onFkv9njbDue98UMyH4FjBkQek1ZA7k8t78xeQtcTJlwtCkoSgBU3o?purpose=inline)

[medium.com](https://medium.com/%40tisbuet_18039/introduction-to-a-machine-learning-project-handwritten-digit-recognition-630872fdae8?utm_source=chatgpt.com)

28 × 28 pixels = 784 input features

**Encoder**

784 → 256 → 128 → 3

Latent representation

# **z = (z₁, z₂, z₃)**

Only 3 numbers represent an entire digit image

**Decoder**

3 → 128 → 256 → 784

**Reconstructed MNIST image**

[Convolutional Autoencoder in Pytorch on MNIST dataset | by Eugenia Anello | DataSeries | Medium](https://images.openai.com/static-rsc-4/TGHyy3CgCu5ocTr6oIZD-T7zp2UdEN_TLSZIBHOjmPKMRDoNzB_y5VwUwsLChDFw8oi0LC92DemVx353hkXNPfOQXCdRjgSW8i4Gz8eQVZhULH9JLE5UR4lVEBQY8SsavTacAoro9FMgZTWA-VjehJONzSh1JyojLnWSwJuXk6U?purpose=inline)

[medium.com](https://medium.com/dataseries/convolutional-autoencoder-in-pytorch-on-mnist-dataset-d65145c132ac?utm_source=chatgpt.com)

784 values reshaped into 28 × 28 pixels

Our objective is to minimize the reconstruction loss:

\\[ L = \frac{1}{N}\sum\_{i=1}^{N} \left(x_i-\hat{x}\_i\right)^2 \\]

Here:

- \\(x\\): Original image.
- \\(\hat{x}\\): Reconstructed image.
- \\(N\\): Number of pixels.

We will use a standard deterministic autoencoder, not a variational autoencoder (VAE). This makes the basic encoder-decoder architecture easier to understand.

## **2. Install dependencies**

```
pip install torch torchvision matplotlib numpy scikit-learn
```

## **3. Load the MNIST dataset**

MNIST images are 28 × 28 grayscale images. We'll flatten each image into a vector of 784 values.

```
import torchimport torchvisionimport torchvision.transforms as transformsfrom torch.utils.data import DataLoader# Use GPU if availabledevice = torch.device(    "cuda" if torch.cuda.is_available() else "cpu")print("Using device:", device)# Convert images to tensorstransform = transforms.ToTensor()train_dataset = torchvision.datasets.MNIST(    root="./data",    train=True,    download=True,    transform=transform)test_dataset = torchvision.datasets.MNIST(    root="./data",    train=False,    download=True,    transform=transform)train_loader = DataLoader(    train_dataset,    batch_size=128,    shuffle=True)test_loader = DataLoader(    test_dataset,    batch_size=128,    shuffle=False)
```

## **4. Build the autoencoder**

We'll use fully connected layers.

The encoder compresses 784 input dimensions into 3 latent dimensions. The decoder reconstructs the original image from those 3 numbers.

```
import torch.nn as nnclass Autoencoder(nn.Module):    def __init__(self, latent_dim=3):        super().__init__()        # Encoder        self.encoder = nn.Sequential(            nn.Linear(784, 256),            nn.ReLU(),            nn.Linear(256, 128),            nn.ReLU(),            nn.Linear(128, latent_dim)        )        # Decoder        self.decoder = nn.Sequential(            nn.Linear(latent_dim, 128),            nn.ReLU(),            nn.Linear(128, 256),            nn.ReLU(),            nn.Linear(256, 784),            nn.Sigmoid()        )    def forward(self, x):        # Flatten: (batch, 1, 28, 28)        #       -> (batch, 784)        x = x.view(x.size(0), -1)
```

**Important design decision:** The final encoder layer has no activation function. This allows latent coordinates to take positive or negative values. The decoder uses sigmoid because MNIST pixel intensities are between 0 and 1.

## **5. Train the autoencoder**

We'll use:

- Loss: Mean Squared Error (MSE).
- Optimizer: Adam.
- Epochs: 30 initially.
- Batch size: 128.

```
import torch.optim as optimcriterion = nn.MSELoss()optimizer = optim.Adam(    model.parameters(),    lr=0.001)epochs = 30train_losses = []for epoch in range(epochs):    model.train()    running_loss = 0.0    for images, labels in train_loader:        images = images.to(device)        optimizer.zero_grad()        reconstructed, z = model(images)        loss = criterion(            reconstructed,            images.view(images.size(0), -1)        )        loss.backward()        optimizer.step()        running_loss += loss.item()
```

Plot the training loss:

```
import matplotlib.pyplot as pltplt.figure(figsize=(8, 4))plt.plot(train_losses)plt.xlabel("Epoch")plt.ylabel("MSE Loss")plt.title("Autoencoder Training Loss")plt.grid()plt.show()
```

## **6. Compare original and reconstructed images**

Now let's see whether our autoencoder has learned meaningful representations.

```
model.eval()images, labels = next(iter(test_loader))images = images.to(device)with torch.no_grad():    reconstructed, latent = model(images)reconstructed = reconstructed.cpu().numpy()original = images.cpu().numpy()fig, axes = plt.subplots(2, 10, figsize=(15, 4))for i in range(10):    # Original    axes[0, i].imshow(        original[i, 0],        cmap="gray"    )    axes[0, i].axis("off")    # Reconstructed    axes[1, i].imshow(        reconstructed[i].reshape(28, 28),        cmap="gray"    )    axes[1, i].axis("off")axes[0, 0].set_ylabel("Original")axes[1, 0].set_ylabel("Reconstructed")plt.tight_layout()
```

At this point, you have a working autoencoder.

Now comes the interesting part.

## **7. Visualize the 3-dimensional latent space**

This is the central experiment.

For every MNIST image, the encoder produces three coordinates:

\\[ z = (z_1,z_2,z_3) \\]

For example:

```
Image 1 (digit 0) -> [ 0.42, -1.23,  0.87]
Image 2 (digit 7) -> [-0.31,  0.52, -0.64]
Image 3 (digit 3) -> [ 1.12,  0.33,  0.21]
```

These are illustrative values, not actual model outputs.

Let's encode the entire test dataset and visualize the points in 3D.

```
import numpy as npmodel.eval()all_latents = []all_labels = []with torch.no_grad():    for images, labels in test_loader:        images = images.to(device)        _, z = model(images)        all_latents.append(z.cpu().numpy())        all_labels.append(labels.numpy())all_latents = np.concatenate(all_latents, axis=0)all_labels = np.concatenate(all_labels, axis=0)print("Latent shape:", all_latents.shape)
```

Expected output:

```
Latent shape: (10000, 3)
```

### **Plot the latent space**

```
from mpl_toolkits.mplot3d import Axes3Dfig = plt.figure(figsize=(11, 8))ax = fig.add_subplot(111, projection="3d")scatter = ax.scatter(    all_latents[:, 0],    all_latents[:, 1],    all_latents[:, 2],    c=all_labels,    cmap="tab10",    s=5,    alpha=0.5)ax.set_xlabel("Latent dimension 1")ax.set_ylabel("Latent dimension 2")ax.set_zlabel("Latent dimension 3")ax.set_title("MNIST 3D Latent Space")plt.colorbar(    scatter,    label="Digit class")plt.show()
```

[Uniform Autoencoder with Latent Flow Matching: Learning Robust Representations via Bounded Spaces - Tayfun Ünal, Ünver Çiftçi | Academic Research](https://images.openai.com/static-rsc-4/kEkNbiZMxl-pBa1CtjVj9EY-mQLWD2MJCPu6HEsMT0OTH_NEGdBM8TQjYcDqcaeZF4UBbwSVy6RZEfv8WCvgPx4e8S_YExeSwQcasNdW6bWr0VWPu4wia-PeTgeg3rAutLZ7x0uB_IIqkXwCbGM9fwjujatoZUB6mFFwwpr-YmQ?purpose=inline)

[tayfununal.github.io](https://tayfununal.github.io/Article-3/?utm_source=chatgpt.com)

**What you should observe:**

- Each dot represents one MNIST image.
- Its color represents the actual digit label.
- Similar digits may occupy nearby regions.
- Different digits may form partially separated clusters.

One important point: a standard autoencoder is not explicitly trained to separate digit classes. Therefore, don't expect ten perfectly separated clusters.

## **8. Decode different points in latent space**

Now we can directly manipulate the latent representation.

Suppose we have:

\\[ z = (z_1,z_2,z_3) \\]

We can choose any point and pass it through the decoder:

\\[ \hat{x} = Decoder(z) \\]

Let's create a helper function.

```
def generate_digit(z):    model.eval()    z = torch.tensor(        z,        dtype=torch.float32    ).reshape(1, 3).to(device)    with torch.no_grad():        generated = model.decoder(z)    generated = generated.cpu().numpy()    return generated.reshape(28, 28)# Exampledigit = generate_digit([0.5, 0.2, -0.5])plt.figure(figsize=(3, 3))plt.imshow(digit, cmap="gray")plt.axis("off")plt.title("Generated digit")plt.show()
```

Notice something important: this image is generated directly from three coordinates. We didn't provide an MNIST image to the decoder.

## **9. Move through the latent space in a 2D grid**

Let's fix the third dimension and vary the first two dimensions.

For example:

\\[ z_3 = 0 \\]

Then we can explore:

\\[ z_1 \in [-3,3] \\]

\\[ z_2 \in [-3,3] \\]

Each location generates a different image.

First, let's calculate reasonable coordinate ranges from our actual encoded dataset.

```
# Use percentiles to avoid extreme outliersz_min = np.percentile(all_latents, 2, axis=0)z_max = np.percentile(all_latents, 98, axis=0)print("Minimum:", z_min)print("Maximum:", z_max)
```

Now create a grid of generated digits.

```
def plot_latent_grid(fixed_z3=0.0, n=10):    z1_values = np.linspace(        z_min[0], z_max[0], n    )    z2_values = np.linspace(        z_min[1], z_max[1], n    )    fig, axes = plt.subplots(        n, n,        figsize=(12, 12)    )    for i, z2 in enumerate(z2_values):        for j, z1 in enumerate(z1_values):            z = [z1, z2, fixed_z3]            digit = generate_digit(z)            axes[n-1-i, j].imshow(                digit,                cmap="gray"            )            axes[n-1-i, j].axis("off")    plt.suptitle(        f"Latent Space Exploration (z3={fixed_z3:.2f})"    )    plt.tight_layout()    plt.show()
```

[Convolutional Variational Autoencoder  |  TensorFlow Core](https://images.openai.com/static-rsc-4/D7pPCFwFEmedEXuK4oBJzqNS7ZdxcFn0EWZVAA0iVqZ2Qm4CvNbaOvG1Cf5WAyJRAK9DUD4OBEx33Sb7XF6_jtG9GphoyOpEvXiETg0yDWGV8X8C7Afyvo6Q2LMqaDw2Y1JzYfkJP8eCCX1dnW5vDc_L7ySDkBIlKXpKZmhsCf8?purpose=inline)

[tensorflow.org](https://www.tensorflow.org/tutorials/generative/cvae?utm_source=chatgpt.com)

This grid is particularly interesting.

Moving horizontally changes \\(z_1\\). Moving vertically changes \\(z_2\\).

You might see:

- A 3 gradually transforming into an 8.
- A 1 gradually transforming into a 7.
- A digit becoming thicker or thinner.
- Different handwritten styles emerging.

These are possibilities, not guaranteed outcomes. The decoder may also produce blurry or meaningless images in regions it hasn't learned well.

## **10. Interactive latent-space exploration with sliders**

This is probably the most exciting part of the project.

Instead of manually changing coordinates in code, let's create three sliders.

You will be able to change:

- Slider 1: \\(z_1\\)
- Slider 2: \\(z_2\\)
- Slider 3: \\(z_3\\)

And immediately see the reconstructed digit change.

Install the widget dependency:

```
pip install ipywidgets
```

In a Jupyter notebook, run:

```
import ipywidgets as widgetsfrom IPython.display import display, clear_output# Three slidersz1_slider = widgets.FloatSlider(    value=0,    min=float(z_min[0]),    max=float(z_max[0]),    step=0.05,    description="Z1",    continuous_update=True)z2_slider = widgets.FloatSlider(    value=0,    min=float(z_min[1]),    max=float(z_max[1]),    step=0.05,    description="Z2",    continuous_update=True)z3_slider = widgets.FloatSlider(    value=0,    min=float(z_min[2]),    max=float(z_max[2]),    step=0.05,    description="Z3",    continuous_update=True)output = widgets.Output()def update_digit(z1, z2, z3):    digit = generate_digit([z1, z2, z3])
```

**Conceptual preview of the interactive experiment**

This is a conceptual coordinate explorer, not connected to your trained PyTorch model.

# **(0.0, 0.0, 0.0)**

Selected latent coordinates

Illustration of moving through three-dimensional coordinates

**Z1**

0.0

**Z2**

0.0

**Z3**

0.0

Reset coordinates

The Jupyter sliders above are the actual implementation that will interact with your trained decoder.

## **11. An additional experiment: interpolate between two digits**

This is another excellent way to understand latent spaces.

Suppose you encode an image of digit 3 and an image of digit 8.

Let their latent representations be:

\\[ z_A = Encoder(x_A) \\]

\\[ z_B = Encoder(x_B) \\]

We can interpolate between them:

\\[ z(t) = (1-t)z_A + tz_B \\]

where \\(t\\) varies from 0 to 1.

```
def interpolate_digits(index_a, index_b, steps=10):    model.eval()    image_a, _ = test_dataset[index_a]    image_b, _ = test_dataset[index_b]    with torch.no_grad():        x_a = image_a.view(1, 784).to(device)        x_b = image_b.view(1, 784).to(device)        z_a = model.encoder(x_a)        z_b = model.encoder(x_b)        interpolated_images = []        for t in np.linspace(0, 1, steps):            z = (1-t) * z_a + t * z_b            generated = model.decoder(z)            interpolated_images.append(                generated.cpu().numpy().reshape(28, 28)            )    fig, axes = plt.subplots(        1, steps,        figsize=(16, 3)    )    for i, image in enumerate(interpolated_images):        axes[i].imshow(image, cmap="gray")        axes[i].set_title(f"t={i/(steps-1):.1f}")
```

You should observe how the decoder transforms one representation into another along a straight line in latent space.

## **12. What you should understand from this project**

There are three important concepts to take away.

| Experiment      | What you learn                                    |
| --------------- | ------------------------------------------------- |
| Reconstruction  | How an encoder-decoder learns compression         |
| 3D scatter plot | How images are represented in latent space        |
| Latent grid     | How changing coordinates changes generated images |
| Interpolation   | How representations transition between examples   |

### **One important limitation**

A standard autoencoder minimizes reconstruction error. It does not explicitly enforce a smooth, continuous, or well-organized latent distribution.

Consequently:

- Some latent regions might produce good digits.
- Other regions might produce blurry or nonsensical images.
- Interpolations might not always look smooth.

If you want to take this project further, the natural next step is a **Variational Autoencoder (VAE)**.

A VAE learns a structured latent distribution, typically:

\\[ z \sim \mathcal{N}(\mu,\sigma^2) \\]

It introduces a KL-divergence loss alongside reconstruction loss, encouraging a more organized latent space.

## **Suggested project progression**

1. **Stage 1 — Basic Autoencoder**

   Implement the PyTorch model and reconstruct MNIST.

   Current project
2. **Stage 2 — 3D Latent Visualization**

   Plot all 10,000 test images in 3D and color them according to digit labels.
3. **Stage 3 — Latent Manipulation**

   Move through the three dimensions and observe how the decoder changes its output.
4. **Stage 4 — Variational Autoencoder**

   Compare the latent organization and interpolation quality of an AE against a VAE.

**My recommendation:** Spend the most time on stages 2 and 3. The real learning opportunity is understanding that a neural network can transform a 784-dimensional image into a point in a 3D coordinate system, and that a decoder can turn that point back into an image. This is the foundation of understanding latent representations in generative models.