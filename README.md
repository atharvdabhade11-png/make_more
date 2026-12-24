# make_more

neural network to make new words based on input set of data (character prediction model)

---

# Lessons Learned – Part 1

### 1. Bigram Data Processing
- how to use data for bigram properly using zip, lambda function's, items and sorted

### 2. Counting Method
- in the counting method use of dictionary to store repeating biagram's and visualize using matplotlib

### 3. Tensor Operations
- optimizing narray-tensors and torch sum(input,dim,keepdim,dtype)

### 4. Broadcasting Rules
- each tensor has at least one dimension
- when iterating over the dimension sizes starting at the trailing dimension the dimension sizes must either be equal,one of them is 1 or one of them does not exist

### 5. Model Smoothing
- model smoothing in counting method using N+1 to avoid infinite loss on zero occuring bigrams

### 6. Likelihood
- understanding likelihood log likelihood negative log likelihood and avg of negative log likelihood

### 7. One Hot Encoding
- understanding one hot encoding

```python
import torch.nn.functional as F
xenc=F.one_hot(xs,num_classes=27).float()
```

### 8. Gradient Descent
- creating logits and loss function to apply gradient descent on

### 9. Regularization
- smoothing out in gradient descent by adding 0.01*(w**2).mean() to loss

---

# Lessons Learned – Part 2

### 1. Dataset Construction
- creating dataset by chopping and adding

```python
context=[1:]+[ix]
```

### 2. Dataset Splitting
- spliting the dataset into 80% training split 10% dev/validation split and 10% test split

### 3. Automatic Dimension Calculation
- by making it -1 pytorch will figure it out their self what should come for6

```python
h=torch.tanh(embs.view(-1,6) @ W1+b1)
```

### 4. Tensor View
- view in pytorch is a very efficient way to make changes in vectors dimention
- vectors in memory are stored in long sequence of data of the vector/matrix and view can directly make changes on it

```python
a=torch.arange(18)
a
a.shape
a.view(2,9) #as long as the multiplication of the value's is 18 ie the original it works
a
a.view(9,2)
a
a.view(3,3,2)
a
```

### 5. Cross Entropy

```python
loss=F.cross_entropy(logits,Y)
```

- does the same task as converting logits to loss function
- use this as it is more efficient for both forward and backward pass
- it is used in fused kernel and is numerically well behaved ie handels extreme values well
- the main problem comes during exp what exp does is for high value give inf which screws the dataset
- so pytorch it self subtracts the max of the given logits from the entire set which keeps it same

### 6. Softmax

```python
probs=F.softmax(logits,dim=1)
```

- Softmax converts logits into probabilities between 0 and 1, where the sum of probabilities along the specified dimension is 1.

### 7. Vector Embedding
- vector embedding: the nn chunking similar sounding/ meaning words in vector space together

### 8. Overfitting
- overfitting: when the nn instead of learning general patterns learn the exact values and dont generalize

### 9. Loss Optimization
- different ways to reduce loss function

### 10. Learning Rate Optimization

```python
lre=torch.linspace(-3,0,1000) #1000 steps
lrs=10**lre
```

### 11. Input Block Size
- increasing input characters block_size=x

### 12. Hidden Layer Optimization
- optimizing the number of neurons in the hidden layer

### 13. Embedding Dimension Optimization
- optimizing the dimension of vector embedding

### 14. Training Iterations
- increase the number of iterations

## Lessons Learned – Part 3

### 1. Kaiming Initialization (Weight Initialization)

We learned how to initialize weights using a normal distribution while scaling them according to the number of input neurons (`fan_in`) and the activation function's gain.

**Formula:**

\[
W = \frac{\text{randn} \times gain}{\sqrt{fan\_in}}
\]

- `randn`: Generates random numbers from a standard normal distribution.
- `fan_in`: Number of input connections to a neuron.
- `gain`: Scaling factor determined by the activation function.

**Recommended gains:**

| Activation Function | Gain |
|---|---:|
| Linear | 1 |
| Tanh | 5/3 |
| ReLU | √2 ≈ 1.414 |
| Leaky ReLU | √(2/(1 + a²)) |
| Sigmoid | 1 |
| SELU | 3/4 |

Here, `a` represents the negative slope of Leaky ReLU.

### 2. Batch Normalization Layer

Batch Normalization normalizes the activations of a neural network layer to maintain a stable distribution during training.

**Normalization formula:**

\[
\hat{x} = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
\]

Where:
- `x`: Input activation.
- `μ`: Mean of the current batch.
- `σ²`: Variance of the current batch.
- `ε`: Small constant added for numerical stability to prevent division by zero when variance is zero or extremely small.

**Scale and Shift:**

After normalization, we apply two learnable parameters:

\[
y = \gamma\hat{x}+\beta
\]

- `gamma`: Scale parameter (gain), initialized using `torch.ones(dim)`.
- `beta`: Shift parameter (bias), initialized using `torch.zeros(dim)`.

Both parameters are updated through backpropagation.

**Training vs Inference:**

- During training, calculate mean and variance from the current batch.
- Maintain running mean and variance using momentum.
- During inference, use the accumulated running mean and variance instead of calculating statistics from the current batch.
- `self.training` determines whether the layer operates in training or evaluation mode.
- `model.train()` enables training mode, while `model.eval()` enables evaluation mode.
