# make_more

Neural network to make new words based on input set of data (character prediction model).

---

## Learnings

1. **Bigram Data Processing**
   - how to use data for bigram properly using `zip`, `lambda` function's, `items` and `sorted`

2. **Counting Method**
   - in the counting method use of dictionary to store repeating biagram's and visualize using `matplotlib`

3. **Tensor Operations**
   - optimizing narray-tensors and `torch.sum(input, dim, keepdim, dtype)`

4. **Broadcasting Rules**
   - each tensor has at least one dimension
   - when iterating over the dimension sizes starting at the trailing dimension the dimension sizes must either be equal, one of them is 1 or one of them does not exist

5. **Model Smoothing**
   - model smoothing in counting method using `N+1` to avoid infinite loss on zero occuring bigrams

6. **Likelihood**
   - understanding likelihood, log likelihood, negative log likelihood and avg of negative log likelihood

7. **One Hot Encoding**
   ```python
   import torch.nn.functional as F

   xenc = F.one_hot(xs, num_classes=27).float()
   ```

8. **Gradient Descent**
   - creating logits and loss function to apply gradient descent on

9. **Regularization**
   - smoothing out in gradient descent by adding `0.01*(w**2).mean()` to loss
