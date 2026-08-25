# Chapter 7 Gradients and initialization

Chapter 6 introduced iterative optimization algorithms. These are general-purpose methods for finding the minimum of a function. In the context of neural networks, they find parameters that minimize the loss so that the model accurately predicts the training outputs from the inputs. The basic approach is to choose initial parameters randomly and then make a series of small changes that decrease the loss on average. Each change is based on the gradient of the loss with respect to the parameters at the current position.

This chapter discusses two issues that are specific to neural networks. First, we consider how to calculate the gradients efficiently. This is a serious challenge since the largest models at the time of writing have ~10<sup>12</sup> parameters, and the gradient needs to be computed for every parameter at every iteration of the training algorithm. Second, we consider how to initialize the parameters. If this is not done carefully, the initial losses and their gradients can be extremely large or small. In either case, this impedes the training process.

## 7.1 Problem definitions

Consider a network **f**\[**x**, <strong>*ϕ*</strong>\] with multivariate input **x**, parameters <strong>*ϕ*</strong>, and three hidden layers **h**<sub>1</sub>, **h**<sub>2</sub>, and **h**<sub>3</sub>:

![c7-fig-5001.jpg](./images/c7-fig-5001.jpg)

(7.1)

where the function **a**\[•\] applies the activation function separately to every element of the input. The model parameters <strong>*ϕ*</strong> = {<strong>*β*</strong><sub>0</sub>, **Ω**<sub>0</sub>, <strong>*β*</strong><sub>1</sub>, **Ω**<sub>1</sub>, <strong>*β*</strong><sub>2</sub>, **Ω**<sub>2</sub>, <strong>*β*</strong><sub>3</sub>, **Ω**<sub>3</sub>} consist of the bias vectors <strong>*β*</strong><em><sub>k</sub></em> and weight matrices **Ω**<em><sub>k</sub></em> between every layer (figure 7.1).

![c7-fig-0001.jpg](./images/c7-fig-0001.jpg)

<em>Figure 7.1 Backpropagation forward pass. The goal is to compute the derivatives of the loss *ℓ* with respect to each of the weights (arrows) and biases (not shown). In other words, we want to know how a small change to each parameter will affect the loss. Each weight multiplies the hidden unit at its source and contributes the result to the hidden unit at its destination. Consequently, the effects of any small change to the weight will be scaled by the activation of the source hidden unit. For example, the blue weight is applied to the second hidden unit at layer 1; if the activation of this unit doubles, then the effect of a small change to the blue weight will double too. Hence, to compute the derivatives of the weights, we need to calculate and store the activations at the hidden layers. This is known as the *forward pass* since it involves running the network equations sequentially.</em>

We also have individual loss terms <em>ℓ<sub>i</sub></em>, which return the negative log-likelihood of the ground truth label <em>y<sub>i</sub></em> given the model prediction **f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] for training input **x**<em><sub>i</sub></em>. For example, this might be the least squares loss <em>ℓ<sub>i</sub></em> = (f\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] − <em>y<sub>i</sub></em>)<sup>2</sup>. The total loss is the sum of these terms over the training data:

![c7-fig-5002.jpg](./images/c7-fig-5002.jpg)

(7.2)

The most commonly used optimization algorithm for training neural networks is stochastic gradient descent (SGD), which updates the parameters as:

![c7-fig-5003.jpg](./images/c7-fig-5003.jpg)

(7.3)

where *α* is the learning rate, and <strong>*ẞ*</strong><em><sub>t</sub></em> contains the batch indices at iteration *t*. To compute this update, we need to calculate the derivatives:

![c7-fig-5004.jpg](./images/c7-fig-5004.jpg)

(7.4)

for the parameters {<strong>*β*</strong><em><sub>k</sub></em>, **Ω**<em><sub>k</sub></em>} at every layer *k* ∈ {0, 1, …, *K*} and for each index *i* in the batch. The first part of this chapter describes the *backpropagation algorithm*, which computes these derivatives efficiently.

---

Problem 7.1

---

In the second part of the chapter, we consider how to initialize the network parameters before we commence training. We describe methods to choose the initial weights **Ω**<em><sub>k</sub></em> and biases <strong>*β*</strong><em><sub>k</sub></em> so that training is stable.

## 7.2 Computing derivatives

The derivatives of the loss tell us how the loss changes when we make a small change to the parameters. Optimization algorithms exploit this information to manipulate the parameters so that the loss becomes smaller. The *backpropagation algorithm* computes these derivatives. The mathematical details are somewhat involved, so we first make two observations that provide some intuition.

<strong>Observation 1:</strong> Each weight (element of **Ω**<em><sub>k</sub></em>) multiplies the activation at a source hidden unit and adds the result to a destination hidden unit in the next layer. It follows that the effect of any small change to the weight is amplified or attenuated by the activation at the source hidden unit. Hence, we run the network for each data example in the batch and store the activations of all the hidden units. This is known as the *forward pass* (figure 7.1). The stored activations will subsequently be used to compute the gradients.

<strong>Observation 2:</strong> A small change in a bias or weight causes a ripple effect of changes through the subsequent network. The change modifies the value of its destination hidden unit. This, in turn, changes the values of the hidden units in the subsequent layer, which will change the hidden units in the layer after that, and so on, until a change is made to the model output and, finally, the loss.

Hence, to know how changing a parameter modifies the loss, we also need to know how changes to every subsequent hidden layer will, in turn, modify their successor. These same quantities are required when considering other parameters in the same or earlier layers. It follows that we can calculate them once and reuse them. For example, consider computing the effect of a small change in weights that feed into hidden layers **h**<sub>3</sub>, **h**<sub>2</sub>, and **h**<sub>1</sub>, respectively:

- To calculate how a small change in a weight or bias feeding into hidden layer **h** <sub>3</sub> modifies the loss, we need to know (i) how a change in layer **h** <sub>3</sub> changes the model output **f** , and (ii) how a change in this output changes the loss *ℓ* ( figure 7.2a ).
- To calculate how a small change in a weight or bias feeding into hidden layer **h** <sub>2</sub> modifies the loss, we need to know (i) how a change in layer **h** <sub>2</sub> affects **h** <sub>3</sub> , (ii) how **h** <sub>3</sub> changes the model output, and (iii) how this output changes the loss ( figure 7.2b ).
- To calculate how a small change in a weight or bias feeding into hidden layer **h** <sub>1</sub> modifies the loss, we need to know (i) how a change in layer **h** <sub>1</sub> affects layer **h** <sub>2</sub> , (ii) how a change in layer **h** <sub>2</sub> affects layer **h** <sub>3</sub> , (iii) how layer **h** <sub>3</sub> changes the model output, and (iv) how the model output changes the loss ( figure 7.2c ).

![c7-fig-0002.jpg](./images/c7-fig-0002.jpg)

<em>Figure 7.2 Backpropagation backward pass. a) To compute how a change to a weight feeding into layer **h**<sub>3</sub> (blue arrow) changes the loss, we need to know how the hidden unit in **h**<sub>3</sub> changes the model output **f** and how **f** changes the loss (orange arrows). b) To compute how a small change to a weight feeding into **h**<sub>2</sub> (blue arrow) changes the loss, we need to know (i) how the hidden unit in **h**<sub>2</sub> changes **h**<sub>3</sub>, (ii) how **h**<sub>3</sub> changes **f**, and (iii) how **f** changes the loss (orange arrows). c) Similarly, to compute how a small change to a weight feeding into **h**<sub>1</sub> (blue arrow) changes the loss, we need to know how **h**<sub>1</sub> changes **h**<sub>2</sub> and how these changes propagate through to the loss (orange arrows). The backward pass first computes derivatives at the end of the network and then works backward to exploit the inherent redundancy of these computations.</em>

As we move backward through the network, we see that most of the terms we need were already calculated in the previous step, so we do not need to re-compute them. Proceeding backward through the network in this way to compute the derivatives is known as the *backward pass*.

The ideas behind backpropagation are relatively easy to understand. However, the derivation requires matrix calculus because the bias and weight terms are vectors and matrices, respectively. To help grasp the underlying mechanics, the following section derives backpropagation for a simpler toy model with scalar parameters. We then apply the same approach to a deep neural network in section 7.4.

## 7.3 Toy example

Consider a model f\[<em>x,</em> <strong>*ϕ*</strong>\] with eight scalar parameters <strong>*ϕ*</strong> = {*β*<sub>0</sub>, *ω*<sub>0</sub>, *β*<sub>1</sub>, *ω*<sub>1</sub>, *β*<sub>2</sub><em>, ω</em><sub>2</sub>, *β*<sub>3</sub>, *ω*<sub>3</sub>} that consists of a composition of the functions sin\[•\], exp\[•\], and cos\[•\]:

![c7-fig-5005.jpg](./images/c7-fig-5005.jpg)

(7.5)

and a least squares loss function L\[<strong>*ϕ*</strong>\] = Σ<em><sub>i</sub> ℓ<sub>i</sub></em> with individual terms:

![c7-fig-5006.jpg](./images/c7-fig-5006.jpg)

(7.6)

where, as usual, <em>x<sub>i</sub></em> is the <em>i<sup>th</sup></em> training input, and <em>y<sub>i</sub></em> is the <em>i<sup>th</sup></em> training output. You can think of this as a simple neural network with one input, one output, one hidden unit at each layer, and different activation functions sin\[•\], exp\[•\], and cos\[•\] between each layer.

We aim to compute the derivatives:

![c7-fig-5007.jpg](./images/c7-fig-5007.jpg)

Of course, we could find expressions for these derivatives by hand and compute them directly. However, some of these expressions are quite complex. For example:

![c7-fig-5008.jpg](./images/c7-fig-5008.jpg)

(7.7)

Such expressions are awkward to derive and code without mistakes and do not exploit the inherent redundancy; notice that the three exponential terms are the same.

The backpropagation algorithm is an efficient method for computing all of these derivatives at once. It consists of (i) a forward pass, in which we compute and store a series of intermediate values and the network output, and (ii) a backward pass, in which we calculate the derivatives of each parameter, starting at the end of the network, and reusing previous calculations as we move toward the start.

<strong>Forward pass:</strong> We treat the computation of the loss as a series of calculations:

![c7-fig-5009.jpg](./images/c7-fig-5009.jpg)

(7.8)

We compute and store the values of the intermediate variables <em>f<sub>k</sub></em> and <em>h<sub>k</sub></em> (figure 7.3).

![c7-fig-0003.jpg](./images/c7-fig-0003.jpg)

_Figure 7.3 Backpropagation forward pass. We compute and store each of the intermediate variables in turn until we finally calculate the loss._

<strong>Backward pass #1:</strong> We now compute the derivatives of <em>ℓ<sub>i</sub></em> with respect to these intermediate variables, but in reverse order:

![c7-fig-5010.jpg](./images/c7-fig-5010.jpg)

(7.9)

The first of these derivatives is straightforward:

![c7-fig-5011.jpg](./images/c7-fig-5011.jpg)

(7.10)

The next derivative can be calculated using the chain rule:

![c7-fig-5012.jpg](./images/c7-fig-5012.jpg)

(7.11)

The left-hand side asks how <em>ℓ<sub>i</sub></em> changes when *h*<sub>3</sub> changes. The right-hand side says we can decompose this into (i) how *f*<sub>3</sub> changes when *h*<sub>3</sub> changes and (ii) how <em>ℓ<sub>i</sub></em> changes when *f*<sub>3</sub> changes. In the original equations, *h*<sub>3</sub> changes *f*<sub>3</sub>, which changes <em>ℓ<sub>i</sub></em>, and the derivatives represent the effects of this chain. Notice that we already computed the second of these derivatives, and the other is the derivative of *β*<sub>3</sub> + *ω*<sub>3</sub> · *h*<sub>3</sub> with respect to *h*<sub>3</sub>, which is *ω*<sub>3</sub>.

We continue in this way, computing the derivatives of the output with respect to these intermediate quantities (figure 7.4):

![c7-fig-5013.jpg](./images/c7-fig-5013.jpg)

(7.12)

![c7-fig-0004.jpg](./images/c7-fig-0004.jpg)

_Figure 7.4 Backpropagation backward pass #1. We work backward from the end of the function computing the derivatives <em>∂ℓ<sub>i</sub>/∂f<sub>•</sub></em> and <em>∂ℓ<sub>i</sub>/∂h<sub>•</sub></em> of the loss with respect to the intermediate quantities. Each derivative is computed from the previous one by multiplying by terms of the form <em>∂f<sub>k</sub>/∂h<sub>k</sub></em> or <em>∂h<sub>k</sub>/∂f<sub>k−</sub></em><sub>1</sub>._

In each case, we have already computed the quantities in the brackets in the previous step, and the last term has a simple expression. These equations embody Observation 2 from the previous section (figure 7.2); we can reuse the previously computed derivatives if we calculate them in reverse order.

---

Problem 7.2

---

<strong>Backward pass #2:</strong> Finally, we consider how the loss <em>ℓ<sub>i</sub></em> changes when we change the parameters <em>β<sub>•</sub></em> and <em>ω<sub>•</sub></em>. Once more, we apply the chain rule (figure 7.5):

![c7-fig-5014.jpg](./images/c7-fig-5014.jpg)

(7.13)

![c7-fig-0005.jpg](./images/c7-fig-0005.jpg)

_Figure 7.5 Backpropagation backward pass #2. Finally, we compute the derivatives <em>∂ℓ<sub>i</sub>/∂β<sub>•</sub></em> and <em>∂ℓ<sub>i</sub>/∂ω<sub>•</sub></em>. Each derivative is computed by multiplying the term <em>∂ℓ<sub>i</sub>/∂f<sub>k</sub></em> by <em>∂f<sub>k</sub>/∂β<sub>k</sub></em> or <em>∂f<sub>k</sub>/∂ω<sub>k</sub></em> as appropriate._

In each case, the second term on the right-hand side was computed in equation 7.12. When <em>k ></em> 0, we have <em>f<sub>k</sub></em> = <em>β<sub>k</sub></em> + <em>ω<sub>k</sub></em> · <em>h<sub>k</sub></em>, so:

![c7-fig-5015.jpg](./images/c7-fig-5015.jpg)

(7.14)

This is consistent with Observation 1 from the previous section; the effect of a change in the weight <em>ω<sub>k</sub></em> is proportional to the value of the source variable <em>h<sub>k</sub></em> (which was stored in the forward pass). The final derivatives from the term *f*<sub>0</sub> = *β*<sub>0</sub> + *ω* · <em>x<sub>i</sub></em> are:

![c7-fig-5016.jpg](./images/c7-fig-5016.jpg)

(7.15)

---

Notebook 7.1

Backpropagation in toy model

---

Backpropagation is both simpler and more efficient than computing the derivatives individually, as in equation 7.7.<sup>1</sup>

## 7.4 Backpropagation algorithm

Now we repeat this process for a three-layer network (figure 7.1). The intuition and much of the algebra are identical. The main differences are that intermediate variables **f**<em><sub>k</sub></em>, **h**<em><sub>k</sub></em> are vectors, the biases <strong>*β*</strong><em><sub>k</sub></em> are vectors, the weights **Ω**<em><sub>k</sub></em> are matrices, and we are using ReLU functions rather than simple algebraic functions like cos\[•\].

<strong>Forward pass:</strong> We write the network as a series of sequential calculations:

![c7-fig-5017.jpg](./images/c7-fig-5017.jpg)

(7.16)

where **f**<em><sub>k</sub></em><sub>−</sub><sub>1</sub> represents the pre-activations at the <em>k<sup>th</sup></em> hidden layer (i.e., the values before the ReLU function **a**\[•\]) and **h**<em><sub>k</sub></em> contains the activations at the <em>k<sup>th</sup></em> hidden layer (i.e., after the ReLU function). The term l\[**f**<sub>3</sub><em>, y<sub>i</sub></em>\] represents the loss function (e.g., least squares or binary cross-entropy loss). In the forward pass, we work through these calculations and store all the intermediate quantities.

<strong>Backward pass #1:</strong> Now let's consider how the loss changes when we modify the pre-activations **f**<sub>0</sub>, **f**<sub>1</sub>, **f**<sub>2</sub>. Applying the chain rule, the expression for the derivative of the loss <em>ℓ<sub>i</sub></em> with respect to **f**<sub>2</sub> is:

![c7-fig-5018.jpg](./images/c7-fig-5018.jpg)

(7.17)

---

Appendix B.5

Matrix calculus

---

The three terms on the right-hand side have sizes *D*<sub>3</sub> × *D*<sub>3</sub>, *D*<sub>3</sub> × <em>D<sub>f</sub>,</em> and <em>D<sub>f</sub></em> × 1, respectively, where *D*<sub>3</sub> is the number of hidden units in the third layer, and <em>D<sub>f</sub></em> is the dimensionality of the model output **f**<sub>3</sub>.

Similarly, we can compute how the loss changes when we change **f**<sub>1</sub> and **f**<sub>0</sub>:

![c7-fig-5019.jpg](./images/c7-fig-5019.jpg)

(7.18)

![c7-fig-5020.jpg](./images/c7-fig-5020.jpg)

(7.19)

Note that in each case, the term in brackets was computed in the previous step. By working backward through the network, we can reuse the previous computations.

---

Problem 7.3

---

Moreover, the terms themselves are simple. Working backward through the right-hand side of equation 7.17, we have:

---

Problems 7.4–7.5

---

- The derivative <em>∂ℓ<sub>i</sub>/∂</em> **f** <sub>3</sub> of the loss <em>ℓ<sub>i</sub></em> with respect to the network output **f** <sub>3</sub> will depend on the loss function but usually has a simple form.
- The derivative ∂ **f** <sub>3</sub> /∂ **h** <sub>3</sub> of the network output with respect to hidden layer **h** <sub>3</sub> is:
 ![c7-fig-5021.jpg](./images/c7-fig-5021.jpg) (7.20) If you are unfamiliar with matrix calculus, this result is not obvious. It is explored in problem 7.6.

---

Problem 7.6

---

- The derivative ∂ **h** <sub>3</sub> /∂ **f** <sub>2</sub> of the output **h** <sub>3</sub> of the activation function with respect to its input **f** <sub>2</sub> will depend on the activation function. It will be a diagonal matrix since each activation only depends on the corresponding pre-activation. For ReLU functions, the diagonal terms are zero everywhere **f** <sub>2</sub> is less than zero and one otherwise ( figure 7.6 ). Rather than multiply by this matrix, we extract the diagonal terms as a vector 𝕀\[ **f** <sub>2</sub> > 0\] and pointwise multiply, which is more efficient.

---

Problems 7.7–7.8

---

![c7-fig-0006.jpg](./images/c7-fig-0006.jpg)

_Figure 7.6 Derivative of rectified linear unit. The rectified linear unit (orange curve) returns zero when the input is less than zero and returns the input otherwise. Its derivative (cyan curve) returns zero when the input is less than zero (since the slope here is zero) and one when the input is greater than zero (since the slope here is one)._

The terms on the right-hand side of equations 7.18 and 7.19 have similar forms. As we progress back through the network, we alternately (i) multiply by the transpose of the weight matrices ![c7-fig-5022.jpg](./images/c7-fig-5022.jpg) and (ii) threshold based on the inputs **f**<em><sub>k</sub></em><sub>−</sub><sub>1</sub> to the hidden layer. These inputs were stored during the forward pass.

<strong>Backward pass #2:</strong> Now that we know how to compute <em>∂ℓ<sub>i</sub>/∂</em>**f**<em><sub>k</sub></em>, we can focus on calculating the derivatives of the loss with respect to the weights and biases. To calculate the derivatives of the loss with respect to the biases <strong>*β*</strong><em><sub>k</sub></em>, we again use the chain rule:

![c7-fig-5023.jpg](./images/c7-fig-5023.jpg)

(7.21)

which we already calculated in equations 7.17 and 7.18.

Similarly, the derivative for the weights vector **Ω**<em><sub>k</sub></em>, is given by:

![c7-fig-5024.jpg](./images/c7-fig-5024.jpg)

(7.22)

Again, the progression from line two to line three is not obvious and is explored in problem 7.9. However, the result makes sense. The final line is a matrix of the same size as **Ω**<em><sub>k</sub></em>. It depends linearly on **h**<em><sub>k</sub></em>, which was multiplied by **Ω**<em><sub>k</sub></em> in the original expression. This is also consistent with the initial intuition that the derivative of the weights in **Ω**<em><sub>k</sub></em> will be proportional to the values of the hidden units **h**<em><sub>k</sub></em> that they multiply. Recall that we already computed these during the forward pass.

### 7.4.1 Backpropagation algorithm summary

We now briefly summarize the final backpropagation algorithm. Consider a deep neural network **f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] that takes input **x**<em><sub>i</sub></em>, has *K* hidden layers with ReLU activations, and individual loss term <em>ℓ<sub>i</sub></em> = l\[**f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\], **y**<em><sub>i</sub></em>\]. The goal of backpropagation is to compute the derivatives <em>∂ℓ<sub>i</sub>/∂</em><strong>*β*</strong><em><sub>k</sub></em> and <em>∂ℓ<sub>i</sub>/∂</em>**Ω**<em><sub>k</sub></em> with respect to the biases <strong>*β*</strong><em><sub>k</sub></em> and weights **Ω**<em><sub>k</sub></em>.

<strong>Forward pass:</strong> We compute and store the following quantities:

![c7-fig-5025.jpg](./images/c7-fig-5025.jpg)

(7.23)

<strong>Backward pass:</strong> We start with the derivative <em>∂ℓ<sub>i</sub>/∂</em>**f**<em><sub>K</sub></em> of the loss function <em>ℓ<sub>i</sub></em> with respect to the network output **f**<em><sub>K</sub></em> and work backward through the network:

![c7-fig-5026.jpg](./images/c7-fig-5026.jpg)

(7.24)

where ⊙ denotes pointwise multiplication, and 𝕀\[**f**<em><sub>k</sub></em><sub>−</sub><sub>1</sub> > 0\] is a vector containing ones where **f**<em><sub>k</sub></em><sub>−</sub><sub>1</sub> is greater than zero and zeros elsewhere. Finally, we compute the derivatives with respect to the first set of biases and weights:

![c7-fig-5027.jpg](./images/c7-fig-5027.jpg)

(7.25)

We calculate these derivatives for every training example in the batch and sum them together to retrieve the gradient for the SGD update.

---

Problem 7.10

---

Note that the backpropagation algorithm is extremely efficient; the most demanding computational step in both the forward and backward pass is matrix multiplication (by **Ω** and **Ω**<em><sup>T</sup></em>, respectively) which only requires additions and multiplications. However, it is not memory efficient; the intermediate values in the forward pass must all be stored, and this can limit the size of the model we can train.

---

Notebook 7.2

Backpropagation

---

### 7.4.2 Algorithmic differentiation

Although it's important to understand the backpropagation algorithm, it's unlikely that you will need to code it in practice. Modern deep learning frameworks such as PyTorch and TensorFlow calculate the derivatives automatically, given the model specification. This is known as *algorithmic differentiation*.

Each functional component (linear transform, ReLU activation, loss function) in the framework knows how to compute its own derivative. For example, the PyTorch ReLU function **z**<em><sub>out</sub></em> = **relu**\[**z**<em><sub>in</sub></em>\] knows how to compute the derivative of its output **z**<em><sub>out</sub></em> with respect to its input **z**<em><sub>in</sub></em>. Similarly, a linear function **z**<em><sub>out</sub></em> = <strong>*β*</strong> + **Ωz**<em><sub>in</sub></em> knows how to compute the derivatives of the output **z**<em><sub>out</sub></em> with respect to the input **z**<em><sub>in</sub></em> and with respect to the parameters <strong>*β*</strong> and **Ω**. The algorithmic differentiation framework also knows the sequence of operations in the network and thus has all the information required to perform the forward and backward passes.

These frameworks exploit the massive parallelism of modern graphics processing units (GPUs). Computations such as matrix multiplication (which features in both the forward and backward pass) are naturally amenable to parallelization. Moreover, it's possible to perform the forward and backward passes for the entire batch in parallel if the model and intermediate results in the forward pass do not exceed the available memory.

---

Problem 7.11

---

Since the training algorithm now processes the entire batch in parallel, the input becomes a multi-dimensional *tensor*. In this context, a tensor can be considered the generalization of a matrix to arbitrary dimensions. Hence, a vector is a 1D tensor, a matrix is a 2D tensor, and a 3D tensor is a 3D grid of numbers. Until now, the training data have been 1D, so the input for backpropagation would be a 2D tensor where the first dimension indexes the batch element and the second indexes the data dimension. In subsequent chapters, we will encounter more complex structured input data. For example, in models where the input is an RGB image, the original data examples are 3D (height × width × channel). Here, the input to the learning framework would be a 4D tensor, where the extra dimension indexes the batch element.

### 7.4.3 Extension to arbitrary computational graphs

We have described backpropagation in a deep neural network that is naturally sequential; we calculate the intermediate quantities **f**<sub>0</sub>, **h**<sub>1</sub>, **f**<sub>1</sub>, **h**<sub>2</sub> …, **f**<em><sub>k</sub></em> in turn. However, models need not be restricted to sequential computation. Later in this book, we will meet models with branching structures. For example, we might take the values in a hidden layer and process them through two different sub-networks before recombining.

---

Problems 7.12–7.13

---

Fortunately, the ideas of backpropagation still hold if the computational graph is acyclic. Modern algorithmic differentiation frameworks such as PyTorch and TensorFlow can handle arbitrary acyclic computational graphs.

## 7.5 Parameter initialization

The backpropagation algorithm computes the derivatives that are used by stochastic gradient descent and Adam to train the model. We now address how to initialize the parameters before we start training. To see why this is crucial, consider that during the forward pass, each set of pre-activations **f**<em><sub>k</sub></em> is computed as:

![c7-fig-5028.jpg](./images/c7-fig-5028.jpg)

(7.26)

where **a**\[•\] applies the ReLU functions and **Ω**<em><sub>k</sub></em> and <strong>*β*</strong><em><sub>k</sub></em> are the weights and biases, respectively. Imagine that we initialize all the biases to zero and the elements of **Ω**<em><sub>k</sub></em> according to a normal distribution with mean zero and variance *σ*<sup>2</sup>. Consider two scenarios:

- If the variance *σ* <sup>2</sup> is very small (e.g., 10 <em><sup>−</sup></em> <sup>5</sup> ), then each element of <strong>*β*</strong> <em><sub>k</sub></em> + **Ω** <em><sub>k</sub></em> **h** <em><sub>k</sub></em> will be a weighted sum of **h** <em><sub>k</sub></em> where the weights are very small; the result will likely have a smaller magnitude than the input. In addition, the ReLU function clips values less than zero, so the range of **h** <em><sub>k</sub></em> will be half that of **f** <em><sub>k</sub></em> <sub>−</sub> <sub>1</sub> . Consequently, the magnitudes of the pre-activations at the hidden layers will get smaller and smaller as we progress through the network.
- If the variance *σ* <sup>2</sup> is very large (e.g., 10 <sup>5</sup> ), then each element of <strong>*β*</strong> <em><sub>k</sub></em> + **Ω** <em><sub>k</sub></em> **h** <em><sub>k</sub></em> will be a weighted sum of **h** <em><sub>k</sub></em> where the weights are very large; the result is likely to have a much larger magnitude than the input. The ReLU function halves the range of the inputs, but if *σ* <sup>2</sup> is large enough, the magnitudes of the pre-activations will still get larger as we progress through the network.

In these two situations, the values at the pre-activations can become so small or so large that they cannot be represented with finite precision floating point arithmetic.

Even if the forward pass is tractable, the same logic applies to the backward pass. Each gradient update (equation 7.24) consists of multiplying by **Ω**<em><sup>T</sup></em>. If the values of **Ω** are not initialized sensibly, then the gradient magnitudes may decrease or increase un-controllably during the backward pass. These cases are known as the *vanishing gradient problem* and the *exploding gradient problem*, respectively. In the former case, updates to the model become vanishingly small. In the latter case, they become unstable.

### 7.5.1 Initialization for forward pass

We now present a mathematical version of the same argument. Consider the computation between adjacent pre-activations **f** and **f**′ with dimensions <em>D<sub>h</sub></em> and <em>D<sub>h′</sub></em>, respectively:

![c7-fig-5029.jpg](./images/c7-fig-5029.jpg)

(7.27)

where **f** represents the pre-activations, **Ω**, and <strong>*β*</strong> represent the weights and biases, and **a**\[•\] is the activation function.

Assume the pre-activations <em>f<sub>j</sub></em> in the input layer **f** have variance ![c7-fig-5030.jpg](./images/c7-fig-5030.jpg). Consider initializing the biases <em>β<sub>i</sub></em> to zero and the weights Ω<em><sub>ij</sub></em> as normally distributed with mean ero and variance ![c7-fig-5031.jpg](./images/c7-fig-5031.jpg). Now we derive expressions for the mean and variance of the pre-activations **f**′ in the subsequent layer.

The expectation (mean) 𝔼\[<em>f<sub>i</sub></em>\] of the intermediate values <em>f<sub>i</sub></em> is:

---

Appendix C.2

Expectation

---

![c7-fig-5032.jpg](./images/c7-fig-5032.jpg)

(7.28)

where <em>D<sub>h</sub></em> is the dimensionality of the input layer **h**. We have used the rules for manipulating expectations, and we have assumed that the distributions over the hidden units <em>h<sub>j</sub></em> and the network weights Ω<em><sub>ij</sub></em> are independent between the second and third lines.

---

Appendix C.2.1

Expectation rules

---

Using this result, we see that the variance ![c7-fig-5030.jpg](./images/c7-fig-5030.jpg) of the pre-activations ![c7-fig-5033.jpg](./images/c7-fig-5033.jpg) is:

![c7-fig-5034.jpg](./images/c7-fig-5034.jpg)

(7.29)

where we have used the variance identity *σ*<sup>2</sup> = 𝔼\[(*z* − 𝔼\[*z*\])<sup>2</sup>\] = 𝔼\[*z*<sup>2</sup>\] − 𝔼\[*z*\]<sup>2</sup>. We have assumed once more that the distributions of the weights Ω<em><sub>ij</sub></em> and the hidden units <em>h<sub>j</sub></em> are independent between lines three and four.

---

Appendix C.2.3

Variance identity

---

Assuming that the input distribution of pre-activations <em>f<sub>j</sub></em> is symmetric about zero, half of these pre-activations will be clipped by the ReLU function, and the second moment 𝔼\[<em>h<sub>j</sub></em>\]<sup>2</sup> will be half the variance ![c7-fig-5030.jpg](./images/c7-fig-5030.jpg) of <em>f<sub>j</sub></em> (see problem 7.14):

![c7-fig-5035.jpg](./images/c7-fig-5035.jpg)

(7.30)

---

Problem 7.14

---

This, in turn, implies that if we want the variance ![c7-fig-5036.jpg](./images/c7-fig-5036.jpg) of the subsequent pre-activations **f**′ to be the same as the variance ![c7-fig-5030.jpg](./images/c7-fig-5030.jpg) of the original pre-activations **f** during the forward pass, we should set:

![c7-fig-5037.jpg](./images/c7-fig-5037.jpg)

(7.31)

where <em>D<sub>h</sub></em> is the dimension of the original layer to which the weights were applied. This is known as *He initialization*.

### 7.5.2 Initialization for backward pass

A similar argument establishes how the variance of the gradients <em>∂l/∂f<sub>k</sub></em> changes during the backward pass. During the backward pass, we multiply by the transpose **Ω**<em><sup>T</sup></em> of the weight matrix (equation 7.24), so the equivalent expression becomes:

![c7-fig-5038.jpg](./images/c7-fig-5038.jpg)

(7.32)

where <em>D<sub>h′</sub></em> is the dimension of the layer that the weights feed into.

### 7.5.3 Initialization for both forward and backward pass

If the weight matrix **Ω** is not square (i.e., there are different numbers of hidden units in the two adjacent layers, so <em>D<sub>h</sub></em> and <em>D<sub>h′</sub></em> differ), then it is not possible to choose the variance to satisfy both equations 7.31 and 7.32 simultaneously. One possible compromise is to use the mean (<em>D<sub>h</sub></em> + <em>D<sub>h′</sub></em>)/2 as a proxy for the number of terms, which gives:

![c7-fig-5039.jpg](./images/c7-fig-5039.jpg)

(7.33)

Figure 7.7 shows empirically that both the variance of the hidden units in the forward pass and the variance of the gradients in the backward pass remain stable when the parameters are initialized appropriately.

---

Problem 7.15

---

---

Notebook 7.3

Initialization

---

![c7-fig-0007.jpg](./images/c7-fig-0007.jpg)

<em>Figure 7.7 Weight initialization. Consider a deep network with 50 hidden layers and <em>D<sub>h</sub></em> = 100 hidden units per layer. The network has a 100-dimensional input **x** initialized from a standard normal distribution, a single fixed target *y* = 0, and a least squares loss function. The bias vectors <strong>*β*</strong><em><sub>k</sub></em> are initialized to zero, and the weight matrices **Ω**<em><sub>k</sub></em> are initialized with a normal distribution with mean zero and five different variances ![c7-fig-5031.jpg](./images/c7-fig-5031.jpg). a) Variance of hidden unit activations computed in forward pass as a function of the network layer. For He initialization (![c7-fig-5031.jpg](./images/c7-fig-5031.jpg) = 2<em>/D<sub>h</sub></em> = 0.02), the variance is stable. However, for larger values, it increases rapidly, and for smaller values, it decreases rapidly (note log scale). b) The variance of the gradients in the backward pass (solid lines) continues this trend; if we initialize with a value larger than 0.02, the magnitude of the gradients increases rapidly as we pass back through the network. If we initialize with a value smaller, then the magnitude decreases. These are known as the *exploding gradient* and *vanishing gradient* problems, respectively.</em>

## 7.6 Example training code

The primary focus of this book is scientific; this is not a guide for implementing deep learning models. Nonetheless, in figure 7.8, we present PyTorch code that implements the ideas explored in this book so far. The code defines a neural network and initializes the weights. It creates random input and output datasets and defines a least squares loss function. The model is trained from the data using SGD with momentum in batches of size 10 over 100 epochs. The learning rate starts at 0.01 and halves every 10 epochs.

---

Problems 7.16–7.17

---

![c7-fig-0008.jpg](./images/c7-fig-0008.jpg)

_Figure 7.8 Sample code for training two-layer network on random data._

The takeaway is that although the underlying ideas in deep learning are quite complex, implementation is relatively simple. For example, all of the details of the back-propagation are hidden in the single line of code: loss.backward().

## 7.7 Summary

The previous chapter introduced stochastic gradient descent (SGD), an iterative optimization algorithm that aims to find the minimum of a function. In the context of neural networks, this algorithm finds the parameters that minimize the loss function. SGD relies on the gradient of the loss function with respect to the parameters, which must be initialized before optimization. This chapter has addressed these two problems for deep neural networks.

The gradients must be evaluated for a very large number of parameters, for each member of the batch, and at each SGD iteration. It is hence imperative that the gradient computation is efficient, and to this end, the backpropagation algorithm was introduced. Careful parameter initialization is also critical. The magnitudes of the hidden unit activations can either decrease or increase exponentially in the forward pass. The same is true of the gradient magnitudes in the backward pass, where these behaviors are known as the vanishing gradient and exploding gradient problems. Both impede training but can be avoided with appropriate initialization.

We've now defined the model and the loss function, and we can train a model for a given task. The next chapter discusses how to measure the model performance.

## Notes

<strong>Backpropagation:</strong> Efficient reuse of partial computations while calculating gradients in computational graphs has been repeatedly discovered, including by Werbos (1974), Bryson et al. (1979), LeCun (1985), and Parker (1985). However, the most celebrated description of this idea was by Rumelhart et al. (1985) and Rumelhart et al. (1986), who also coined the term “backpropagation.” This latter work kick-started a new phase of neural network research in the eighties and nineties; for the first time, it was practical to train networks with hidden layers. However, progress stalled due (in retrospect) to a lack of training data, limited computational power, and the use of sigmoid activations. Areas such as natural language processing and computer vision did not rely on neural network models until the remarkable image classification results of Krizhevsky et al. (2012) ushered in the modern era of deep learning.

The implementation of backpropagation in modern deep learning frameworks such as PyTorch and TensorFlow is an example of reverse-mode algorithmic differentiation. This is distinguished from forward-mode algorithmic differentiation in which the derivatives from the chain rule are accumulated while moving forward through the computational graph (see problem 7.13). Further information about algorithmic differentiation can be found in Griewank & Walther (2008) and Baydin et al. (2018).

<strong>Initialization:</strong> He initialization was first introduced by He et al. (2015). It follows closely from *Glorot* or *Xavier* initialization (Glorot & Bengio, 2010), which is very similar but does not consider the effect of the ReLU layer and so differs by a factor of two. Essentially the same method was proposed much earlier by LeCun et al. (2012) but with a slightly different motivation; in this case, sigmoidal activation functions were used, which naturally normalize the range of outputs at each layer, and hence help prevent an exponential increase in the magnitudes of the hidden units. However, if the pre-activations are too large, they fall into the flat regions of the sigmoid function and result in very small gradients. Hence, it is still important to initialize the weights sensibly. Klambauer et al. (2017) introduce the scaled exponential linear unit (SeLU) and show that, within a certain range of inputs, this activation function tends to make the activations in network layers automatically converge to mean zero and unit variance.

A completely different approach is to pass data through the network and then normalize by the empirically observed variance. *Layer-sequential unit variance initialization* (Mishkin & Matas, 2016) is an example of this kind of method, in which the weight matrices are initialized as orthonormal. GradInit (Zhu et al., 2021) randomizes the initial weights and temporarily fixes them while it learns non-negative scaling factors for each weight matrix. These factors are selected to maximize the decrease in the loss for a fixed learning rate subject to a constraint on the maximum gradient norm. *Activation normalization* or *ActNorm* adds a learnable scaling and offset parameter after each network layer at each hidden unit. They run an initial batch through the network and then choose the offset and scale so that the mean of the activations is zero and the variance one. After this, these extra parameters are learned as part of the model.

Closely related to these methods are schemes such as *BatchNorm* (Ioffe & Szegedy, 2015), in which the network normalizes the variance of each batch as part of its processing at every step. BatchNorm and its variants are discussed in chapter 11. Other initialization schemes have been proposed for specific architectures, including the *ConvolutionOrthogonal* initializer (Xiao et al., 2018a) for convolutional networks, *Fixup* (Zhang et al., 2019a) for residual networks, and *TFixup* (Huang et al., 2020a) and *DTFixup* (Xu et al., 2021b) for transformers.

<strong>Reducing memory requirements:</strong> Training neural networks is memory intensive. We must store both the model parameters and the pre-activations at the hidden units for every member of the batch during the forward pass. Two methods that decrease memory requirements are *gradient checkpointing* (Chen et al., 2016a) and *micro-batching* (Huang et al., 2019). In gradient checkpointing, the activations are only stored every *N* layers during the forward pass. During the backward pass, the intermediate missing activations are recalculated from the nearest check-point. In this manner, we can drastically reduce the memory requirements at the computational cost of performing the forward pass twice (problem 7.11). In micro-batching, the batch is subdivided into smaller parts, and the gradient updates are aggregated from each sub-batch before being applied to the network. A completely different approach is to build a reversible network (e.g., Gomez et al., 2017), in which the activations at the previous layer can be computed from the activations at the current one, so there is no need to cache anything during the forward pass (see chapter 16). Sohoni et al. (2019) review approaches to reducing memory requirements.

<strong>Distributed training:</strong> For sufficiently large models, the memory requirements or total required time may be too much for a single processor. In this case, we must use *distributed training*, in which training takes place in parallel across multiple processors. There are several approaches to parallelism. In *data parallelism*, each processor or *node* contains a full copy of the model but runs a subset of the batch (see Xing et al., 2015; Li et al., 2020b). The gradients from each node are aggregated centrally and then redistributed back to each node to ensure that the models remain consistent. This is known as <em>synchronous training.</em> The synchronization required to aggregate and redistribute the gradients can be a performance bottleneck, and this leads to the idea of asynchronous training. For example, in the <em>Hogwild!</em> algorithm (Recht et al., 2011), the gradient from a node is used to update a central model whenever it is ready. The updated model is then redistributed to the node. This means that each node may have a slightly different version of the model at any given time, so the gradient updates may be stale; however, it works well in practice. Other decentralized schemes have also been developed. For example, in Zhang et al. (2016a), the individual nodes update one another in a ring structure.

Data parallelism methods still assume that the entire model can be held in the memory of a single node. *Pipeline model parallelism* stores different layers of the network on different nodes and hence does not have this requirement. In a naïve implementation, the first node runs the forward pass for the batch on the first few layers and passes the result to the next node, which runs the forward pass on the next few layers and so on. In the backward pass, the gradients are updated in the opposite order. The obvious disadvantage of this approach is that each machine lies idle for most of the cycle. Various schemes revolving around each node processing micro-batches sequentially have been proposed to reduce this inefficiency (e.g., Huang et al., 2019; Narayanan et al., 2021a). Finally, in *tensor model parallelism*, computation at a single network layer is distributed across nodes (e.g., Shoeybi et al., 2019). A good overview of distributed training methods can be found in Narayanan et al. (2021b), who combine tensor, pipeline, and data parallelism to train a language model with one trillion parameters on 3072 GPUs.

## Problems

**Problem 7.1** A two-layer network with two hidden units in each layer can be defined as:

![c7-fig-5040.jpg](./images/c7-fig-5040.jpg)

(7.34)

where the functions *a*\[•\] are ReLU functions. Compute the derivatives of the output *y* with respect to each of the 13 parameters <strong>*ϕ*</strong><sub>•</sub>, *θ*<sub>••</sub>, and *ψ*<sub>••</sub> directly (i.e., not using the backpropagation algorithm). The derivative of the ReLU function with respect to its input *∂a*\[*z*\]<em>/∂z</em> is the indicator function 𝕀\[<em>z ></em> 0\], which returns one if the argument is greater than zero and zero otherwise (figure 7.6).

**Problem 7.2** Find an expression for the final term in each of the five chains of derivatives in equation 7.12.

**Problem 7.3** What size are each of the terms in equation 7.19?

**Problem 7.4** Calculate the derivative <em>∂ℓ<sub>i</sub>/∂f</em>\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] for the least squares loss function:

![c7-fig-5041.jpg](./images/c7-fig-5041.jpg)

(7.35)

**Problem 7.5** Calculate the derivative <em>∂ℓ<sub>i</sub>/∂</em>f\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] for the binary classification loss function:

![c7-fig-5042.jpg](./images/c7-fig-5042.jpg)

(7.36)

where the function sig\[•\] is the logistic sigmoid and is defined as:

![c7-fig-5043.jpg](./images/c7-fig-5043.jpg)

(7.37)

**Problem 7.6\*** Show that for **z** = <strong>*β*</strong> + **Ωh**:

![c7-fig-5044.jpg](./images/c7-fig-5044.jpg),

where ∂**z**/∂**h** is a matrix containing the term <em>∂z<sub>i</sub>/∂h<sub>j</sub></em> in its <em>i<sup>th</sup></em> column and <em>j<sup>th</sup></em> row. To do this, first find an expression for the constituent elements <em>∂z<sub>i</sub>/∂h<sub>j</sub></em>, and then consider the form that the matrix ∂**z**/∂**h** must take.

**Problem 7.7** Consider the case where we use the logistic sigmoid (see equation 7.37) as an activation function, so *h* = sig\[*f*\]. Compute the derivative *∂h/∂f* for this activation function. What happens to the derivative when the input takes (i) a large positive value and (ii) a large negative value?

**Problem 7.8** Consider using (i) the Heaviside function and (ii) the rectangular function as activation functions:

![c7-fig-5045.jpg](./images/c7-fig-5045.jpg)

(7.38)

and

![c7-fig-5046.jpg](./images/c7-fig-5046.jpg)

(7.39)

Discuss why these functions are problematic for neural network training with gradient-based optimization methods.

**Problem 7.9\*** Consider a loss function *ℓ*\[**f**\], where **f** = <strong>*β*</strong> + **Ωh**. We want to find how the loss *ℓ* changes when we change **Ω**, which we'll express with a matrix that contains the derivative *∂ℓ/∂*Ω<em><sub>ij</sub></em> at the <em>i<sup>th</sup></em> row and <em>j<sup>th</sup></em> column. Find an expression for <em>∂f<sub>i</sub>/∂</em>Ω<em><sub>ij</sub></em> and, using the chain rule, show that:

![c7-fig-5047.jpg](./images/c7-fig-5047.jpg)

(7.40)

**Problem 7.10\*** Derive the equations for the backward pass of the backpropagation algorithm for a network that uses leaky ReLU activations, which are defined as:

![c7-fig-5048.jpg](./images/c7-fig-5048.jpg)

(7.41)

where *α* is a small positive constant (typically 0.1).

**Problem 7.11** Consider training a network with fifty layers, where we only have enough memory to store the pre-activations at every tenth hidden layer during the forward pass. Explain how to compute the derivatives in this situation using gradient checkpointing.

**Problem 7.12\*** This problem explores computing derivatives on general acyclic computational graphs. Consider the function:

![c7-fig-5049.jpg](./images/c7-fig-5049.jpg)

(7.42)

We can break this down into a series of intermediate computations so that:

![c7-fig-5050.jpg](./images/c7-fig-5050.jpg)

(7.43)

The associated computational graph is depicted in figure 7.9. Compute the derivative *∂y/∂x* by *reverse-mode differentiation*. In other words, compute in order:

![c7-fig-5051.jpg](./images/c7-fig-5051.jpg)

(7.44)

using the chain rule in each case to make use of the derivatives already computed.

![c7-fig-0009.jpg](./images/c7-fig-0009.jpg)

_Figure 7.9 Computational graph for problem 7.12 and problem 7.13. Adapted from Domke (2010)._

**Problem 7.13\*** For the same function in problem 7.42, compute the derivative *∂y/∂x* by *forward-mode differentiation*. In other words, compute in order:

![c7-fig-5052.jpg](./images/c7-fig-5052.jpg)

(7.45)

using the chain rule in each case to make use of the derivatives already computed. Why do we not use forward-mode differentiation when we calculate the parameter gradients for deep networks?

**Problem 7.14** Consider a random variable *a* with variance Var\[*a*\] = *σ*<sup>2</sup> and a symmetrical distribution around the mean 𝔼\[*a*\] = 0. Prove that if we pass this variable through the ReLU function:

![c7-fig-5053.jpg](./images/c7-fig-5053.jpg)

(7.46)

then the second moment of the transformed variable is 𝔼\[*b*<sup>2</sup>\] = *σ*<sup>2</sup>/2.

**Problem 7.15** What would you expect to happen if we initialized all of the weights and biases in the network to zero?

**Problem 7.16** Implement the code in figure 7.8 in PyTorch and plot the training loss as a function of the number of epochs.

**Problem 7.17** Change the code in figure 7.8 to tackle a binary classification problem. You will need to (i) change the targets *y* so they are binary, (ii) change the network to predict numbers between zero and one (iii) change the loss function appropriately.

## Endnotes

> **1.** Note that we did not actually need the derivatives <em>∂l<sub>i</sub>/∂h<sub>k</sub></em> of the loss with respect to the activations.In the final backpropagation algorithm, we will not compute these explicitly.
