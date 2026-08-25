# Chapter 16 Normalizing flows

Chapter 15 introduced generative adversarial networks (GANs). These are generative models that pass a latent variable through a deep network to create a new sample. GANs are trained using the principle that the samples should be indistinguishable from real data. However, they don't define a distribution over data examples. Hence, assessing the probability that a new example belongs to the same dataset isn't straightforward.

In this chapter, we describe *normalizing flows*. These learn a probability model by transforming a simple distribution into a more complicated one using a deep network. Normalizing flows can both sample from this distribution and evaluate the probability of new examples. However, they require specialized architecture: each layer must be *invertible*. In other words, it must be able to transform data in both directions.

## 16.1 1D example

Normalizing flows are probabilistic generative models: they fit a probability distribution to training data (figure 14.2b). Consider modeling a 1D distribution *Pr*(*x*). Normalizing flows start with a simple tractable *base* distribution *Pr*(*z*) over a latent variable *z* and apply a function *x* = f\[*z*, <strong>*ϕ*</strong>\], where the parameters <strong>*ϕ*</strong> are chosen so that *Pr*(*x*) has the desired distribution (figure 16.1). Generating a new example *x\** is easy; we draw *z\** from the base density and pass this through the function so that *x\** = f\[*z\**, <strong>*ϕ*</strong>\].

![c16-fig-0001.jpg](./images/c16-fig-0001.jpg)

<em>Figure 16.1 Transforming probability distributions. a) The base density is a standard normal defined on a latent variable *z*. b) This variable is transformed by a function *x* = f\[*z*, <strong>*ϕ*</strong>\] to a new variable *x*, which c) has a new distribution. To sample from this model, we draw values *z* from the base density (green and brown arrows in panel (a) show two examples). We pass these through the function f\[*z*, <strong>*ϕ*</strong>\] as shown by dotted arrows in panel (b) to generate the values of *x*, which are indicated as arrows in panel (c).</em>

### 16.1.1 Measuring probability

Measuring the probability of a data point *x* is more challenging. Consider applying a function f\[*z*, <strong>*ϕ*</strong>\] to random variable *z* with known density *Pr*(*z*). The probability density will decrease in areas that are stretched by the function and increase in areas that are compressed so that the area under the new distribution remains one. The degree to which a function f\[*z*, <strong>*ϕ*</strong>\] stretches or compresses its input depends on the magnitude of its gradient. If a small change to the input causes a larger change in the output, it stretches the function. If a small change to the input causes a smaller change in the output, it compresses the function (figure 16.2).

![c16-fig-0002.jpg](./images/c16-fig-0002.jpg)

<em>Figure 16.2 Transforming distributions. The base density (cyan, bottom) passes through a function (blue curve, top right) to create the model density (orange, left). Consider dividing the base density into equal intervals (gray vertical lines). The probability mass between adjacent lines must remain the same after transformation. The cyan-shaded region passes through a part of the function where the gradient is larger than one, so this region is stretched. Consequently, the height of the orange-shaded region must be lower so that it retains the same area as the cyan-shaded region. In other places (e.g., *z* = −2), the gradient is less than one, and the model density increases relative to the base density.</em>

More precisely, the probability of data *x* under the transformed distribution is:

![c16-fig-5001.jpg](./images/c16-fig-5001.jpg)

(16.1)

where *z* = f<em><sup>−</sup></em><sup>1</sup>\[*x*, <strong>*ϕ*</strong>\] is the latent variable that created *x*. The term *Pr*(*z*) is the original probability of this latent variable under the base density. This is moderated according to the magnitude of the derivative of the function. If this is greater than one, then the probability decreases. If it is smaller, the probability increases.

---

Notebook 16.1

1D normalizing flows

---

### 16.1.2 Forward and inverse mappings

To draw samples from the distribution, we need the forward mapping *x* = f\[*z*, <strong>*ϕ*</strong>\], but to measure the likelihood, we need to compute the inverse *z* = f<em><sup>−</sup></em><sup>1</sup>\[*x*, <strong>*ϕ*</strong>\]. Hence, we need to choose f\[*z*, <strong>*ϕ*</strong>\] judiciously so that it is *invertible*.

---

Problems 16.1–16.2

---

The forward mapping is sometimes termed the *generative direction*. The base density is usually chosen to be a standard normal distribution. Hence, the inverse mapping is termed the *normalizing direction* since this takes the complex distribution over *x* and turns it into a normal distribution over *z* (figure 16.3).

![c16-fig-0003.jpg](./images/c16-fig-0003.jpg)

<em>Figure 16.3 Inverse mapping (normalizing direction). If the function is invertible, then it's possible to transform the model density back to the original base density. The probability of a point *x* under the model density depends partly on the probability of the equivalent point *z* under the base density (see equation 16.1).</em>

### 16.1.3 Learning

To learn the distribution, we find parameters <strong>*ϕ*</strong> that maximize the likelihood of the training data ![c16-fig-5002.jpg](./images/c16-fig-5002.jpg) or equivalently minimize the negative log-likelihood:

![c16-fig-5003.jpg](./images/c16-fig-5003.jpg)

(16.2)

where we have assumed that the data are independent and identically distributed in the first line and used the likelihood definition from equation 16.1 in the third line.

## 16.2 General case

The previous section developed a simple 1D example that modeled a probability distribution *Pr*(*x*) by transforming a simpler base density *Pr*(*z*). We now extend this to multivariate distributions *Pr*(**x**) and *Pr*(**z**) and add the complication that the transformation is defined by a deep neural network.

Consider applying a function **x** = **f**\[**z**, <strong>*ϕ*</strong>\] to a random variable **z** ∈ ℝ<em><sup>D</sup></em> with base density *Pr*(**z**), where **f**\[**z**, <strong>*ϕ*</strong>\] is a deep network. The resulting variable **x** ∈ ℝ<em><sup>D</sup></em> has a new distribution. A new sample **x**\* can be drawn from this distribution by (i) drawing a sample **z**\* from the base density and (ii) passing this through the neural network so that **x**\* = **f**\[**z**\*, <strong>*ϕ*</strong>\].

By analogy with equation 16.1, the likelihood of a sample under this distribution is:

![c16-fig-5004.jpg](./images/c16-fig-5004.jpg)

(16.3)

where **z** = **f**<em><sup>−</sup></em><sup>1</sup>\[**x**, <strong>*ϕ*</strong>\] is the latent variable **z** that created **x**. The first term is the inverse of the determinant of the *D* × *D* Jacobian matrix ∂**f**\[**z**, <strong>*ϕ*</strong>\]/∂**z**, which contains terms ∂f<em><sub>i</sub></em>\[**z**, <strong>*ϕ*</strong>\]<em>/∂z<sub>j</sub></em> at position (*i*, *j*). Just as the absolute derivative measured the change of area at a point on a 1D function when the function was applied, the absolute determinant measures the change in volume at a point in the multivariate function. The second term is the probability of the latent variable under the base density.

---

Appendix B.3.8

Determinant

---

---

Appendix B.5

Jacobian

---

### 16.2.1 Forward mapping with a deep neural network

In practice, the forward mapping **f**\[**z**, <strong>*ϕ*</strong>\] is usually defined by a neural network, consisting of a series of layers **f**<em><sub>k</sub></em>\[•, <strong>*ϕ*<em><sub>k</sub></em></strong>\] with parameters <strong>*ϕ*<em><sub>k</sub></em></strong>, which are composed together as:

![c16-fig-5005.jpg](./images/c16-fig-5005.jpg)

(16.4)

The inverse mapping (normalizing direction) is defined by the composition of the inverse of each layer ![c16-fig-5006.jpg](./images/c16-fig-5006.jpg) applied in the opposite order:

![c16-fig-5007.jpg](./images/c16-fig-5007.jpg)

(16.5)

The base density *Pr*(**z**) is usually defined as a multivariate standard normal (i.e., with mean zero and identity covariance). Hence, the effect of each subsequent inverse layer is to gradually move or “flow” the data density toward this normal distribution (figure 16.4). This gives rise to the name “normalizing flows.”

![c16-fig-0004.jpg](./images/c16-fig-0004.jpg)

<em>Figure 16.4 Forward and inverse mappings for a deep neural network. The base density (left) is gradually transformed by the network layers f<sub>1</sub>\[•, <strong>*ϕ*</strong><sub>1</sub>\], f<sub>2</sub>\[•, <strong>*ϕ*</strong><sub>2</sub>\], … to create the model density. Each layer is invertible, and we can equivalently think of the inverse of the layers as gradually transforming (or “flowing”) the model density back to the base density.</em>

The Jacobian of the forward mapping can be expressed as:

![c16-fig-5008.jpg](./images/c16-fig-5008.jpg)

(16.6)

where we have overloaded the notation to make **f**<em><sub>k</sub></em> the output of the function **f**<em><sub>k</sub></em>\[•, <strong>*ϕ*</strong><em><sub>k</sub></em>\]. The absolute determinant of this Jacobian can be computed by taking the product of the individual absolute determinants:

![c16-fig-5009.jpg](./images/c16-fig-5009.jpg)

(16.7)

The absolute determinant of the Jacobian of the inverse mapping is found by applying the same rule to equation 16.5. It is the reciprocal of the absolute determinant in the forward mapping.

---

Problem 16.3

---

We train normalizing flows with a dataset {**x**<em><sub>i</sub></em>} of *I* training examples using the negative log-likelihood criterion:

![c16-fig-5010.jpg](./images/c16-fig-5010.jpg)

(16.8)

where **z**<em><sub>i</sub></em> = **f**<em><sup>−</sup></em><sup>1</sup>\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\], *Pr*(**z**<em><sub>i</sub></em>) is measured under the base distribution, and the absolute determinant |∂**f**\[**z**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\]/∂**z**<em><sub>i</sub></em>| is given by equation 16.7.

### 16.2.2 Desiderata for network layers

The theory of normalizing flows is straightforward. However, for this to be practical, we need neural network layers **f**<em><sub>k</sub></em> that have four properties.

1. 1. Collectively, the set of network layers must be sufficiently *expressive* to map a multivariate standard normal distribution to an arbitrary density.
2. 2. The network layers must be *invertible* ; each must define a unique one-to-one map ping from any input point to an output point (a *bijection* ). If multiple inputs were mapped to the same output, the inverse would be ambiguous.
3. 3. It must be possible to compute the *inverse* of each layer *efficiently* . We need to do this every time we evaluate the likelihood. This happens repeatedly during training, so there must be a closed-form solution or a fast algorithm for the inverse.
4. 4. It also must be possible to evaluate the *determinant* of the Jacobian *efficiently* for either the forward or inverse mapping.

---

Appendix B.1

Bijection

---

## 16.3 Invertible network layers

We now describe different invertible network layers or *flows* for use in these models. We start with linear and elementwise flows. These are easy to invert, and it's possible to compute the determinant of their Jacobians, but neither is sufficiently expressive to describe arbitrary transformations of the base density. However, they form the building blocks of coupling, autoregressive, and residual flows, which are all more expressive.

### 16.3.1 Linear flows

A linear flow has the form **f**\[**h**\] = <strong>*β*</strong> + **Ωh**. If the matrix **Ω** is invertible, the linear transform is invertible. For **Ω** ∈ ℝ<em><sup>D</sup><sup>×</sup><sup>D</sup></em>, the computation of the inverse is 𝒪\[*D*<sup>3</sup>\]. The determinant of the Jacobian is just the determinant of **Ω**, which can also be computed in 𝒪\[*D*<sup>3</sup>\]. This means that linear flows become expensive as the dimension *D* increases.

---

Appendix A

Big O notation

---

If the matrix **Ω** takes a special form, then inversion and computation of the determinant can become more efficient, but the transformation becomes less general. For example, diagonal matrices require only 𝒪\[*D*\] computation for the inversion and determinant, but the elements of **h** don't interact. Orthogonal matrices are also more efficient to invert, and their determinant is fixed, but they do not allow scaling of the individual dimensions. Triangular matrices are more practical; they are invertible using a process known as back-substitution, which is 𝒪\[*D*<sup>2</sup>\], and the determinant is just the product of the diagonal values.

---

Appendix B.4

Matrix types

---

---

Problem 16.4

---

One way to make a linear flow that is general, efficient to invert, and for which the Jacobian can be computed efficiently is to parameterize it directly in terms of the LU decomposition. In other words, we use:

![c16-fig-5011.jpg](./images/c16-fig-5011.jpg)

(16.9)

where **P** is a predetermined permutation matrix, **L** is a lower triangular matrix, **U** is an upper triangular matrix with zeros on the diagonal, and **D** is a diagonal matrix that supplies those missing diagonal elements. This can be inverted in 𝒪\[*D*<sup>2</sup>\], and the log determinant is just the sum of the log of the absolute values on the diagonal of **D**.

Unfortunately, linear flows are not sufficiently expressive. When a linear function **f**\[**h**\] = <strong>*β*</strong> + **Ωh** is applied to normally distributed input Norm<strong><sub>h</sub></strong>\[<strong>*μ*</strong>, **Σ**\], then the result is also normally distributed with mean and variance, <strong>*β*</strong> + <strong>Ω*μ*</strong> and **ΩΣΩ**<em><sup>T</sup></em>, respectively. Hence, it is not possible to map a normal distribution to an arbitrary density using linear flows alone.

---

Problems 16.5–16.6

---

### 16.3.2 Elementwise flows

Since linear flows are not sufficiently expressive, we must turn to nonlinear flows. The simplest of these are elementwise flows, which apply a pointwise nonlinear function f\[•, <strong>*ϕ*</strong>\] with parameters <strong>*ϕ*</strong> to each element of the input so that:

![c16-fig-5012.jpg](./images/c16-fig-5012.jpg)

(16.10)

The Jacobian ∂**f**\[**h**\]/∂**h** is diagonal since the <em>d<sup>th</sup></em> input to **f**\[**h**\] only affects the <em>d<sup>th</sup></em> output. Its determinant is the product of the entries on the diagonal, so:

![c16-fig-5013.jpg](./images/c16-fig-5013.jpg)

(16.11)

The function f\[•, <strong>*ϕ*</strong>\] could be a fixed invertible nonlinearity like the leaky ReLU (figure 3.13), in which case there are no parameters, or it may be any parameterized invertible one-to-one mapping. A simple example is a piecewise linear function with *K* regions (figure 16.5) which maps \[0, 1\] to \[0, 1\] as:

![c16-fig-5014.jpg](./images/c16-fig-5014.jpg)

(16.12)

---

Problem 16.7

---

where the parameters *ϕ*<sub>1</sub>, *ϕ*<sub>2</sub>, …, <em>ϕ<sub>K</sub></em> are positive and sum to *K*, and *b* = ⌊<em>K<sub>h</sub></em>⌋ is the index of the bin that contains *h*. The first term is the sum of all the preceding bins, and the second term represents the proportion of the way through the current bin that *h* lies. This function is easy to invert, and its gradient can be calculated almost everywhere. There are many similar schemes for creating smooth functions, often using splines with parameters that ensure the function is monotonic and hence invertible.

---

Problems 16.8–16.9

---

![c16-fig-0005.jpg](./images/c16-fig-0005.jpg)

<em>Figure 16.5 piecewise linear mapping. An invertible piecewise linear mapping *h*′ = f\[*h*, <strong>*ϕ*</strong>\] can be created by dividing the input domain *h* ∈ \[0, 1\] into *K* equally sized regions (here *K* = 5). Each region has a slope with parameter, <strong>*ϕ*</strong><em><sub>k</sub></em>. a) If these parameters are positive and sum to one, then b) the function will be invertible and map to the output domain *h*′ ∈ \[0, 1\].</em>

Elementwise flows are nonlinear but don't mix input dimensions, so they can't create correlations between variables. When alternated with linear flows (which do mix dimensions), more complex transformations can be modeled. However, in practice, elementwise flows are used as components of more complex layers like *coupling flows*.

### 16.3.3 Coupling flows

*Coupling flows* divide the input **h** into two parts so that ![c16-fig-5015.jpg](./images/c16-fig-5015.jpg) and define the flow **f**\[**h**, <strong>*ϕ*</strong>\] as:

![c16-fig-5020.jpg](./images/c16-fig-5020.jpg)

(16.13)

Here **g**\[•, <strong>*ϕ*</strong>\] is an elementwise flow (or other invertible layer) with parameters <strong>*ϕ*</strong>\[**h**<sub>1</sub>\] that are themselves a nonlinear function of the inputs **h**<sub>1</sub> (figure 16.6). The function <strong>*ϕ*</strong>\[•\] is usually a neural network of some kind and does not have to be invertible. The original variables can be recovered as:

![c16-fig-5021.jpg](./images/c16-fig-5021.jpg)

(16.14)

![c16-fig-0006.jpg](./images/c16-fig-0006.jpg)

<em>Figure 16.6 Coupling flows. a) The input (orange vector) is divided into **h**<sub>1</sub> and **h**<sub>2</sub>. The first part ![c16-fig-5016.jpg](./images/c16-fig-5016.jpg) of the output (cyan vector) is a copy of **h**<sub>1</sub>. The output ![c16-fig-5017.jpg](./images/c16-fig-5017.jpg) is created by applying an invertible transformation **g**\[, <strong>*ϕ*</strong>\] to **h**<sub>2</sub>, where the parameters <strong>*ϕ*</strong> are themselves a (not necessarily invertible) function of **h**<sub>1</sub>. b) In the inverse mapping, ![c16-fig-5018.jpg](./images/c16-fig-5018.jpg). This allows us to calculate the parameters <strong>*ϕ*</strong>\[**h**<sub>1</sub>\] and then apply the inverse ![c16-fig-5019.jpg](./images/c16-fig-5019.jpg) to retrieve **h**<sub>2</sub>.</em>

If the function **g**\[•, <strong>*ϕ*</strong>\] is an elementwise flow, the Jacobian will be diagonal with the identity matrix in the top-left quadrant and the derivatives of the elementwise transformation in the bottom right. Its determinant is the product of these diagonal values.

The inverse and Jacobian can be computed efficiently, but this approach only transforms the second half of the parameters in a way that depends on the first half. To make a more general transformation, the elements of **h** are randomly shuffled using permutation matrices between layers, so every variable is ultimately transformed by every other. In practice, these permutation matrices are difficult to learn. Hence, they are initialized randomly and then frozen. For structured data like images, the channels are divided into two halves **h**<sub>1</sub> and **h**<sub>2</sub> and permuted between layers using 1×1 convolutions.

---

Appendix B.4.4

Permutation matrix

---

### 16.3.4 Autoregressive flows

Autoregressive flows are a generalization of coupling flows that treat each input dimension as a separate “block” (figure 16.7). They compute the <em>d<sup>th</sup></em> dimension of the output **h**′ based on the first *d*−1 dimensions of the input **h**:

![c16-fig-5025.jpg](./images/c16-fig-5025.jpg)

(16.15)

![c16-fig-0007.jpg](./images/c16-fig-0007.jpg)

<em>Figure 16.7 Autoregressive flows. The input **h** (orange column) and output **h**′ (cyan column) are split into their constituent dimensions (here four dimensions). a) Output ![c16-fig-5022.jpg](./images/c16-fig-5022.jpg) is an invertible transformation of input *h*<sub>1</sub>. Output ![c16-fig-5023.jpg](./images/c16-fig-5023.jpg) is an invertible function of input *h*<sub>2</sub> where the parameters depend on *h*<sub>1</sub>. Output ![c16-fig-5024.jpg](./images/c16-fig-5024.jpg) is an invertible function of input *h*<sub>3</sub> where the parameters depend on previous inputs *h*<sub>1</sub> and *h*<sub>2</sub>, and so on. None of the outputs depend on one another, so they can be computed in parallel. b) The inverse of the autoregressive flow is computed using a similar method as for coupling flows. However, notice that to compute *h*<sub>2</sub> we must already know *h*<sub>1</sub>, to compute *h*<sub>3</sub>, we must already know *h*<sub>1</sub>and *h*<sub>2</sub>, and so on. Consequently, the inverse cannot be computed in parallel.</em>

The function g\[•, •\] is termed the *transformer*,<sup>1</sup> and the parameters <strong>*ϕ*</strong>, <strong>*ϕ*</strong>\[*h*<sub>1</sub>\], <strong>*ϕ*</strong>\[*h*<sub>1</sub><em>, h</em><sub>2</sub>\], … are termed *conditioners*. As for coupling flows, the transformer g\[•, <strong>*ϕ*</strong>\] must be invertible, but the conditioners <strong>*ϕ*</strong>\[•\] can take any form and are usually neural networks. If the transformer and conditioner are sufficiently flexible, autoregressive flows are *universal approximators* in that they can represent any probability distribution.

It's possible to compute all of the entries of the output **h**′ in parallel using a network with appropriate masks so that the parameters <strong>*ϕ*</strong> at position *d* only depend on previous positions. This is known as a *masked autoregressive flow*. The principle is very similar to masked self-attention (section 12.7.2); connections that relate inputs to previous outputs are pruned.

Inverting the transformation is less efficient. Consider the forward mapping:

![c16-fig-5026.jpg](./images/c16-fig-5026.jpg)

(16.16)

This must be inverted sequentially using a similar principle as for coupling flows:

![c16-fig-5027.jpg](./images/c16-fig-5027.jpg)

(16.17)

This can't be done in parallel as the computation for <em>h<sub>d</sub></em> depends on *h*<sub>1:</sub><em><sub>d−</sub></em><sub>1</sub> (i.e., the partial results so far). Hence, inversion is time-consuming when the input is large.

---

Notebook 16.2

Autoregressive flows

---

### 16.3.5 Inverse autoregressive flows

Masked autoregressive flows are defined in the normalizing (inverse) direction. This is required to evaluate the likelihood efficiently and hence to learn the model. However, sampling requires the forward direction, in which each variable must be computed sequentially at each layer, which is slow. If we use an autoregressive flow for the forward (generative) transformation, then sampling is efficient, but computing the likelihood (and training) is slow. This is known as an *inverse autoregressive flow*.

A trick that allows fast learning and also fast (but approximate) sampling is to build a masked autoregressive flow to learn the distribution (the teacher) and then use this to train an inverse autoregressive flow from which we can sample efficiently (the student). This requires a different formulation of normalizing flows that learns from another function rather than a set of samples (see section 16.5.3).

### 16.3.6 Residual flows: iRevNet

*Residual flows* take their inspiration from residual networks. They divide the input into two parts ![c16-fig-5028.jpg](./images/c16-fig-5028.jpg) (as for coupling flows) and define the outputs as:

![c16-fig-5029.jpg](./images/c16-fig-5029.jpg)

(16.18)

where **f**<sub>1</sub>\[•, <strong>*ϕ*</strong><sub>1</sub>\] and **f**<sub>2</sub>\[•, <strong>*ϕ*</strong><sub>2</sub>\] are two functions that do not necessarily have to be invertible (figure 16.8). The inverse can be computed by reversing the order of computation:

![c16-fig-5030.jpg](./images/c16-fig-5030.jpg)

(16.19)

![c16-fig-0008.jpg](./images/c16-fig-0008.jpg)

<em>Figure 16.8 Residual flows. a) An invertible function is computed by splitting the input into **h**<sub>1</sub> and **h**<sub>2</sub> and creating two residual layers. In the first, **h**<sub>2</sub> is processed and **h**<sub>1</sub> is added. In the second, the result is processed, and **h**<sub>2</sub> is added. b) In the reverse mechanism the functions are computed in the opposite order, and the addition operation becomes subtraction.</em>

As for coupling flows, the division into blocks restricts the family of transformations that can be represented. Hence, the inputs are permuted between layers so that the variables can mix in arbitrary ways.

This formulation can be inverted easily, but for general functions **f**<sub>1</sub>\[•, <strong>*ϕ*</strong><sub>1</sub>\] and **f**<sub>2</sub>\[•, <strong>*ϕ*</strong><sub>2</sub>\], there is no efficient way to compute the Jacobian. This formulation is sometimes used to save memory when training residual networks; because the network is invertible, storing the activations at each layer in the forward pass is unnecessary.

---

Problem 16.10

---

### 16.3.7 Residual flows and contraction mappings: iResNet

A different approach to exploiting residual networks is to utilize the *Banach fixed point theorem* or *contraction mapping theorem*, which states that every contraction mapping has a fixed point. A contraction mapping f\[•\] has the property that:

![c16-fig-5031.jpg](./images/c16-fig-5031.jpg)

(16.20)

where dist\[•, •\] is a distance function and 0 &lt; *β* &lt; 1. When a function with this property is iterated (i.e., the output is repeatedly passed back in as an input), the result converges to a fixed point where f\[*z*\] = *z* (figure 16.9). To understand this, consider applying the function to both the fixed point and the current position; the fixed point remains static, but the distance between the two must become smaller, so the current position must get closer to the fixed point.

---

Notebook 16.3

Contraction mappings

---

![c16-fig-0009.jpg](./images/c16-fig-0009.jpg)

<em>Figure 16.9 Contraction mappings. If a function has an absolute slope of less than one everywhere, iterating the function converges to a fixed point f\[*z*\] = *z*. a) Starting at *z*<sub>0</sub>, we evaluate *z*<sub>1</sub> = f\[*z*<sub>0</sub>\]. We then pass *z*<sub>1</sub> back into the function and iterate. Eventually, the process converges to the point where f\[*z*\] = *z* (i.e., where the function crosses the dashed diagonal identity line). b) This can be used to invert equations of the form *y* = *z* + f\[*z*\] for a value *y\** by noticing that the fixed point of *y\** − *f*\[*z*\] (where the orange line crosses the dashed identity line) is at the same position as where *y\** = *z* + f\[*z*\].</em>

This theorem can be exploited to invert an equation of the form:

![c16-fig-5032.jpg](./images/c16-fig-5032.jpg)

(16.21)

if f\[*z*\] is a contraction mapping. In other words, it can be used to find the *z\** that maps to a given value, *y\**. This can be done by starting with any point *z*<sub>0</sub> and iterating <em>z<sub>k</sub></em><sub>+1</sub> = *y\** − f\[<em>z<sub>k</sub></em>\]. This has a fixed point at *z* + f\[*z*\] = *y\** (figure 16.9b).

The same principle can be used to invert residual network layers of the form **h**′ = **h** +**f**\[**h**, <strong>*ϕ*</strong>\] if we ensure that **f**\[**h**, <strong>*ϕ*</strong>\] is a contraction mapping. In practice, this means that the Lipschitz constant must be less than one. Assuming that the slope of the activation functions is not greater than one, this is equivalent to ensuring the largest eigenvalue of each weight matrix **Ω** must be less than one. A crude way to do this is to ensure that the absolute magnitudes of the weights **Ω** are small by clipping them.

---

Appendix B.1.1

Lipschitz constant

---

---

Appendix B.3.7

Eigenvalues

---

The Jacobian determinant cannot be computed easily, but its logarithm can be approximated using a series of tricks.

![c16-fig-5033.jpg](./images/c16-fig-5033.jpg)

(16.22)

where we have used the identity log\[|**A**|\] = trace\[log\[**A**\]\] in the first line and expanded this into a power series in the second line.

Even when we truncate this series, it's still computationally expensive to compute the trace of the constituent terms. Hence, we approximate this using *Hutchinson's trace estimator*. Consider a normal random variable <strong>*ϵ*</strong> with mean **0** and variance **I**. The trace of a matrix **A** can be estimated as:

![c16-fig-5034.jpg](./images/c16-fig-5034.jpg)

(16.23)

---

Appendix B.3.8

Trace

---

where the first line is true because 𝔼\[<strong>*ϵϵ*</strong><em><sup>T</sup></em>\] = **I**. The second line derives from the properties of the expectation operator. The third line comes from the linearity of the trace operator. The fourth line is due to the invariance of the trace to cyclic permutation. The final line is true because the argument in the fourth line is now a scalar. We estimate the trace by drawing samples <strong>*ϵ*</strong><em><sub>i</sub></em> from *Pr*(<strong>*ϵ*</strong>):

![c16-fig-5035.jpg](./images/c16-fig-5035.jpg)

(16.24)

In this way, we can approximate the trace of the powers of the Taylor expansion (equation 16.22) and evaluate the log probability.

## 16.4 Multi-scale flows

In normalizing flows, the latent space **z** must be the same size as the data space **x**, but we know that natural datasets can often be described by fewer underlying variables. At some point, we have to introduce all of these variables, but it is inefficient to pass them through the entire network. This leads to the idea of *multi-scale flows* (figure 16.10).

![c16-fig-0010.jpg](./images/c16-fig-0010.jpg)

<em>Figure 16.10 Multiscale flows. The latent space **z** must be the same size as the model density in normalizing flows. However, it can be partitioned into several components, which can be gradually introduced at different layers. This makes both density estimation and sampling faster. For the inverse process, the black arrows are reversed, and the last part of each block skips the remaining processing. For example, ![c16-fig-5036.jpg](./images/c16-fig-5036.jpg) only operates on the first three blocks, and the fourth block becomes **z**<sub>4</sub> and is assessed against the base density.</em>

In the generative direction, multi-scale flows partition the latent vector into **z** = \[**z**<sub>1</sub>, **z**<sub>2</sub>, …, **z**<em><sub>N</sub></em>\]. The first partition **z**<sub>1</sub> is processed by a series of reversible layers with the same dimension as **z**<sub>1</sub> until, at some point, **z**<sub>2</sub> is appended and combined with the first partition. This continues until the network is the same size as the data **x**. In the normalizing direction, the network starts at the full dimension of **x**, but when it reaches the point where **z**<em><sub>n</sub></em> was added, this is assessed against the base distribution.

## 16.5 Applications

We now describe three applications of normalizing flows. First, we consider modeling probability densities. Second, we consider the GLOW model for synthesizing images. Finally, we discuss using normalizing flows to approximate other distributions.

### 16.5.1 Modeling densities

Of the four generative models discussed in this book, normalizing flows is the only model that can compute the exact log-likelihood of a new sample. Generative adversarial networks are not probabilistic, and both variational autoencoders and diffusion models can only return a lower bound on the likelihood.<sup>2</sup> Figure 16.11 depicts the estimated probability distributions in two toy problems using i-ResNet. One application of density estimation is anomaly detection; the data distribution of a clean dataset is described using a normalizing flow model. New examples with low probability are flagged as outliers. However, caution must be used as there may exist outliers with high probability that don't fall in the typical set (see figure 8.13).

![c16-fig-0011.jpg](./images/c16-fig-0011.jpg)

_Figure 16.11 Modeling densities. a) Toy 2D data samples. b) Modeled density using iResNet. c–d) Second example. Adapted from Behrmann et al. (2019)_

### 16.5.2 Synthesis

*Generative flows*, or *GLOW*, is a normalizing flow model that can create high-fidelity images (figure 16.12) and uses many of the ideas from this chapter. It is easiest understood in the normalizing direction. GLOW starts with a 256×256×3 tensor containing an RGB image. It uses coupling layers, in which the channels are partitioned into two halves. The second half is subject to a different affine transform at each spatial position, where the parameters of the affine transformation are computed by a 2D convolutional neural network run on the other half of the channels. The coupling layers are alternated with 1 × 1 convolutions, parameterized as LU decompositions which mix the channels.

![c16-fig-0012.jpg](./images/c16-fig-0012.jpg)

_Figure 16.12 Samples from GLOW trained on the CelebA HQ dataset (Karras et al., 2018). The samples are of reasonable quality, although GANs and diffusion models produce superior results. Adapted from Kingma & Dhariwal (2018)._

Periodically, the resolution is halved by combining each 2 × 2 patch into one position with four times as many channels. GLOW is a multi-scale flow, and some of the channels are periodically removed to become part of the latent vector **z**. Images are discrete (due to the quantization of RGB values), so noise is added to the inputs to prevent the training likelihood increasing without bound. This is known as *dequantization*.

To sample more realistic images, the GLOW model samples from the base density raised to a positive power. This chooses examples that are closer to the center of the density rather than from the tails. This is similar to the truncation trick in GANs (figure 15.10). Notably, the samples are not as good as those from GANs or diffusion models. It is unknown whether this is due to a fundamental restriction associated with invertible layers or merely because less research effort has been invested in this goal.

Figure 16.13 shows an example of interpolation using GLOW. Two latent vectors are computed by transforming two real images in the normalizing direction. Intermediate points between these latent vectors are computed by linear interpolation, and these are projected back to image space using the network in the generative direction. The result is a set of images that interpolate realistically between the two real ones.

![c16-fig-0013.jpg](./images/c16-fig-0013.jpg)

_Figure 16.13 Interpolation using GLOW model. The left and right images are real people. The intermediate images were computed by projecting the real images to the latent space, interpolating, and then projecting the interpolated points back to image space. Adapted from Kingma & Dhariwal (2018)._

### 16.5.3 Approximating other density models

Normalizing flows can also learn to generate samples that approximate an existing density which is easy to evaluate but difficult to sample from. In this context, we denote the normalizing flow *Pr*(**x**|<strong>*ϕ*</strong>) as the *student* and the target density *q*(**x**) as the *teacher*.

To make progress, we generate samples **x**<em><sub>i</sub></em> = f\[**z**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] from the student. Since we generated these samples ourselves, we know their corresponding latent variables **z**<em><sub>i</sub></em>, and we can calculate their likelihood in the student model without inversion. Thus, we can use a model like a masked-autoregressive flow where inversion is slow. We define a loss function based on the reverse KL divergence that encourages the student and teacher likelihood to be identical and use this to train the student model (figure 16.14):

![c16-fig-5037.jpg](./images/c16-fig-5037.jpg)

(16.25)

---

Problem 16.11

---

![c16-fig-0014.jpg](./images/c16-fig-0014.jpg)

<em>Figure 16.14 Approximating density models. a) Training data. b) Usually, we modify the flow model parameters to minimize the KL divergence from the training data to the flow model. This is equivalent to maximum likelihood fitting (section 5.7). c) Alternatively, we can modify the flow parameters <strong>*ϕ*</strong> to minimize the KL divergence from the flow samples <em>x<sub>i</sub></em> = f\[<em>z<sub>i</sub></em>, <strong>*ϕ*</strong>\] to d) a target density.</em>

This approach contrasts with the typical use of normalizing flows to build a probability model *Pr*(**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>) of data that came from an unknown distribution with samples **x***i* using maximum likelihood, which relies on the cross-entropy term from the forward KL divergence (section 5.7):

![c16-fig-5038.jpg](./images/c16-fig-5038.jpg)

(16.26)

Normalizing flows can model the posterior in VAEs using this trick (see chapter 17).

## 16.6 Summary

Normalizing flows transform a base distribution (usually a normal distribution) to create a new density. They have the advantage that they can both evaluate the likelihood of samples exactly and generate new samples. However, they have the architectural constraint that each layer must be invertible; we need the forward transformation to generate samples and the backward transformation to evaluate the likelihoods.

It's also important that the Jacobian can be estimated efficiently to evaluate the likelihood; this must be done repeatedly to learn the density. However, invertible layers are still useful in their own right even when the Jacobian cannot be estimated efficiently; they reduce the memory requirements of training a *K*-layer network from 𝒪\[*K*\] to 𝒪\[1\].

This chapter reviewed invertible network layers or flows. We considered linear flows and elementwise flows, which are simple but insufficiently expressive. Then we described more complex flows, such as coupling, autoregressive, and residual flows. Finally, we showed how normalizing flows can be used to estimate likelihoods, generate and interpolate between images, and approximate other distributions.

## Notes

Normalizing flows were first introduced by Rezende & Mohamed (2015) but had intellectual antecedents in the work of Tabak & Vanden-Eijnden (2010), Tabak & Turner (2013), and Rippel & Adams (2013). Reviews of normalizing flows can be found in Kobyzev et al. (2020) and Papamakarios et al. (2021). Kobyzev et al. (2020) presented a quantitative comparison of many normalizing flow approaches. They concluded that the Flow++ model (a coupling flow with a novel elementwise transformation and other innovations) performed best at the time.

<strong>Invertible network layers:</strong> Invertible layers decrease the memory requirements of the back-propagation algorithm; the activations in the forward pass no longer need to be stored since they can be recomputed in the backward pass. In addition to the regular network layers and residual layers (Gomez et al., 2017; Jacobsen et al., 2018) discussed in this chapter, invertible layers have been developed for graph neural networks (Li et al., 2021a), recurrent neural networks (MacKay et al., 2018), masked convolutions (Song et al., 2019), U-Nets (Brügger et al., 2019; Etmann et al., 2020), and transformers (Mangalam et al., 2022).

<strong>Radial and planar flows:</strong> The original normalizing flows paper (Rezende & Mohamed, 2015) used planar flows (which contract or expand the distribution along certain dimensions) and radial flows (which expand or contract around a certain point). Inverses for these flows can't be computed easily, but they are useful for approximating distributions where sampling is slow or where the likelihood can only be evaluated up to an unknown scaling factor (figure 16.14).

<strong>Applications:</strong> Applications include image generation (Ho et al., 2019; Kingma & Dhariwal, 2018), noise modeling (Abdelhamed et al., 2019), video generation (Kumar et al., 2019b), audio generation (Esling et al., 2019; Kim et al., 2018; Prenger et al., 2019), graph generation (Madhawa et al., 2019), image classification (Kim et al., 2021; Mackowiak et al., 2021), image steganography (Lu et al., 2021), super-resolution (Yu et al., 2020; Wolf et al., 2021; Liang et al., 2021), style transfer (An et al., 2021), motion style transfer (Wen et al., 2021), 3D shape modeling (Paschalidou et al., 2021), compression (Zhang et al., 2021b), sRGB to RAW image conversion (Xing et al., 2021), denoising (Liu et al., 2021b), anomaly detection (Yu et al., 2021), image-to-image translation (Ardizzone et al., 2020), synthesizing cell microscopy images under different molecular interventions (Yang et al., 2021), and light transport simulation (Müller et al., 2019b). For applications using image data, noise must be added before learning since the inputs are quantized and hence discrete (see Theis et al., 2016).

Rezende & Mohamed (2015) used normalizing flows to model the posterior in VAEs. Abdal et al. (2021) used normalizing flows to model the distribution of attributes in the latent space of StyleGAN and then used these distributions to change specified attributes in real images. Wolf et al. (2021) use normalizing flows to learn the conditional image of a noisy input image given a clean one and hence simulate noisy data that can be used to train denoising or super-resolution models.

Normalizing flows have also found diverse uses in physics (Kanwar et al., 2020; Köhler et al., 2020; Noé et al., 2019; Wirnsberger et al., 2020; Wong et al., 2020), natural language processing (Tran et al., 2019; Ziegler & Rush, 2019; Zhou et al., 2019; He et al., 2018; Jin et al., 2019), and reinforcement learning (Schroecker et al., 2019; Haarnoja et al., 2018a; Mazoure et al., 2020; Ward et al., 2019; Touati et al., 2020).

<strong>Linear flows:</strong> Diagonal linear flows can represent normalization transformations like Batch-Norm (Dinh et al., 2016) and ActNorm (Kingma & Dhariwal, 2018). Tomczak & Welling (2016) investigated combining triangular matrices and using orthogonal transformations parameterized by the Householder transform. Kingma & Dhariwal (2018) proposed the LU parameterization described in section 16.5.2. Hoogeboom et al. (2019b) proposed using the QR decomposition instead, which does not require predetermined permutation matrices. Convolutions are linear transformations (figure 10.4) that are widely used in deep learning, but their inverse and determinant are not straightforward to compute. Kingma & Dhariwal (2018) used 1×1 convolutions, which is effectively a full linear transformation applied separately at each position. Zheng et al. (2017) introduced ConvFlow, which was restricted to 1D convolutions. Hoogeboom et al. (2019b) provided more general solutions for modeling 2D convolutions either by stacking together masked autoregressive convolutions or by operating in the Fourier domain.

<strong>Elementwise flows and coupling functions:</strong> Elementwise flows transform each variable independently using the same function (but with different parameters for each variable). The same flows can be used to form the coupling functions in coupling and autoregressive flows, in which case their parameters depend on the preceding variables. To be invertible, these functions must be monotone.

An additive coupling function (Dinh et al., 2015) just adds an offset to the variable. Affine coupling functions scale the variable and add an offset and were used by Dinh et al. (2015), Dinh et al. (2016), Kingma & Dhariwal (2018), Kingma et al. (2016), and Papamakarios et al. (2017). Ziegler & Rush (2019) propose the nonlinear squared flow, which is an invertible ratio of polynomials with five parameters. Continuous mixture CDFs (Ho et al., 2019) apply a monotone transformation based on the cumulative density function (CDF) of a mixture of K logistics, post-composed by an inverse logistic sigmoid, scaled, and offset.

The piecewise linear coupling function (figure 16.5) was developed by Müller et al. (2019b). Since then, systems based on cubic splines (Durkan et al., 2019a) and rational quadratic splines (Durkan et al., 2019b) have been proposed. Huang et al. (2018a) introduced neural autoregressive flows, in which the function is represented by a neural network that produces a monotonic function. A sufficient condition is that the weights are all positive and the activation functions are monotone. It is hard to train a network with the constraint that the weights are positive, so this led to unconstrained monotone neural networks (Wehenkel & Louppe, 2019), which model strictly positive functions and then integrate them numerically to get a monotone function. Jaini et al. (2019) construct positive functions that can be integrated in closed form based on a classic result that all positive single-variable polynomials are the sum of squares of polynomials. Finally, Dinh et al. (2019) investigated piecewise monotonic coupling functions.

<strong>Coupling flows:</strong> Dinh et al. (2015) introduced coupling flows in which the dimensions were split in half (figure 16.6). Dinh et al. (2016) introduced *RealNVP*, which partitioned the image input by taking alternating pixels or blocks of channels. Das et al. (2019) proposed selecting features for the propagated part based on the magnitude of the derivatives. Dinh et al. (2016) interpreted multi-scale flows (in which dimensions are gradually introduced) as coupling flows in which the parameters <strong>*ϕ*</strong> have no dependence on the other half of the data. Kruse et al. (2021) introduce a hierarchical formulation of coupling flows in which each partition is recursively divided into two. GLOW (figures 16.12–16.13) was designed by Kingma & Dhariwal (2018) and uses coupling flows, as do NICE (Dinh et al., 2015), RealNVP (Dinh et al., 2016), FloWaveNet (Kim et al., 2018), WaveGlOW (Prenger et al., 2019), and Flow++ (Ho et al., 2019).

<strong>Autoregressive flows:</strong> Kingma et al. (2016) used autoregressive models for normalizing flows. Germain et al. (2015) developed a general method for masking previous variables. This was exploited by Papamakarios et al. (2017) to compute all of the outputs in the forward direction simultaneously in masked autoregressive flows. Kingma et al. (2016) introduced the inverse autoregressive flow. Parallel WaveNet (Van den Oord et al., 2018) distilled WaveNet (Van den Oord et al., 2016a), which is a different type of generative model for audio, into an inverse autoregressive flow so that sampling would be fast (see figure 16.14c–d).

<strong>Residual flows:</strong> Residual flows are based on residual networks (He et al., 2016a). RevNets (Gomez et al., 2017) and iRevNets (Jacobsen et al., 2018) divide the input into two sections (figure 16.8), each of which passes through a residual network. These networks are invertible, but the determinant of the Jacobian cannot be computed easily. The residual connection can be interpreted as the discretization of an ordinary differential equation, and this perspective led to different invertible architectures (Chang et al., 2018, 2019a). However, the Jacobian of these networks could still not be computed efficiently. Behrmann et al. (2019) noted that the network can be inverted using fixed point iterations if its Lipschitz constant is less than one. This led to iResNet, in which the log determinant of the Jacobian can be estimated using Hutchinson's trace estimator (Hutchinson, 1989). Chen et al. (2019) removed the bias induced by the truncation of the power series in equation 16.22 by using the Russian Roulette estimator.

<strong>Infinitesimal flows:</strong> If residual networks can be viewed as a discretization of an ordinary differential equation (ODE), then the next logical step is to represent the change in the variables directly by an ODE. The neural ODE was explored by Chen et al. (2018e) and exploits standard methods for forward and backward propagation in ODEs. The Jacobian is no longer required to compute the likelihood; this is represented by a different ODE in which the change in log probability is related to the trace of the derivative of the forward propagation. Grathwohl et al. (2019) used the Hutchinson estimator to estimate the trace and simplified this further. Finlay et al. (2020) added regularization terms to the loss function that make training easier, and Dupont et al. (2019) augmented the representation to allow the neural ODE to represent a broader class of diffeomorphisms. Tzen & Raginsky (2019) and Peluchetti & Favaro (2020) replaced the ODEs with stochastic differential equations.

<strong>Universality:</strong> The universality property refers to the ability of a normalizing flow to model any probability distribution arbitrarily well. Some flows (e.g., planar, elementwise) do not have this property. Autoregressive flows can be shown to have the universality property when the coupling function is a neural monotone network (Huang et al., 2018a), based on monotone polynomials (Jaini et al., 2020) or based on splines (Kobyzev et al., 2020). For dimension *D*, a series of *D* coupling flows can form an autoregressive flow. To understand why, note that the partitioning into two parts **h**<sub>1</sub> and **h**<sub>2</sub> means that at any given layer **h**<sub>2</sub> depends only on the previous variables (figure 16.6). Hence, if we increase the size of **h**<sub>1</sub> by one at every layer, we can reproduce an autoregressive flow, and the result is universal. It is not known whether coupling flows can be universal with fewer than *D* layers. However, they work well in practice (e.g., GLOW) without the need for this induced autoregressive structure.

<strong>Other work:</strong> Active areas of research in normalizing flows include the investigation of *discrete flows* (Hoogeboom et al., 2019a; Tran et al., 2019), normalizing flows on non-Euclidean manifolds (Gemici et al., 2016; Wang & Wang, 2019), and *equivariant flows* (Köhler et al., 2020; Rezende et al., 2019) which aim to create densities that are invariant to families of transformations.

## Problems

**Problem 16.1** Consider transforming a uniform base density defined on *z* ∈ \[0, 1\] using the function *x* = f\[*z*\] = *z*<sup>2</sup>. Find an expression for the transformed distribution *Pr*(*x*).

**Problem 16.2\*** Consider transforming a standard normal distribution:

![c16-fig-5039.jpg](./images/c16-fig-5039.jpg)

(16.27)

with the function:

![c16-fig-5040.jpg](./images/c16-fig-5040.jpg)

(16.28)

Find an expression for the transformed distribution *Pr*(*x*).

**Problem 16.3\*** Write expressions for the Jacobian of the inverse mapping **z** = **f**<em><sup>−</sup></em><sup>1</sup>\[**x**, <strong>*ϕ*</strong>\] and the absolute determinant of that Jacobian in forms similar to equations 16.6 and 16.7.

**Problem 16.4** Compute the inverse and the determinant of the following matrices by hand:

![c16-fig-5041.jpg](./images/c16-fig-5041.jpg)

(16.29)

**Problem 16.5** Consider a random variable **z** with mean <strong>*μ*</strong> and covariance **Σ** that is transformed as **x** = **Az** + **b**. Show that the expected value of **x** is <strong>A*μ*</strong> + **b** and that the covariance of **x** is **AΣA**<em><sup>T</sup></em>.

**Problem 16.6\*** Prove that if **x** = **f**\[**z**\] = **Az** + **b** and *Pr*(**z**) = Norm<strong><sub>z</sub></strong>\[<strong>*μ*</strong>, **Σ**\], then *Pr*(**x**) =Norm<strong><sub>x</sub></strong>\[<strong>A*μ*</strong> + **b**, **AΣA**<em><sup>T</sup></em>\] using the relation:

![c16-fig-5042.jpg](./images/c16-fig-5042.jpg)

(16.30)

**Problem 16.7** The Leaky ReLU is defined as:

![c16-fig-5043.jpg](./images/c16-fig-5043.jpg)

(16.31)

Write an expression for the inverse of the leaky ReLU. Write an expression for the inverse absolute determinant of the Jacobian |∂**f**\[**z**\]/∂**z**|<em><sup>−</sup></em><sup>1</sup> for an elementwise transformation **x** = **f**\[*z*\] of the multivariate variable **z** where:

![c16-fig-5044.jpg](./images/c16-fig-5044.jpg)

(16.32)

**Problem 16.8** Consider applying the piecewise linear function f\[*h*, <strong>*ϕ*</strong>\] defined in equation 16.12 for the domain *h′* ∈ \[0, 1\] elementwise to an input **h** = \[*h*<sub>1</sub>, *h*<sub>2</sub>, …, <em>h<sub>D</sub></em>\]<em><sup>T</sup></em> so that **f**\[**h**\] = \[f\[*h*<sub>1</sub>, <strong>*ϕ*</strong>\], f\[*h*<sub>2</sub>, <strong>*ϕ*</strong>\], …, f\[<em>h<sub>D</sub></em>, <strong>*ϕ*</strong>\]\]. What is the Jacobian ∂f\[**h**\]/∂**h**? What is the determinant of the Jacobian?

**Problem 16.9\*** Consider constructing an element-wise flow based on a conical combination of square root functions in equally spaced bins:

![c16-fig-5045.jpg](./images/c16-fig-5045.jpg)

(16.33)

where *b* = ⌊*Kh*⌋ is the bin that *h* falls into, and the parameters <strong>*ϕ*</strong><em><sub>k</sub></em> are positive, and sum to one. Consider the case where *K* = 5 and *ϕ*<sub>1</sub> = 0.1, *ϕ*<sub>2</sub> = 0.2<em>, ϕ</em><sub>3</sub> = 0.5<em>, ϕ</em><sub>4</sub> = 0.1, *ϕ*<sub>5</sub> = 0.1. Draw the function f\[*h*, <strong>*ϕ*</strong>\]. Draw the inverse function f<em><sup>−</sup></em><sup>1</sup>\[*h*′, <strong>*ϕ*</strong>\].

**Problem 16.10** Draw the structure of the Jacobian (indicating which elements are zero) for the forward mapping of the residual flow in figure 16.8 for the cases where **f**<sub>1</sub>\[•, <strong>*ϕ*</strong><sub>1</sub>\] and **f**<sub>2</sub>\[•, <strong>*ϕ*</strong><sub>2</sub>\] are (i) a fully connected neural network, (ii) an elementwise flow.

**Problem 16.11\*** Write out the expression for the KL divergence in equation 16.25. Why does it not matter if we can only evaluate the probability *q*(**x**) up to a scaling factor *κ*? Does the network have to be invertible to minimize this loss function? Explain your reasoning.

## Endnotes

> **1.** This is nothing to do with the transformer layers discussed in chapter 12.

> **2.** The lower bound on the likelihood for diffusion models can actually exceed the exact computation in normalizing flows, but data generation is much slower (see chapter 18).
