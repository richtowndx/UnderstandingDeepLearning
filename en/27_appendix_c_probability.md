# Appendix C Probability

Probability is critical to deep learning. In supervised learning, deep networks implicitly rely on a probabilistic formulation of the loss function. In unsupervised learning, generative models aim to produce samples that are drawn from the same probability distribution as the training data. Reinforcement learning occurs within Markov decision processes, and these are defined in terms of probability distributions. This appendix provides a primer for probability as used in machine learning.

## C.1 Random variables and probability distributions

*A random variable x* denotes a quantity that is uncertain. It may be *discrete* (take only certain values, for example integers) or *continuous* (take any value on a continuum, for example real numbers). If we observe several instances of a random variable *x*, it will take different values, and the relative propensity to take different values is described by a *probability distribution Pr*(*x*).

For a discrete variable, this distribution associates a *probability Pr*(*x* = *k*) ∈ \[0, 1\] with each potential outcome *k*, and the sum of these probabilities is one. For a continuous variable, there is a non-negative *probability density Pr*(*x* = *a*) ≥ 0 associated with each value *a* in the domain of *x*, and the integral of this probability density function (PDF) over this domain must be one. This density can be greater than one for any point *a*. From here on, we assume that the random variables are continuous. The ideas are exactly the same for discrete distributions but with sums replacing integrals.

### C.1.1 Joint probability

Consider the case where we have two random variables *x* and *y*. The *joint distribution Pr*(*x*, *y*) tells us about the propensity that *x* and *y* take particular combinations of values (figure C.1a). Now there is a non-negative probability density *Pr*(*x* = *a*, *y* = *b*) associated with each pair of values *x* = *a* and *y* = *b* and this must satisfy:

![b3-fig-5001.jpg](./images/b3-fig-5001.jpg)

(C.1)

![b3-fig-0001.jpg](./images/b3-fig-0001.jpg)

<em>Figure C.1 Joint and marginal distributions. a) The joint distribution *Pr*(*x*, *y*) captures the propensity of variables *x* and *y* to take different combinations of values. Here, the probability density is represented by the color map, so brighter positions are more probable. For example, the combination *x* = 6<em>, y</em> = 6 is much less likely to be observed than the combination *x* = 5, *y* = 0. b) The marginal distribution *Pr*(*x*) of variable *x* can be recovered by integrating over *y*. c) The marginal distribution *Pr*(*y*) of variable *y* can be recovered by integrating over *x*.</em>

This idea extends to more than two variables, so the joint density of *x*, *y*, and *z* is written as *Pr*(*x*, *y*, *z*). Sometimes, we store multiple random variables in a vector **x**, and we write their joint density as *Pr*(**x**). Extending this, we can write the joint density of all of the variables in two vectors **x** and **y** as *Pr*(**x**, **y**).

### C.1.2 Marginalization

If we know the joint distribution *Pr*(*x*, *y*) over two variables, we can recover the *marginal* distributions *Pr*(*x*) and *Pr*(*y*) by integrating over the other variable (figure C.1b-c):

![b3-fig-5002.jpg](./images/b3-fig-5002.jpg)

(C.2)

This process is called *marginalization* and has the interpretation that we are computing the distribution of one variable *regardless* of the value the other one took. The idea of marginalization extends to higher dimensions, so if we have a joint distribution *Pr*(*x*, *y*, *z*), we can recover the joint distribution *Pr*(*x*, *z*) by integrating over *y*.

### C.1.3 Conditional probability and likelihood

The *conditional probability Pr*(*x*|*y*) is the probability of variable *x* taking a certain value, assuming we know the value of *y*. The vertical line is read as the English word “given,” so *Pr*(*x*|*y*) is the probability of *x* given *y*. The conditional probability *Pr*(*x*|*y*) can be found by taking a slice through the joint distribution *Pr*(*x, y*) for a fixed *y*. This slice is then divided by the probability of that value *y* occurring (the total area under the slice) so that the conditional distribution sums to one (figure C.2):

![b3-fig-5003.jpg](./images/b3-fig-5003.jpg)

(C.3)

![b3-fig-0002.jpg](./images/b3-fig-0002.jpg)

<em>Figure C.2 Conditional distributions. a) Joint distribution *Pr*(*x*, *y*) of variables *x* and *y*. b) The conditional probability *Pr*(*x|y* = 3.0) of variable *x*, given that *y* takes the value 3.0, is found by taking the horizontal “slice” *Pr*(*x*, *y* = 3.0) of the joint probability (top cyan line in panel a), and dividing this by the total area *Pr*(*y* = 3.0) in that slice so that it forms a valid probability distribution that integrates to one. c) The joint probability *Pr*(*x*, *y* = −1.0) is found similarly using the slice at *y* = −1.0.</em>

Similarly,

![b3-fig-5004.jpg](./images/b3-fig-5004.jpg)

(C.4)

When we consider the conditional probability *Pr*(*x*|*y*) as a function of *x*, it must sum to one. When we consider the same quantity *Pr*(*x*|*y*) as a function of *y*, it is termed the *likelihood* of *x* given *y* and does not have to sum to one.

### C.1.4 Bayes’ rule

From equations C.3 and C.4, we get two expressions for the joint probability *Pr*(*x*, *y*):

![b3-fig-5005.jpg](./images/b3-fig-5005.jpg)

(C.5)

which we can rearrange to get:

![b3-fig-5006.jpg](./images/b3-fig-5006.jpg)

(C.6)

This expression relates the conditional probability *Pr*(*x*|*y*) of *x* given *y* to the conditional probability *Pr*(*y*|*x*) of *y* given *x* and is known as *Bayes’ rule*.

Each term in this Bayes’ rule has a name. The term *Pr*(*y*|*x*) is the *likelihood* of *y* given *x*, and the term *Pr*(*x*) is the *prior probability* of *x*. The denominator *Pr*(*y*) is known as the *evidence*, and the left-hand side *Pr*(*x*|*y*) is termed the *posterior probability* of *x* given *y*. The equation maps from the prior *Pr*(*x*) (what we know about *x* before observing *y*) to the posterior *Pr*(*x*|*y*) (what we know about *x* after observing *y*).

### C.1.5 Independence

If the value of the random variable *y* tells us nothing about *x* and vice-versa, we say that *x* and *y* are *independent*, and we can write *Pr*(*x*|*y*) = *Pr*(*x*) and *Pr*(*y*|*x*) = *Pr*(*y*). It follows that all of the conditional distributions *Pr*(*y*|*x* = •) are identical, as are the conditional distributions *Pr*(*x*|*y* = •).

Starting from the first expression for the joint probability in equation C.5, we see that the joint distribution becomes the product of the marginal distributions:

![b3-fig-5007.jpg](./images/b3-fig-5007.jpg)

(C.7)

when the variables are independent (figure C.3).

![b3-fig-0003.jpg](./images/b3-fig-0003.jpg)

<em>Figure C.3 Independence. a) When two variables *x* and *y* are independent, the joint distribution factors into the product of marginal distributions, so *Pr*(*x*, *y*) = *Pr*(*x*)*Pr*(*y*). Independence implies that knowing the value of one variable tells us nothing about the other. b–c) Accordingly, all of the conditional distributions *Pr*(*x*|*y* = •) are the same and are equal to the marginal distribution *Pr*(*x*).</em>

## C.2 Expectation

Consider a function f\[*x*\] and a probability distribution *Pr*(*x*) defined over *x*. The *expected value* of a function f\[•\] of a random variable *x* with respect to the probability distribution *Pr*(*x*) is defined as:

![b3-fig-5008.jpg](./images/b3-fig-5008.jpg)

(C.8)

As the name suggests, this is the expected or average value of f\[*x*\] after taking into account the probability of seeing different values of *x*. This idea generalizes to functions **f**\[•, •\] of more than one random variable:

![b3-fig-5009.jpg](./images/b3-fig-5009.jpg)

(C.9)

An expectation is always taken with respect to a distribution over one or more variables. However, we don't usually make this explicit when the choice of distribution is obvious and write 𝔼\[f\[*x*\]\] instead of 𝔼<em><sub>x</sub></em>\[f\[*x*\]\].

If we drew a large number *I* of samples ![b3-fig-5010.jpg](./images/b3-fig-5010.jpg) from *Pr*(*x*), calculated f\[<em>x<sub>i</sub></em>\] for each sample and took the average of these values, the result would approximate the expectation 𝔼\[f\[*x*\]\] of the function:

![b3-fig-5011.jpg](./images/b3-fig-5011.jpg)

(C.10)

### C.2.1 Rules for manipulating expectations

There are four rules for manipulating expectations:

![b3-fig-5012.jpg](./images/b3-fig-5012.jpg)

(C.11)

where *k* is an arbitrary constant. These are proven below for the continuous case.

<strong>Rule 1:</strong> The expectation 𝔼\[*k*\] of a constant value *k* is just *k*.

![b3-fig-5013.jpg](./images/b3-fig-5013.jpg)

<strong>Rule 2:</strong> The expectation 𝔼\[*k* · f\[*x*\]\] of a constant *k* times a function of the variable *x* is *k* times the expectation 𝔼\[f\[*x*\]\] of the function:

![b3-fig-5014.jpg](./images/b3-fig-5014.jpg)

<strong>Rule 3:</strong> The expectation of a sum 𝔼\[f\[*x*\] + g\[*x*\]\] of terms is the sum 𝔼\[f\[*x*\]\] + 𝔼\[g\[*x*\]\] of the expectations:

![b3-fig-5015.jpg](./images/b3-fig-5015.jpg)

<strong>Rule 4:</strong> The expectation of a product 𝔼\[f\[*x*\] · g\[*y*\]\] of terms is the product 𝔼\[f\[*x*\]\] · 𝔼\[g\[*y*\]\] if *x* and *y* are independent.

![b3-fig-5016.jpg](./images/b3-fig-5016.jpg)

where we used the definition of independence (equation C.7) between the first two lines.

The four rules generalize to the multivariate case:

![b3-fig-5017.jpg](./images/b3-fig-5017.jpg)

(C.12)

where now **A** is a constant matrix and **f**\[**x**\] is a function of the vector **x** that returns a vector, and **g**\[**y**\] is a function of the vector **y** that also returns a vector.

### C.2.2 Mean, variance, and covariance

For some choices of function f\[•\], the expectation is given a special name. These quantities are often used to summarize the properties of complex distributions. For example, when f\[*x*\] = *x*, the resulting expectation 𝔼\[*x*\] is termed the *mean*, *μ*. It is a measure of the center of a distribution. Similarly, the expected squared deviation from the mean 𝔼\[(*x* − *μ*)<sup>2</sup>\] is termed the *variance*, *σ*<sup>2</sup>. This is a measure of the spread of the distribution. The *standard deviation σ* is the positive square root of the variance. It also measures the spread of the distribution but has the merit that it is expressed in the same units as the variable *x*.

As the name suggests, the *covariance* 𝔼\[(*x* − <em>μ<sub>x</sub></em>)(*y* − <em>μ<sub>y</sub></em>)\] of two variables *x* and *y* measures the degree to which they co-vary. Here <em>μ<sub>x</sub></em> and <em>μ<sub>y</sub></em> represent the mean of the variables *x* and *y*, respectively. The covariance will be large when the variance of both variables is large and when the value of *x* tends to increase when the value of *y* increases.

If two variables are independent, then their covariance is zero. However, a covariance of zero does not imply independence. For example, consider a distribution *Pr*(*x*, *y*) where the probability is uniformly distributed on a circle of radius one centered on the origin of the *x*, *y* plane. There is no tendency on average for *x* to increase when *y* increases or vice-versa. However, knowing the value of *x* = 0 tells us that *y* has an equal chance of taking the values ±1, so the variables cannot be independent.

The covariances of multiple random variables stored in a column vector **x** ∈ ℝ<em><sup>D</sup></em> can be represented by the *D* × *D covariance matrix* 𝔼\[(**x** − <strong>*μ*</strong><em><sub>x</sub></em>)(**x** − <strong>*μ*</strong><em><sub>x</sub></em>)<em><sup>T</sup></em>\], where the vector <strong>*μ*</strong><em><sub>x</sub></em> contains the means 𝔼\[**x**\]. The element at position (*i*, *j*) of this matrix represents the covariance between variables <em>x<sub>i</sub></em> and <em>x<sub>j</sub></em>.

### C.2.3 Variance identity

The rules of expectation (appendix C.2.1) can be used to prove the following identity that allows us to write the variance in a different form:

![b3-fig-5018.jpg](./images/b3-fig-5018.jpg)

(C.13)

<strong>Proof:</strong>

![b3-fig-5019.jpg](./images/b3-fig-5019.jpg)

(C.14)

where we have used rule 3 between lines 1 and 2, rules 1 and 2 between lines 2 and 3, and the definition *μ* = 𝔼\[*x*\] in the remaining two lines.

### C.2.4 Standardization

Setting the mean of a random variable to zero and the variance to one is known as *standardization*. This is achieved using the transformation:

![b3-fig-5020.jpg](./images/b3-fig-5020.jpg)

(C.15)

where *μ* is the mean of *x* and *σ* is the standard deviation.

<strong>Proof:</strong> The mean of the new distribution over *z* is given by:

![b3-fig-5021.jpg](./images/b3-fig-5021.jpg)

(C.16)

where again, we have used the four rules for manipulating expectations. The variance of the new distribution is given by:

![b3-fig-5022.jpg](./images/b3-fig-5022.jpg)

(C.17)

By a similar argument, we can take a standardized variable *z* with mean zero and unit variance and convert it to a variable *x* with mean *μ* and variance *σ*<sup>2</sup> using:

![b3-fig-5023.jpg](./images/b3-fig-5023.jpg)

(C.18)

In the multivariate case, we can standardize a variable **x** with mean <strong>*μ*</strong> and covariance matrix **Σ** using:

![b3-fig-5024.jpg](./images/b3-fig-5024.jpg)

(C.19)

The result will have a mean 𝔼\[**z**\] = **0** and an identity covariance matrix 𝔼\[(**z** − 𝔼\[**z**\])(**z** − 𝔼\[**z**\])<em><sup>T</sup></em>\] = **I**. To reverse this process, we use:

![b3-fig-5025.jpg](./images/b3-fig-5025.jpg)

(C.20)

## C.3 Normal probability distribution

Probability distributions used in this book include the Bernoulli distribution (figure 5.6), categorical distribution (figure 5.9), Poisson distribution (figure 5.15), von Mises distribution (figure 5.13), and mixture of Gaussians (figures 5.14 and 17.1). However, the most common distribution in machine learning is the normal or Gaussian distribution.

### C.3.1 Univariate normal distribution

A univariate normal distribution (figure 5.3) over scalar variable *x* has two parameters, the mean *μ* and the variance *σ*<sup>2</sup>, and is defined as:

![b3-fig-5026.jpg](./images/b3-fig-5026.jpg)

(C.21)

Unsurprisingly, the mean 𝔼\[*x*\] of a normally distributed variable is given by the mean parameter *μ* and the variance 𝔼\[(*x* − 𝔼\[*x*\])<sup>2</sup>\] by the variance parameter *σ*<sup>2</sup>. When the mean is zero and the variance is one, we refer to this as a *standard normal distribution*.

The shape of the normal distribution can be inferred from the following argument. The term −(*x* − *μ*)<sup>2</sup>/2*σ*<sup>2</sup> is a quadratic function that falls away from zero when *x* = *μ* at a rate that increases when *σ* becomes smaller. When we pass this through the exponential function (figure B.1), we get a bell-shaped curve, which has a value of one at *x* = *μ* and falls away to either side. Dividing by the constant ![b3-fig-5027.jpg](./images/b3-fig-5027.jpg) ensures that the function integrates to one and is a valid distribution. It follows from this argument that the mean *μ* control the position of the center of the bell curve, and the square root *σ* of the variance (the standard deviation) controls the width of the bell curve.

### C.3.2 Multivariate normal distribution

The multivariate normal distribution generalizes the normal distribution to describe the probability over a vector quantity **x** of length *D*. It is defined by a *D* × 1 *mean vector* <strong>*μ*</strong> and a symmetric positive definite *D* × *D covariance matrix* **Σ**:

![b3-fig-5028.jpg](./images/b3-fig-5028.jpg)

(C.22)

The interpretation is similar to the univariate case. The quadratic term −(**x** − <strong>*μ*</strong>)<em><sup>T</sup></em>**Σ**<em><sup>−</sup></em><sup>1</sup>(**x** − <strong>*μ*</strong>)/2 returns a scalar that decreases as **x** grows further from the mean <strong>*μ*</strong>, at a rate that depends on the matrix **Σ**. This is turned into a bell-curve shape by the exponential, and dividing by (2*π*)<em><sup>D/</sup></em><sup>2</sup>|Σ|<sup>1</sup><em><sup>/</sup></em><sup>2</sup> ensures that the distribution integrates to one.

The covariance matrix can take spherical, diagonal, and full forms:

![b3-fig-5029.jpg](./images/b3-fig-5029.jpg)

(C.23)

In two dimensions (figure C.4), spherical covariances produce circular iso-density contours, and diagonal covariances produce ellipsoidal iso-contours that are aligned with the coordinate axes. Full covariances produce general ellipsoidal iso-density contours. When the covariance is spherical or diagonal, the individual variables are independent:

![b3-fig-5030.jpg](./images/b3-fig-5030.jpg)

(C.24)

![b3-fig-0004.jpg](./images/b3-fig-0004.jpg)

_Figure C.4 Bivariate normal distribution. a–b) When the covariance matrix is a multiple of the diagonal matrix, the isocontours are circles, and we refer to this as spherical covariance. c–d) When the covariance is an arbitrary diagonal matrix, the isocontours are axis-aligned ellipses, and we refer to this as diagonal covariance e–f) When the covariance is an arbitrary symmetric positive definite matrix, the iso-contours are general ellipses, and we refer to this as full covariance._

### C.3.3 Product of two normal distributions

The product of two normal distributions is proportional to a third normal distribution according to the relation:

![b3-fig-5031.jpg](./images/b3-fig-5031.jpg)

This is easily proved by multiplying out the exponential terms and completing the square (see problem 18.5).

### C.3.4 Change of variable

When the mean of a multivariate normal in **x** is a linear function **Ay** + **b** of a second variable **y**, this is proportional to another normal distribution in **y**, where the mean is a linear function of **x**:

![b3-fig-5032.jpg](./images/b3-fig-5032.jpg)

(C.25)

At first sight, this relation is rather opaque, but figure C.5 shows the case for scalar *x* and *y*, which is easy to understand. As for the previous relation, this can be proved by expanding the quadratic product in the exponential term and completing the square to make this a distribution in **y**. (see problem 18.4).

![b3-fig-0005.jpg](./images/b3-fig-0005.jpg)

<em>Figure C.5 Change of variables. a) The conditional distribution *Pr*(*x*|*y*) is a normal distribution with constant variance and a mean that depends linearly on *y*. Cyan distribution shows one example for *y* = −0.2. b) This is proportional to the conditional probability *Pr*(*y*|*x*), which is a normal distribution with constant variance and a mean that depends linearly on *x*. Cyan distribution shows one example for *x* = −3.</em>

## C.4 Sampling

To sample from a univariate distribution *Pr*(*x*), we first compute the cumulative distribution F\[*x*\] (the integral of *Pr*(*x*)). Then we draw a sample *z\** from a uniform distribution over the range \[0, 1\] and evaluate this against the inverse of the cumulative distribution, so the sample *x\** is created as:

![b3-fig-5033.jpg](./images/b3-fig-5033.jpg)

(C.26)

### C.4.1 Sampling from normal distributions

The method above can be used to generate a sample *x\** from a univariate standard normal distribution. A sample from a normal distribution with mean *μ* and variance *σ*<sup>2</sup> can then be created using equation C.18. Similarly, a sample **x**\* from a D-dimensional multivariate standard distribution can be created by independently sampling *D* univariate standard normal variables. A sample from a multivariate normal distribution with mean <strong>*μ*</strong> and covariance **Σ** can be then created using equation C.20.

### C.4.2 Ancestral sampling

When the joint distribution can be factored into a series of conditional probabilities, we can generate samples using *ancestral sampling*. The basic idea is to generate a sample from the root variable(s) and then sample from the subsequent conditional distributions based on this instantiation. This process is known as *ancestral sampling* and is easiest to understand with an example. Consider a joint distribution over three variables, *x*, *y*, and *z*, where the distribution factors as:

![b3-fig-5034.jpg](./images/b3-fig-5034.jpg)

(C.27)

To sample from this joint distribution, we first draw a sample *x\** from *Pr*(*x*). Then we draw a sample *y\** from *Pr*(*y*|*x\**). Finally, we draw a sample *z\** from *Pr*(*z*|*y\**).

## C.5 Distances between probability distributions

Supervised learning can be framed in terms of minimizing the distance between the probability distribution implied by the model and the discrete probability distribution implied by the samples (section 5.7). Unsupervised learning can often be framed in terms of minimizing the distance between the probability distribution of real examples and the distribution of data from the model. In both cases, we need a measure of distance between two probability distributions. This section considers the properties of several different measures of distance between distributions (see also figure 15.8 for a discussion of the Wasserstein or earth mover's distance).

### C.5.1 Kullback-Leibler divergence

The most common measure of distance between probability distributions *p*(*x*) and *q*(*x*) is the *Kullback-Leibler* or KL divergence and is defined as:

![b3-fig-5035.jpg](./images/b3-fig-5035.jpg)

(C.28)

This distance is always greater than or equal to zero, which is easily demonstrated by noting that −log\[*y*\] ≥ 1 − *y* (figure C.6) so:

![b3-fig-5036.jpg](./images/b3-fig-5036.jpg)

(C.29)

![b3-fig-0006.jpg](./images/b3-fig-0006.jpg)

<em>Figure C.6 Lower bound on negative logarithm. The function 1 − *y* is always less than the function −log\[*y*\]. This relation is used to show that the Kullback-Leibler divergence is always greater than or equal to zero.</em>

The KL divergence is infinite if there are places where *q*(*x*) is zero but *p*(*x*) is non-zero. This can lead to problems when we are minimizing a function based on this distance.

### C.5.2 Jensen-Shannon divergence

The KL divergence is not symmetric (i.e., <em>D<sub>KL</sub></em>\[*p*(*x*)‖*q*(*x*)\] ≠ <em>D<sub>KL</sub></em>\[*q*(*x*)‖*p*(*x*)\]). The Jensen-Shannon divergence is a measure of distance that is symmetric by construction:

![b3-fig-5037.jpg](./images/b3-fig-5037.jpg)

(C.30)

It is the mean divergence of *p*(*x*) and *q*(*x*) to the average of the two distributions.

### C.5.3 Fréchet distance

The Fréchet distance <em>D<sub>FR</sub></em> between two distributions *p*(*x*) and *q*(*x*) is given by:

![b3-fig-5038.jpg](./images/b3-fig-5038.jpg)

(C.31)

and is a measure of the maximum distance between the cumulative probability curves.

### C.5.4 Distances between normal distributions

Often we want to compute the distance between two multivariate normal distributions with means <strong>*μ*</strong><sub>1</sub> and <strong>*μ*</strong><sub>2</sub> and covariances **Σ**<sub>1</sub> and **Σ**<sub>2</sub>. In this case, various measures of distance can be written in closed form.

The KL divergence can be computed as:

![b3-fig-5039.jpg](./images/b3-fig-5039.jpg)

(C.32)

where *tr*\[•\] is the trace of the matrix argument. The Frećhet and Wasserstein distances are both given by:

![b3-fig-5040.jpg](./images/b3-fig-5040.jpg)

(C.33)
