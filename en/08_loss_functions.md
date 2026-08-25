# Chapter 5 Loss functions

The last three chapters described linear regression, shallow neural networks, and deep neural networks. Each represents a family of functions that map input to output, where the particular member of the family is determined by the model parameters <strong>*ϕ*</strong>. When we train these models, we seek the parameters that produce the best possible mapping from input to output for the task we are considering. This chapter defines what is meant by the “best possible” mapping.

That definition requires a training dataset {**x**<em><sub>i</sub>,</em> **y**<em><sub>i</sub></em>} of input/output pairs. A *loss function* or *cost function L*\[<strong>*ϕ*</strong>\] returns a single number that describes the mismatch between the model predictions **f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] and their corresponding ground-truth outputs **y**<em><sub>i</sub></em>. During training, we seek parameter values <strong>*ϕ*</strong> that minimize the loss and hence map the training inputs to the outputs as closely as possible. We saw one example of a loss function in chapter 2; the least squares loss function is suitable for univariate regression problems for which the target is a real number *y* ∈ ℝ. It computes the sum of the squares of the deviations between the model predictions f\[**x**<em><sub>i</sub>,</em> <strong>*ϕ*</strong>\] and the true values <em>y<sub>i</sub></em>.

---

Appendix A

Number sets

---

This chapter provides a framework that both justifies the choice of the least squares criterion for real-valued outputs and allows us to build loss functions for other prediction types. We consider *binary classification*, where the prediction *y* ∈ {0, 1} is one of two categories, *multiclass classification*, where the prediction *y* ∈ {1, 2, …, *K*} is one of *K* categories, and more complex cases. In the following two chapters, we address model training, where the goal is to find the parameter values that minimize these loss functions.

## 5.1 Maximum likelihood

In this section, we develop a recipe for constructing loss functions. Consider a model **f**\[**x**, <strong>*ϕ*</strong>\] with parameters <strong>*ϕ*</strong> that computes an output from input **x**. Until now, we have implied that the model directly computes a prediction **y**. We now shift perspective and consider the model as computing a conditional probability distribution *Pr*(**y**∣**x**) over possible outputs **y** given input **x**. The loss encourages each training output **y**<em><sub>i</sub></em> to have a high probability under the distribution *Pr*(**y**<em><sub>i</sub></em>∣**x**<em><sub>i</sub></em>) computed from the corresponding input **x**<em><sub>i</sub></em> (figure 5.1).

Appendix C.1.3

Conditional probability

---

![c5-fig-0001.jpg](./images/c5-fig-0001.jpg)

<em>Figure 5.1 Predicting distributions over outputs. a) Regression task, where the goal is to predict a real-valued output *y* from the input *x* based on training data {<em>x<sub>i</sub></em>, <em>y<sub>i</sub></em>} (orange points). For each input value *x*, the machine learning model predicts a distribution *Pr*(*y*∣*x*) over the output *y* ∈ ℝ (cyan curves show distributions for *x* = 2.0 and *x* = 7.0). The loss function aims to maximize the probability of the observed training outputs <em>y<sub>i</sub></em> under the distribution predicted from the corresponding inputs <em>x<sub>i</sub></em>. b) To predict discrete classes *y* ∈{1, 2, 3, 4} in a classification task, we use a discrete probability distribution, so the model predicts a different histogram over the four possible values of <em>y<sub>i</sub></em> for each value of <em>x<sub>i</sub></em>. c) To predict counts *y* ∈ {0, 1, 2,…} and d) direction *y* ∈ (−*π, π*\], we use distributions defined over positive integers and circular domains, respectively.</em>

---

### 5.1.1 Computing a distribution over outputs

This raises the question of exactly how a model **f**\[**x**, <strong>*ϕ*</strong>\] can be adapted to compute a probability distribution. The solution is simple. First, we choose a parametric distribution *Pr*(**y**∣<strong>*θ*</strong>) defined on the output domain **y**. Then we use the network to compute one or more of the parameters <strong>*θ*</strong> of this distribution.

For example, suppose the prediction domain is the set of real numbers, so *y* ∈ ℝ. Here, we might choose the univariate normal distribution, which is defined on ℝ. This distribution is defined by the mean *μ* and variance *σ*<sup>2</sup>, so <strong>*θ*</strong> = {*μ, σ*<sup>2</sup>}. The machine learning model might predict the mean *μ*, and the variance *σ*<sup>2</sup> could be treated as an unknown constant.

### 5.1.2 Maximum likelihood criterion

The model now computes different distribution parameters <strong>*θ*</strong><em><sub>i</sub></em> = **f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] for each training input **x**<em><sub>i</sub></em>. Each observed training output **y**<em><sub>i</sub></em> should have high probability under its corresponding distribution *Pr*(**y**<em><sub>i</sub></em>∣<strong>*θ*</strong><em><sub>i</sub></em>). Hence, we choose the model parameters <strong>*ϕ*</strong> so that they maximize the combined probability across all *I* training examples:

![c5-fig-5001.jpg](./images/c5-fig-5001.jpg)

(5.1)

The combined probability term is the *likelihood* of the parameters, and hence equation 5.1 is known as the *maximum likelihood* criterion.<sup>1</sup>

Here we are implicitly making two assumptions. First, we assume that the data are identically distributed (the form of the probability distribution over the outputs **y**<em><sub>i</sub></em> is the same for each data point). Second, we assume that the conditional distributions *Pr*(**y**<em><sub>i</sub></em>∣**x**<em><sub>i</sub></em>) of the output given the input are independent, so the total likelihood of the training data decomposes as:

![c5-fig-5002.jpg](./images/c5-fig-5002.jpg)

(5.2)

---

Appendix C.1.5

Independence

---

In other words, we assume the data are *independent and identically distributed* (<em>i.i.d.</em>).

### 5.1.3 Maximizing log-likelihood

The maximum likelihood criterion (equation 5.1) is not very practical. Each term *Pr*(**y**<em><sub>i</sub></em>∣**f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\]) can be small, so the product of many of these terms can be tiny. It may be difficult to represent this quantity with finite precision arithmetic. Fortunately, we can equivalently maximize the logarithm of the likelihood:

![c5-fig-5003.jpg](./images/c5-fig-5003.jpg)

(5.3)

This *log-likelihood* criterion is equivalent because the logarithm is a monotonically increasing function: if *z > z′*, then log\[*z*\] > log\[*z′*\] and vice versa (figure 5.2). It follows that when we change the model parameters <strong>*ϕ*</strong> to improve the log-likelihood criterion, we also improve the original maximum likelihood criterion. It also follows that the overall maxima of the two criteria must be in the same place, so the best model parameters ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg) are the same in both cases. However, the log-likelihood criterion has the practical advantage of using a sum of terms, not a product, so representing it with finite precision isn't problematic.

![c5-fig-0002.jpg](./images/c5-fig-0002.jpg)

<em>Figure 5.2 The log transform. a) The log function is monotonically increasing. If *z > z′*, then log\[*z*\] > log\[*z′*\]. It follows that the maximum of any function g\[*z*\] will be at the same position as the maximum of log\[g\[*z*\]\]. b) A function g\[*z*\]. c) The logarithm of this function log\[g\[*z*\]\]. All positions on g\[*z*\] with a positive slope retain a positive slope after the log transform, and those with a negative slope retain a negative slope. The position of the maximum remains the same.</em>

### 5.1.4 Minimizing negative log-likelihood

Finally, we note that, by convention, model fitting problems are framed in terms of minimizing a loss. To convert the maximum log-likelihood criterion to a minimization problem, we multiply by minus one, which gives us the *negative log-likelihood criterion*:

![c5-fig-5005.jpg](./images/c5-fig-5005.jpg)

(5.4)

which is what forms the final loss function L\[<strong>*ϕ*</strong>\].

### 5.1.5 Inference

The network no longer directly predicts the outputs **y** but instead determines a probability distribution over **y**. When we perform inference, we often want a point estimate rather than a distribution, so we return the maximum of the distribution:

![c5-fig-5006.jpg](./images/c5-fig-5006.jpg)

(5.5)

It is usually possible to find an expression for this in terms of the distribution parameters <strong>*θ*</strong> predicted by the model. For example, in the univariate normal distribution, the maximum occurs at the mean *μ*.

## 5.2 Recipe for constructing loss functions

The recipe for constructing loss functions for training data {**x**<em><sub>i</sub></em>, **y**<em><sub>i</sub></em>} using the maximum likelihood approach is hence:

1. 1. Choose a suitable probability distribution *Pr* ( **y** ∣ <strong>*θ*</strong> ) defined over the domain of the predictions **y** with distribution parameters <strong>*θ*</strong> .
2. 2. Set the machine learning model **f** \[ **x** , <strong>*ϕ*</strong> \] to predict one or more of these parameters, so <strong>*θ*</strong> = **f** \[ **x** , <strong>*ϕ*</strong> \] and *Pr* ( **y** | <strong>*θ*</strong> ) = *Pr* ( **y** | **f** \[ **x** , <strong>*ϕ*</strong> \]) .
3. 3. To train the model, find the network parameters ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg) that minimize the negative log-likelihood loss function over the training dataset pairs { **x** <em><sub>i</sub></em> , **y** <em><sub>i</sub></em> }:
 ![c5-fig-5007.jpg](./images/c5-fig-5007.jpg) (5.6)
4. 4. To perform inference for a new test example **x** , return either the full distribution *Pr* ( **y** | **f** \[ **x** , ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg) \]) or the maximum of this distribution.

We devote most of the rest of this chapter to constructing loss functions for common prediction types using this recipe.

## 5.3 Example 1: univariate regression

We start by considering univariate regression models. Here the goal is to predict a single scalar output *y* ∈ ℝ from input **x** using a model f\[**x**, <strong>*ϕ*</strong>\] with parameters <strong>*ϕ*</strong>. Following the recipe, we choose a probability distribution over the output domain *y*. We select the univariate normal (figure 5.3), which is defined over *y* ∈ ℝ. This distribution has two parameters (mean *μ* and variance *σ*<sup>2</sup>) and has a probability density function:

![c5-fig-5008.jpg](./images/c5-fig-5008.jpg)

(5.7)

![c5-fig-0003.jpg](./images/c5-fig-0003.jpg)

<em>Figure 5.3 The univariate normal distribution (also known as the Gaussian distribution) is defined on the real line *z* ∈ ℝ and has parameters *μ* and *σ*<sup>2</sup>. The mean *μ* determines the position of the peak. The positive root of the variance *σ*<sup>2</sup> (the standard deviation) determines the width of the distribution. Since the total probability density sums to one, the peak becomes higher as the variance decreases and the distribution becomes narrower.</em>

Second, we set the machine learning model f\[**x**, <strong>*ϕ*</strong>\] to compute one or more of the parameters of this distribution. Here, we just compute the mean so *μ* = f\[**x**, <strong>*ϕ*</strong>\]:

![c5-fig-5009.jpg](./images/c5-fig-5009.jpg)

(5.8)

We aim to find the parameters <strong>*ϕ*</strong> that make the training data {x<em><sub>i</sub></em>, <em>y<sub>i</sub></em>} most probable under this distribution (figure 5.4). To accomplish this, we choose a loss function *L*\[<strong>*ϕ*</strong>\] based on the negative log-likelihood:

![c5-fig-5010.jpg](./images/c5-fig-5010.jpg)

(5.9)

![c5-fig-0004.jpg](./images/c5-fig-0004.jpg)

<em>Figure 5.4 Equivalence of least squares and maximum likelihood loss for the normal distribution. a) Consider the linear model from figure 2.2. The least squares criterion minimizes the sum of the squares of the deviations (dashed lines) between the model prediction f\[<em>x<sub>i</sub></em>, <strong>*ϕ*</strong>\] (green line) and the true output values <em>y<sub>i</sub></em> (orange points). Here the fit is good, so these deviations are small (e.g., for the two highlighted points). b) For these parameters, the fit is bad, and the squared deviations are large. c) The least squares criterion follows from the assumption that the model predicts the mean of a normal distribution over the outputs and that we maximize the probability. For the first case, the model fits well, so the probability *Pr*(<em>y<sub>i</sub></em>∣<em>x<sub>i</sub></em>) of the data (horizontal orange dashed lines) is large (and the negative log probability is small). d) For the second case, the model fits badly, so the probability is small and the negative log probability is large.</em>

When we train the model, we seek parameters ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg) that minimize this loss.

### 5.3.1 Least squares loss function

Now let's perform some algebraic manipulations on the loss function. We seek:

![c5-fig-5011.jpg](./images/c5-fig-5011.jpg)

(5.10)

where we have removed the first term between the second and third lines because it does not depend on <strong>*ϕ*</strong>. We have removed the denominator between the third and fourth lines, as this is just a constant scaling factor that does not affect the position of the minimum.

The result of these manipulations is the least squares loss function that we originally introduced when we discussed linear regression in chapter 2:

![c5-fig-5012.jpg](./images/c5-fig-5012.jpg)

(5.11)

We see that the least squares loss function follows naturally from the assumptions that the prediction errors are (i) independent and (ii) drawn from a normal distribution with mean *μ* = f\[x<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] (figure 5.4).

---

Notebook 5.1

Least squares loss

---

### 5.3.2 Inference

The network no longer directly predicts *y* but instead predicts the mean *μ* = f\[**x**<em>, ϕ</em>\] of the normal distribution over *y*. When we perform inference, we usually want a single “best” point estimate *ŷ*, so we take the maximum of the predicted distribution:

![c5-fig-5013.jpg](./images/c5-fig-5013.jpg)

(5.12)

For the univariate normal, the maximum position is determined by the mean parameter *μ* (figure 5.3). This is precisely what the model computed, so *ŷ* = f\[**x**, ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg)\].

### 5.3.3 Estimating variance

To formulate the least squares loss function, we assumed that the network predicted the mean of a normal distribution. The final expression in equation 5.11 (perhaps surprisingly) does not depend on the variance *σ*<sup>2</sup>. However, there is nothing to stop us from treating *σ*<sup>2</sup> as a parameter of the model and minimizing equation 5.9 with respect to both the model parameters <strong>*ϕ*</strong> and the distribution variance *σ*<sup>2</sup>:

![c5-fig-5014.jpg](./images/c5-fig-5014.jpg)

(5.13)

In inference, the model predicts the mean *μ* = f\[**x**, ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg)\] from the input, and we learned the variance ![c5-fig-5044.jpg](./images/c5-fig-5044.jpg) during the training process. The former is the best prediction. The latter tells us about the uncertainty of the prediction.

### 5.3.4 Heteroscedastic regression

The model above assumes that the variance of the data is constant everywhere. However, this might be unrealistic. When the uncertainty of the model varies as a function of the input data, we refer to this as *heteroscedastic* (as opposed to *homoscedastic*, where the uncertainty is constant).

A simple way to model this is to train a neural network **f**\[**x**, <strong>*ϕ*</strong>\] that computes both the mean and the variance. For example, consider a shallow network with two outputs. We denote the first output as f<sub>1</sub>\[**x**, <strong>*ϕ*</strong>\] and use this to predict the mean, and we denote the second output as f<sub>2</sub>\[**x**, <strong>*ϕ*</strong>\] and use it to predict the variance.

There is one complication; the variance must be positive, but we can't guarantee that the network will always produce a positive output. To ensure that the computed variance is positive, we pass the second network output through a function that maps an arbitrary value to a positive one. A suitable choice is the squaring function, giving:

![c5-fig-5015.jpg](./images/c5-fig-5015.jpg)

(5.14)

which results in the loss function:

![c5-fig-5016.jpg](./images/c5-fig-5016.jpg)

(5.15)

Homoscedastic and heteroscedastic models are compared in figure 5.5.

![c5-fig-0005.jpg](./images/c5-fig-0005.jpg)

<em>Figure 5.5 Homoscedastic vs. heteroscedastic regression. a) A shallow neural network for homoscedastic regression predicts just the mean *μ* of the output distribution from the input *x*. b) The result is that while the mean (blue line) is a piecewise linear function of the input *x*, the variance is constant everywhere (arrows and gray region show ±2 standard deviations). c) A shallow neural network for heteroscedastic regression also predicts the variance *σ*<sup>2</sup> (or, more precisely, computes its square root, which we then square). d) The standard deviation now also becomes a piecewise linear function of the input *x*.</em>

## 5.4 Example 2: binary classification

In *binary classification*, the goal is to assign the data **x** to one of two discrete classes *y* ∈ {0, 1}. In this context, we refer to *y* as a *label*. Examples of binary classification include (i) predicting whether a restaurant review is positive (*y* = 1) or negative (*y* = 0) from text data **x** and (ii) predicting whether a tumor is present (*y* = 1) or absent (*y* = 0) from an MRI scan **x**.

Once again, we follow the recipe from section 5.2 to construct the loss function. First, we choose a probability distribution over the output space *y* ∈ {0, 1}. A suitable choice is the Bernoulli distribution, which is defined on the domain {0, 1}. This has a single parameter *λ* ∈ \[0, 1\] that represents the probability that *y* takes the value one (figure 5.6):

![c5-fig-5017.jpg](./images/c5-fig-5017.jpg)

(5.16)

![c5-fig-0006.jpg](./images/c5-fig-0006.jpg)

<em>Figure 5.6 Bernoulli distribution. The Bernoulli distribution is defined on the domain *z* ∈ {0, 1} and has a single parameter *λ* that denotes the probability of observing *z* = 1. It follows that the probability of observing *z* = 0 is 1 − *λ*.</em>

which can equivalently be written as:

![c5-fig-5018.jpg](./images/c5-fig-5018.jpg)

(5.17)

Second, we set the machine learning model f\[**x**<em>, ϕ</em>\] to predict the single distribution parameter *λ*. However, *λ* can only take values in the range \[0, 1\], and we cannot guarantee that the network output will lie in this range. Consequently, we pass the network output through a function that maps the real numbers ℝ to \[0, 1\]. A suitable function is the *logistic sigmoid* (figure 5.7):

![c5-fig-5019.jpg](./images/c5-fig-5019.jpg)

(5.18)

---

Problem 5.1

---

![c5-fig-0007.jpg](./images/c5-fig-0007.jpg)

<em>Figure 5.7 Logistic sigmoid function. This function maps the real line *z* ∈ ℝ to numbers between zero and one, so sig\[*z*\] ∈ \[0, 1\]. An input of 0 is mapped to 0.5. Negative inputs are mapped to numbers below 0.5, and positive inputs to numbers above 0.5.</em>

Hence, we predict the distribution parameter as *λ* = sig\[f\[**x**, <strong>*ϕ*</strong>\]\]. The likelihood is now:

![c5-fig-5020.jpg](./images/c5-fig-5020.jpg)

(5.19)

This is depicted in figure 5.8 for a shallow neural network model. The loss function is the negative log-likelihood of the training set:

![c5-fig-5021.jpg](./images/c5-fig-5021.jpg)

(5.20)

![c5-fig-0008.jpg](./images/c5-fig-0008.jpg)

<em>Figure 5.8 Binary classification model. a) The network output is a piecewise linear function that can take arbitrary real values. b) This is transformed by the logistic sigmoid function, which compresses these values to the range \[0, 1\]. c) The transformed output predicts the probability *λ* that *y* = 1 (solid line). The probability that *y* = 0 is hence 1 − *λ* (dashed line). For any fixed *x* (vertical slice), we retrieve the two values of a Bernoulli distribution similar to that in figure 5.6. The loss function favors model parameters that produce large values of *λ* at positions <em>x<sub>i</sub></em> that are associated with positive examples <em>y<sub>i</sub></em> = 1 and small values of *λ* at positions associated with negative examples <em>y<sub>i</sub></em> = 0.</em>

For reasons to be explained in section 5.7, this is known as the *binary cross-entropy loss*.

---

Notebook 5.2

Binary cross-entropy loss

---

The transformed model output sig\[f\[**x**, <strong>*ϕ*</strong>\]\] predicts the parameter *λ* of the Bernoulli distribution. This represents the probability that *y* = 1, and it follows that 1 − *λ* represents the probability that *y* = 0. When we perform inference, we may want a point estimate of *y*, so we set *y* = 1 if <em>λ ></em> 0.5 and *y* = 0 otherwise.

---

Problem 5.2

---

## 5.5 Example 3: multiclass classification

The goal of *multiclass classification* is to assign an input data example **x** to one of <em>K ></em> 2 classes, so *y* ∈ {1, 2, …, *K*}. Real-world examples include (i) predicting which of *K* = 10 digits *y* is present in an image **x** of a handwritten number and (ii) predicting which of *K* possible words *y* follows an incomplete sentence **x**.

We once more follow the recipe from section 5.2. We first choose a distribution over the prediction space *y*. In this case, we have *y* ∈ {1, 2, …, *K*}, so we choose the *categorical distribution* (figure 5.9), which is defined on this domain. This has *K* parameters *λ*<sub>1</sub><em>, λ</em><sub>2</sub>, …, <em>λ<sub>K</sub></em>, which determine the probability of each category:

![c5-fig-5022.jpg](./images/c5-fig-5022.jpg)

(5.21)

![c5-fig-0009.jpg](./images/c5-fig-0009.jpg)

<em>Figure 5.9 Categorical distribution. The categorical distribution assigns probabilities to <em>K ></em> 2 categories, with associated probabilities *λ*<sub>1</sub><em>, λ</em><sub>2</sub>, …, <em>λ<sub>K</sub></em>. Here, there are five categories, so *K* = 5. To ensure that this is a valid probability distribution, each parameter <em>λ<sub>k</sub></em> must lie in the range \[0, 1\], and all *K* parameters must sum to one.</em>

The parameters are constrained to take values between zero and one, and they must collectively sum to one to ensure a valid probability distribution.

Then we use a network **f**\[**x**, <strong>*ϕ*</strong>\] with *K* outputs to compute these *K* parameters from the input **x**. Unfortunately, the network outputs will not necessarily obey the aforementioned constraints. Consequently, we pass the *K* outputs of the network through a function that ensures these constraints are respected. A suitable choice is the *softmax* function (figure 5.10). This takes an arbitrary vector of length *K* and returns a vector of the same length but where the elements are now in the range \[0, 1\] and sum to one. The <em>k<sup>th</sup></em> output of the softmax function is:

![c5-fig-5023.jpg](./images/c5-fig-5023.jpg)

(5.22)

![c5-fig-0010.jpg](./images/c5-fig-0010.jpg)

<em>Figure 5.10 Multiclass classification for *K* = 3 classes. a) The network has three piecewise linear outputs, which can take arbitrary values. b) After the softmax function, these outputs are constrained to be non-negative and sum to one. Hence, for a given input **x**, we compute valid parameters for the categorical distribution: any vertical slice of this plot produces three values sum to one and would form the heights of the bars in a categorical distribution similar to figure 5.9.</em>

where the exponential functions ensure positivity, and the sum in the denominator ensures that the *K* numbers sum to one.

---

Appendix B.1.3

Exponential function

---

The likelihood that input **x** has label *y* (figure 5.10) is hence:

![c5-fig-5024.jpg](./images/c5-fig-5024.jpg)

(5.23)

The loss function is the negative log-likelihood of the training data:

![c5-fig-5025.jpg](./images/c5-fig-5025.jpg)

(5.24)

where f<em><sub>k</sub></em>\[**x**, <strong>*ϕ*</strong>\] denotes the <em>k<sup>th</sup></em> output of the neural network. For reasons that will be explained in section 5.7, this is known as the *multiclass cross-entropy loss*.

The transformed model output represents a categorical distribution over possible classes *y* ∈ {1, 2, …, *K*}. For a point estimate, we take the most probable category *ŷ* = argmax<em><sub>k</sub></em>\[*Pr*(*y* = *k*|**f**\[**x**, ![c5-fig-5004.jpg](./images/c5-fig-5004.jpg)\])\]. This corresponds to whichever curve is highest for that value of **x** in figure 5.10.

---

Notebook 5.3

Multiclass cross-entropy loss

---

### 5.5.1 Predicting other data types

In this chapter, we have focused on regression and classification because these problems are widespread. However, to make different types of predictions, we simply choose an appropriate distribution over that domain and apply the recipe in section 5.2. Figure 5.11 enumerates a series of probability distributions and their prediction domains. Some of these are explored in the problems at the end of the chapter.

---

Problems 5.3–5.6

---

![c5-fig-0011.jpg](./images/c5-fig-0011.jpg)

_Figure 5.11 Distributions for loss functions for different prediction types._

## 5.6 Multiple outputs

Often, we wish to make more than one prediction with the same model, so the target output **y** is a vector. For example, we might want to predict a molecule's melting and boiling point (a multivariate regression problem, figure 1.2b) or the object class at every point in an image (a multivariate classification problem, figure 1.4a). While it is possible to define multivariate probability distributions and use a neural network to model their parameters as a function of the input, it is more usual to treat each prediction as *independent*.

Independence implies that we treat the probability *Pr*(**y**|**f**\[**x**<em><sub>i</sub></em>, *ϕ*\]) as a product of univariate terms for each element <em>y<sub>d</sub></em> ∈ **y**:

![c5-fig-5026.jpg](./images/c5-fig-5026.jpg)

(5.25)

where **f**<em><sub>d</sub></em>\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] is the <em>d<sup>th</sup></em> set of network outputs, which describe the parameters of the distribution over <em>y<sub>d</sub></em>. For example, to predict multiple continuous variables <em>y<sub>d</sub></em> ∈ ℝ, we use a normal distribution for each <em>y<sub>d</sub></em>, and the network outputs f<em><sub>d</sub></em>\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] predict the means of these distributions. To predict multiple discrete variables <em>y<sub>d</sub></em> ∈ {1, 2, …, *K*}, we use a categorical distribution for each <em>y<sub>d</sub></em>. Here, each set of network outputs **f**<em><sub>d</sub></em>\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] predicts the *K* values that contribute to the categorical distribution for <em>y<sub>d</sub></em>.

---

Appendix C.1.5

Independence

---

When we minimize the negative log probability, this product becomes a sum of terms:

![c5-fig-5027.jpg](./images/c5-fig-5027.jpg)

(5.26)

where <em>y<sub>id</sub></em> is the <em>d<sup>th</sup></em> output from the <em>i<sup>th</sup></em> training example.

To make two or more prediction types simultaneously, we similarly assume the errors in each are independent. For example, to predict wind direction and strength, we might choose the von Mises distribution (defined on circular domains) for the direction and the exponential distribution (defined on positive real numbers) for the strength. The independence assumption implies that the joint likelihood of the two predictions is the product of individual likelihoods. These terms will become additive when we compute the negative log-likelihood.

---

Problems 5.7–5.10

---

## 5.7 Cross-entropy loss

In this chapter, we developed loss functions that minimize negative log-likelihood. However, the term *cross-entropy* loss is also commonplace. In this section, we describe the cross-entropy loss and show that it is equivalent to using negative log-likelihood.

The cross-entropy loss is based on the idea of finding parameters <strong>*θ*</strong> that minimize the distance between the empirical distribution *q*(*y*) of the observed data *y* and a model distribution *Pr*(*y*|<strong>*θ*</strong>) (figure 5.12). The distance between two probability distributions *q*(*z*) and *p*(*z*) can be evaluated using the Kullback-Leibler (KL) divergence:

![c5-fig-5028.jpg](./images/c5-fig-5028.jpg)

(5.27)

---

Appendix C.5.1

KL Divergence

---

![c5-fig-0012.jpg](./images/c5-fig-0012.jpg)

<em>Figure 5.12 Cross-entropy method. a) Empirical distribution of training samples (arrows denote Dirac delta functions). b) Model distribution (a normal distribution with parameters <strong>*θ*</strong> = *μ, σ*<sup>2</sup>). In the cross-entropy approach, we minimize the distance (KL divergence) between these two distributions as a function of the model parameters <strong>*θ*</strong>.</em>

Now consider that we observe an empirical data distribution at points ![c5-fig-5029.jpg](./images/c5-fig-5029.jpg). We can describe this as a weighted sum of point masses:

![c5-fig-5030.jpg](./images/c5-fig-5030.jpg)

(5.28)

where *δ*\[•\] is the Dirac delta function. We want to minimize the KL divergence between the model distribution *Pr*(*y*|<strong>*θ*</strong>) and this empirical distribution:

![c5-fig-5031.jpg](./images/c5-fig-5031.jpg)

(5.29)

---

Appendix B.1.3

Dirac delta function

---

where the first term disappears, as it has no dependence on <strong>*θ*</strong>. The remaining second term is known as the <em>cross-entropy.</em> It can be interpreted as the amount of uncertainty that remains in one distribution after taking into account what we already know from the other. Now, we substitute in the definition of *q*(*y*) from equation 5.28:

![c5-fig-5032.jpg](./images/c5-fig-5032.jpg)

(5.30)

The product of the two terms in the first line corresponds to pointwise multiplying the point masses in figure 5.12a with the logarithm of the distribution in figure 5.12b. We are left with a finite set of weighted probability masses centered on the data points. In the last line, we have eliminated the constant scaling factor 1<em>/I</em>, as this does not affect the position of the minimum.

In machine learning, the distribution parameters <strong>*θ*</strong> are computed by the model **f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\], so we have:

![c5-fig-5033.jpg](./images/c5-fig-5033.jpg)

(5.31)

This is precisely the negative log-likelihood criterion from the recipe in section 5.2.

It follows that the negative log-likelihood criterion (from maximizing the data likelihood) and the cross-entropy criterion (from minimizing the distance between the model and empirical data distributions) are equivalent.

## 5.8 Summary

We previously considered neural networks as directly predicting outputs **y** from data **x**. In this chapter, we shifted perspective to think about neural networks as computing the parameters <strong>*θ*</strong> of probability distributions *Pr*(**y**∣<strong>*θ*</strong>) over the output space. This led to a principled approach to building loss functions. We selected model parameters <strong>*ϕ*</strong> that maximized the likelihood of the observed data under these distributions. We saw that this is equivalent to minimizing the negative log-likelihood.

The least squares criterion for regression is a natural consequence of this approach; it follows from the assumption that *y* is normally distributed and that we are predicting the mean. We also saw how the regression model could be (i) extended to estimate the uncertainty over the prediction and (ii) extended to make that uncertainty dependent on the input (the heteroscedastic model). We applied the same approach to both binary and multiclass classification and derived loss functions for each. We discussed how to tackle more complex data types and how to deal with multiple outputs. Finally, we argued that cross-entropy is an equivalent way to think about fitting models.

In previous chapters, we developed neural network models. In this chapter, we developed loss functions for deciding how well a model describes the training data for a given set of parameters. The next chapter considers model training, in which we aim to find the model parameters that minimize this loss.

## Notes

<strong>Losses based on the normal distribution:</strong> Nix & Weigend (1994) and Williams (1996) investigated heteroscedastic nonlinear regression in which both the mean and the variance of the output are functions of the input. In the context of unsupervised learning, Burda et al. (2016) use a loss function based on a multivariate normal distribution with diagonal covariance, and Dorta et al. (2018) use a loss function based on a normal distribution with full covariance.

<strong>Robust regression:</strong> Qi et al. (2020) investigate the properties of regression models that minimize mean absolute error rather than mean squared error. This loss function follows from assuming a Laplace distribution over the outputs and estimates the median output for a given input rather than the mean. Barron (2019) presents a loss function that parameterizes the degree of robustness. When interpreted in a probabilistic context, it yields a family of univariate probability distributions that includes the normal and Cauchy distributions as special cases.

<strong>Estimating quantiles:</strong> Sometimes, we may not want to estimate the mean or median in a regression task but may instead want to predict a quantile. For example, this is useful for risk models, where we want to know that the true value will be less than the predicted value 90% of the time. This is known as *quantile regression* (Koenker & Hallock, 2001). This could be done by fitting a heteroscedastic regression model and then estimating the quantile based on the predicted normal distribution. Alternatively, the quantiles can be estimated directly using *quantile loss* (also known as *pinball loss*). In practice, this minimizes the absolute deviations of the data from the model but weights the deviations in one direction more than the other. Recent work has investigated simultaneously predicting multiple quantiles to get an idea of the overall distribution shape (Rodrigues & Pereira, 2020).

<strong>Class imbalance and focal loss:</strong> Lin et al. (2017c) address data imbalance in classification problems. If the number of examples for some classes is much greater than for others, then the standard maximum likelihood loss does not work well; the model may concentrate on becoming more confident about well-classified examples from the dominant classes and classify less well-represented classes poorly. Lin et al. (2017c) introduce *focal loss*, which adds a single extra parameter that down-weights the effect of well-classified examples to improve performance.

<strong>Learning to rank:</strong> Cao et al. (2007), Xia et al. (2008), and Chen et al. (2009) all used the Plackett-Luce model in loss functions for learning to rank data. This is the *listwise* approach to learning to rank as the model ingests an entire list of objects to be ranked at once. Alternative approaches are the *pointwise* approach, in which the model ingests a single object, and the *pairwise* approach, where the model ingests pairs of objects. Chen et al. (2009) summarize different approaches for learning to rank.

<strong>Other data types:</strong> Fan et al. (2020) use a loss based on the beta distribution for predicting values between zero and one. Jacobs et al. (1991) and Bishop (1994) investigated *mixture density networks* for multimodal data. These model the output as a mixture of Gaussians (see figure 5.14) that is conditional on the input. Prokudin et al. (2018) used the von Mises distribution to predict direction (see figure 5.13). Fallah et al. (2009) constructed loss functions for prediction counts using the Poisson distribution (see figure 5.15). Ng et al. (2017) used loss functions based on the gamma distribution to predict duration.

![c5-fig-0013.jpg](./images/c5-fig-0013.jpg)

<em>Figure 5.13 The von Mises distribution is defined over the circular domain (−*π, π*\]. It has two parameters. The mean *μ* determines the position of the peak. The concentration <em>κ ></em> 0 acts like the inverse of the variance. Hence 1/![c5-fig-5034.jpg](./images/c5-fig-5034.jpg) is roughly equivalent to the standard deviation in a normal distribution.</em>

<strong>Non-probabilistic approaches:</strong> It is not strictly necessary to adopt the probabilistic approach discussed in this chapter, but this has become the default in recent years; any loss function that aims to reduce the distance between the model output and the training outputs will suffice, and distance can be defined in any way that seems sensible. There are several well-known non-probabilistic machine learning models for classification, including support vector machines (Vapnik, 1995; Cristianini & Shawe-Taylor, 2000), which use *hinge loss*, and AdaBoost (Freund & Schapire, 1997), which uses *exponential loss*.

## Problems

**Problem 5.1** Show that the logistic sigmoid function sig\[*z*\] maps *z* = −∞ to 0, *z* = 0 to 0.5 and *z* = ∞ to 1 where:

![c5-fig-5035.jpg](./images/c5-fig-5035.jpg)

(5.32)

**Problem 5.2** The loss *L* for binary classification for a single training pair {**x**<em>, y</em>} is:

![c5-fig-5036.jpg](./images/c5-fig-5036.jpg)

(5.33)

where sig\[•\] is defined in equation 5.32. Plot this loss as a function of the transformed network output sig\[f\[**x**, <strong>*ϕ*</strong>\]\] ∈ \[0, 1\] (i) when the training label *y* = 0 and (ii) when *y* = 1.

**Problem 5.3\*** Suppose we want to build a model that predicts the direction *y* in radians of the prevailing wind based on local measurements of barometric pressure **x**. A suitable distribution over circular domains is the von Mises distribution (figure 5.13):

![c5-fig-5037.jpg](./images/c5-fig-5037.jpg)

(5.34)

where *μ* is a measure of the mean direction and *κ* is a measure of the concentration (i.e., the inverse of the variance). The term Bessel<sub>0</sub>\[*κ*\] is a modified Bessel function of order 0.

Use the recipe from section 5.2 to develop a loss function for learning the parameter *μ* of a model f\[x, <strong>*ϕ*</strong>\] to predict the most likely wind direction. Your solution should treat the concentration *κ* as constant. How would you perform inference?

**Problem 5.4\*** Sometimes, the outputs *y* for input **x** are multimodal (figure 5.14a); there is more than one valid prediction for a given input. Here, we might use a weighted sum of normal components as the distribution over the output. This is known as a *mixture of Gaussians* model. For example, a mixture of two Gaussians has parameters <strong>*θ*</strong> = ![c5-fig-5038.jpg](./images/c5-fig-5038.jpg):

![c5-fig-5039.jpg](./images/c5-fig-5039.jpg)

(5.35)

where *λ* ∈ \[0, 1\] controls the relative weight of the two components, which have means *μ*<sub>1</sub><em>, μ</em><sub>2</sub> and variances ![c5-fig-5040.jpg](./images/c5-fig-5040.jpg), ![c5-fig-5041.jpg](./images/c5-fig-5041.jpg), respectively. This model can represent a distribution with two peaks (figure 5.14b) or a distribution with one peak but a more complex shape (figure 5.14c).

Use the recipe from section 5.2 to construct a loss function for training a model **f**\[<em>x,</em> <strong>*ϕ*</strong>\] that takes input *x*, has parameters <strong>*ϕ*</strong>, and predicts a mixture of two Gaussians. The loss should be based on *I* training data pairs {<em>x<sub>i</sub></em>, <em>y<sub>i</sub></em>}. What problems do you foresee when performing inference?

![c5-fig-0014.jpg](./images/c5-fig-0014.jpg)

<em>Figure 5.14 Multimodal data and mixture of Gaussians density. a) Example training data where, for intermediate values of the input *x*, the corresponding output *y* follows one of two paths. For example, at *x* = 0, the output *y* might be roughly −2 or +3 but is unlikely to be between these values. b) The mixture of Gaussians is a probability model suited to this kind of data. As the name suggests, the model is a weighted sum (solid cyan curve) of two or more normal distributions with different means and variances (here, two weighted distributions, dashed blue and orange curves). When the means are far apart, this forms a multimodal distribution. c) When the means are close, the mixture can model unimodal but non-normal densities.</em>

**Problem 5.5** Consider extending the model from problem 5.3 to predict the wind direction using a mixture of two von Mises distributions. Write an expression for the likelihood *Pr*(*y*∣<strong>*θ*</strong>) for this model. How many outputs will the network need to produce?

**Problem 5.6** Consider building a model to predict the number of pedestrians *y* ∈ {0, 1, 2,…} that will pass a given point in the city in the next minute, based on data **x** that contains information about the time of day, the longitude and latitude, and the type of neighborhood. A suitable distribution for modeling counts is the Poisson distribution (figure 5.15). This has a single parameter <em>λ ></em> 0 called the *rate* that represents the mean of the distribution. The distribution has probability density function:

![c5-fig-5042.jpg](./images/c5-fig-5042.jpg)

(5.36)

Design a loss function for this model assuming we have access to *I* training pairs {**x**<em><sub>i</sub></em>, <em>y<sub>i</sub></em>}.

![c5-fig-0015.jpg](./images/c5-fig-0015.jpg)

<em>Figure 5.15 Poisson distribution. This discrete distribution is defined over non-negative integers *z* ∈ {0, 1, 2, …} It has a single parameter *λ* ∈ ℝ<sup>+</sup>, which is known as the rate and is the mean of the distribution. a–c) Poisson distributions with rates of 1.4, 2.8, and 6.0, respectively.</em>

**Problem 5.7** Consider a multivariate regression problem where we predict ten outputs, so **y** ∈ ℝ<sup>10</sup>, and model each with an independent normal distribution where the means <em>μ<sub>d</sub></em> are predicted by the network, and variances *σ*<sup>2</sup> are constant. Write an expression for the likelihood *Pr*(**y**|**f**\[**x**, <strong>*ϕ*</strong>\]). Show that minimizing the negative log-likelihood of this model is still equivalent to minimizing a sum of squared terms if we don't estimate the variance *σ*<sup>2</sup>.

**Problem 5.8\*** Construct a loss function for for making multivariate predictions **y** based on independent normal distributions with different variances ![c5-fig-5043.jpg](./images/c5-fig-5043.jpg) for each dimension. Assume a heteroscedastic model so that both the means <em>μ<sub>d</sub></em> and variances ![c5-fig-5043.jpg](./images/c5-fig-5043.jpg) vary as a function of the data.

**Problem 5.9\*** Consider a multivariate regression problem in which we predict the height of a person in meters and their weight in kilos from data **x**. Here, the units take quite different ranges. What problems do you see this causing? Propose two solutions to these problems.

**Problem 5.10** Extend the model from problem 5.3 to predict both the wind direction and the wind speed and define the associated loss function.

## Endnotes

> **1.** A conditional probability *Pr*(*z|ψ*) can be considered in two ways. As a function of *z*, it is a probability distribution that sums to one. As a function of *ψ*, it is known as a *likelihood* and does not generally sum to one.
