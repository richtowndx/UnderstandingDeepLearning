# Chapter 2 Supervised learning

A *supervised learning model* defines a mapping from one or more inputs to one or more outputs. For example, the input might be the age and mileage of a secondhand Toyota Prius, and the output might be the estimated value of the car in dollars.

The model is just a mathematical equation; when the inputs are passed through this equation, it computes the output, and this is termed *inference*. The model equation also contains *parameters*. Different parameter values change the outcome of the computation; the model equation describes a family of possible relationships between inputs and outputs, and the parameters specify the particular relationship.

When we *train* or *learn* a model, we find parameters that describe the true relationship between inputs and outputs. A learning algorithm takes a training set of input/output pairs and manipulates the parameters until the inputs predict their corresponding outputs as closely as possible. If the model works well for these training pairs, then we hope it will make good predictions for new inputs where the true output is unknown.

The goal of this chapter is to expand on these ideas. First, we describe this framework more formally and introduce some notation. Then we work through a simple example in which we use a straight line to describe the relationship between input and output. This linear model is both familiar and easy to visualize, but nevertheless illustrates all the main ideas of supervised learning.

## 2.1 Supervised learning overview

In supervised learning, we aim to build a model that takes an input **x** and outputs a prediction **y**. For simplicity, we assume that both the input **x** and output **y** are vectors of a predetermined and fixed size and that the elements of each vector are always ordered in the same way; in the Prius example above, the input **x** would always contain the age of the car and then the mileage, in that order. This is termed *structured* or *tabular* data.

To make the prediction, we need a model **f**\[•\] that takes input **x** and returns **y**, so:

**y** = **f**\[**x**\].

(2.1)

When we compute the prediction **y** from the input **x**, we call this *inference*.

The model is just a mathematical equation with a fixed form. It represents a family of different relations between the input and the output. The model also contains *parameters* <strong>*ϕ*</strong>. The choice of parameters determines the particular relation between input and output, so we should really write:

**y** = **f**\[**x**, <strong>*ϕ*</strong>\].

(2.2)

When we talk about *learning* or *training* a model, we mean that we attempt to find parameters <strong>*ϕ*</strong> that make sensible output predictions from the input. We learn these parameters using a *training dataset* of *I* pairs of input and output examples {**x**<em><sub>i</sub></em>, **y**<em><sub>i</sub></em>}. We aim to select parameters that map each training input to its associated output as closely as possible. We quantify the degree of mismatch in this mapping with the *loss L*. This is a scalar value that summarizes how poorly the model predicts the training outputs from their corresponding inputs for parameters <strong>*ϕ*</strong>.

We can treat the loss as a function L\[<strong>*ϕ*</strong>\] of these parameters. When we train the model, we are seeking parameters ![c2-fig-5001.jpg](./images/c2-fig-5001.jpg) that minimize this *loss function*:<sup>1</sup>

![c2-fig-5002.jpg](./images/c2-fig-5002.jpg)

(2.3)

If the loss is small after this minimization, we have found model parameters that accurately predict the training outputs **y**<em><sub>i</sub></em> from the training inputs **x**<em><sub>i</sub></em>.

After training a model, we must now assess its performance; we run the model on separate *test data* to see how well it *generalizes* to examples that it didn't observe during training. If the performance is adequate, then we are ready to deploy the model.

## 2.2 Linear regression example

Let's now make these ideas concrete with a simple example. We consider a model *y* = f\[<em>x,</em> <strong>*ϕ*</strong>\] that predicts a single output *y* from a single input *x*. Then we develop a loss function, and finally, we discuss model training.

### 2.2.1 1D linear regression model

A *1D linear regression model* describes the relationship between input *x* and output *y* as a straight line:

![c2-fig-5005.jpg](./images/c2-fig-5005.jpg)

(2.4)

This model has two parameters <strong>*ϕ*</strong> = \[*ϕ*<sub>0</sub><em>, ϕ</em><sub>1</sub>\]<em><sup>T</sup></em>, where *ϕ*<sub>0</sub> is the y-intercept of the line and *ϕ*<sub>1</sub> is the slope. Different choices for the y-intercept and slope result in different relations between input and output (figure 2.1). Hence, equation 2.4 defines a family of possible input-output relations (all possible lines), and the choice of parameters determines the member of this family (the particular line).

![c2-fig-0001.jpg](./images/c2-fig-0001.jpg)

<em>Figure 2.1 Linear regression model. For a given choice of parameters <strong>*ϕ*</strong> = \[*ϕ*<sub>0</sub><em>, ϕ</em><sub>1</sub>\]<em><sup>T</sup>,</em> the model makes a prediction for the output (y-axis) based on the input (x-axis). Different choices for the y-intercept *ϕ*<sub>0</sub> and the slope *ϕ*<sub>1</sub> change these predictions (cyan, orange, and gray lines). The linear regression model (equation 2.4) defines a family of input/output relations (lines) and the parameters determine the member of the family (the particular line).</em>

### 2.2.2 Loss

For this model, the training dataset (figure 2.2a) consists of *I* input/output pairs {<em>x<sub>i</sub>, y<sub>i</sub></em>}. Figures 2.2b–d show three lines defined by three sets of parameters. The green line in figure 2.2d describes the data more accurately than the other two since it is much closer to the data points. However, we need a principled approach for deciding which parameters <strong>*ϕ*</strong> are better than others. To this end, we assign a numerical value to each choice of parameters that quantifies the degree of mismatch between the model and the data. We term this value the *loss*; a lower loss means a better fit.

![c2-fig-0002.jpg](./images/c2-fig-0002.jpg)

<em>Figure 2.2 Linear regression training data, model, and loss. a) The training data (orange points) consist of *I* = 12 input/output pairs {<em>x<sub>i</sub></em>, <em>y<sub>i</sub></em>}. b–d) Each panel shows the linear regression model with different parameters. Depending on the choice of y-intercept and slope parameters <strong>*ϕ*</strong> = \[*ϕ*<sub>0</sub><em>, ϕ</em><sub>1</sub>\]<em><sup>T</sup>,</em> the model errors (orange dashed lines) may be larger or smaller. The loss *L* is the sum of the squares of these errors. The parameters that define the lines in panels (b) and (c) have large losses *L* = 7.07 and *L* = 10.28, respectively because the models fit badly. The loss *L* = 0.20 in panel (d) is smaller because the model fits well; in fact, this has the smallest loss of all possible lines, so these are the optimal parameters.</em>

The mismatch is captured by the deviation between the model predictions f\[<em>x<sub>i</sub>,</em> <strong>*ϕ*</strong>\] (height of the line at <em>x<sub>i</sub></em>) and the ground truth outputs <em>y<sub>i</sub></em>. These deviations are depicted as orange dashed lines in figures 2.2b–d. We quantify the total mismatch, *training error*, or *loss* as the sum of the squares of these deviations for all *I* training pairs:

![c2-fig-5003.jpg](./images/c2-fig-5003.jpg)

(2.5)

Since the best parameters minimize this expression, we call this a *least-squares* loss. The squaring operation means that the direction of the deviation (i.e., whether the line is above or below the data) is unimportant. There are also theoretical reasons for this choice which we return to in chapter 5.

The loss *L* is a function of the parameters <strong>*ϕ*</strong>; it will be larger when the model fit is poor (figure 2.2b,c) and smaller when it is good (figure 2.2d). Considered in this light, we term L\[<strong>*ϕ*</strong>\] the *loss function* or *cost function*. The goal is to find the parameters ![c2-fig-5001.jpg](./images/c2-fig-5001.jpg) that minimize this quantity:

![c2-fig-5004.jpg](./images/c2-fig-5004.jpg)

(2.6)

---

Notebook 2.1

Supervised learning

---

There are only two parameters (the y-intercept *ϕ*<sub>0</sub> and slope *ϕ*<sub>1</sub>), so we can calculate the loss for every combination of values and visualize the loss function as a surface (figure 2.3). The “best” parameters are at the minimum of this surface.

---

Problems 2.1–2.2

---

![c2-fig-0003.jpg](./images/c2-fig-0003.jpg)

<em>Figure 2.3 Loss function for linear regression model with the dataset in figure 2.2a. a) Each combination of parameters <strong>*ϕ*</strong> = \[*ϕ*<sub>0</sub>, *ϕ*<sub>1</sub>\] has an associated loss. The resulting loss function L\[<strong>*ϕ*</strong>\] can be visualized as a surface. The three circles represent the three lines from figure 2.2b–d. b) The loss can also be visualized as a heatmap, where brighter regions represent larger losses; here we are looking straight down at the surface in (a) from above and gray ellipses represent isocontours. The best fitting line (figure 2.2d) has the parameters with the smallest loss (green circle).</em>

### 2.2.3 Training

The process of finding parameters that minimize the loss is termed *model fitting*, *training*, or *learning*. The basic method is to choose the initial parameters randomly and then improve them by “walking down” the loss function until we reach the bottom (figure 2.4). One way to do this is to measure the gradient of the surface at the current position and take a step in the direction that is most steeply downhill. Then we repeat this process until the gradient is flat and we can improve no further.<sup>2</sup>

![c2-fig-0004.jpg](./images/c2-fig-0004.jpg)

_Figure 2.4 Linear regression training. The goal is to find the y-intercept and slope parameters that correspond to the smallest loss. a) Iterative training algorithms initialize the parameters randomly and then improve them by “walking downhill” until no further improvement can be made. Here, we start at position 0 and move a certain distance downhill (perpendicular to the contours) to position 1. Then we re-calculate the downhill direction and move to position 2. Eventually, we reach the minimum of the function (position 4). b) Each position 0–4 from panel (a) corresponds to a different y-intercept and slope and so represents a different line. As the loss decreases, the lines fit the data more closely._

### 2.2.4 Testing

Having trained the model, we want to know how it will perform in the real world. We do this by computing the loss on a separate set of *test data*. The degree to which the prediction accuracy *generalizes* to the test data depends in part on how representative and complete the training data is. However, it also depends on how expressive the model is. A simple model like a line might not be able to capture the true relationship between input and output. This is known as *underfitting*. Conversely, a very expressive model may describe statistical peculiarities of the training data that are atypical and lead to unusual predictions. This is known as *overfitting*.

## 2.3 Summary

A supervised learning model is a function **y** = **f**\[**x**, <strong>*ϕ*</strong>\] that relates inputs **x** to outputs **y**. The particular relationship is determined by parameters <strong>*ϕ*</strong>. To train the model, we define a loss function L\[<strong>*ϕ*</strong>\] over a training dataset {**x**<em><sub>i</sub></em>, **y**<em><sub>i</sub></em>}. This quantifies the mismatch between the model predictions **f**\[**x**<em><sub>i</sub></em>, <strong>*ϕ*</strong>\] and observed outputs **y**<em><sub>i</sub></em> as a function of the parameters <strong>*ϕ*</strong>. Then we search for the parameters that minimize the loss. We evaluate the model on a different set of test data to see how well it generalizes to new inputs.

Chapters 3–9 expand on these ideas. First, we tackle the model itself; linear regression has the obvious drawback that it can only describe the relationship between the input and output as a straight line. Shallow neural networks (chapter 3) are only slightly more complex than linear regression but describe a much larger family of input/output relationships. Deep neural networks (chapter 4) are just as expressive but can describe complex functions with fewer parameters and work better in practice.

Chapter 5 investigates loss functions for different tasks and reveals the theoretical underpinnings of the least-squares loss. Chapters 6 and 7 discuss the training process. Chapter 8 discusses how to measure model performance. Chapter 9 considers *regularization* techniques, which aim to improve that performance.

## Notes

<strong>Loss functions vs. cost functions:</strong> In much of machine learning and in this book, the terms loss function and cost function are used interchangeably. However, more properly, a loss function is the individual term associated with a data point (i.e., each of the squared terms on the right-hand side of equation 2.5), and the cost function is the overall quantity that is minimized (i.e., the entire right-hand side of equation 2.5). A cost function can contain additional terms that are not associated with individual data points (see section 9.1). More generally, an *objective function* is any function that is to be maximized or minimized.

<strong>Generative vs. discriminative models:</strong> The models **y** = **f**\[**x**, <strong>*ϕ*</strong>\] in this chapter are *discriminative models*. These make an output prediction **y** from real-world measurements **x**. Another approach is to build a *generative model* **x** = **g**\[**y**, <strong>*ϕ*</strong>\], in which the real-world measurements **x** are computed as a function of the output **y**.

---

Problem 2.3

---

The generative approach has the disadvantage that it doesn't directly predict **y**. To perform inference, we must invert the generative equation as **y** = **g**<em><sup>−</sup></em><sup>1</sup>\[**x**, <strong>*ϕ*</strong>\], and this may be difficult. However, generative models have the advantage that we can build in prior knowledge about how the data were created. For example, if we wanted to predict the 3D position and orientation **y** of a car in an image **x**, then we could build knowledge about car shape, 3D geometry, and light transport into the function **x** = **g**\[**y**, <strong>*ϕ*</strong>\].

This seems like a good idea, but in fact, discriminative models dominate modern machine learning; the advantage gained from exploiting prior knowledge in generative models is usually trumped by learning very flexible discriminative models with large amounts of training data.

## Problems

**Problem 2.1** To walk “downhill” on the loss function (equation 2.5), we measure its gradient with respect to the parameters *ϕ*<sub>0</sub> and *ϕ*<sub>1</sub>. Calculate expressions for the slopes *∂L/∂ϕ*<sub>0</sub> and *∂L/∂ϕ*<sub>1</sub>.

**Problem 2.2** Show that we can find the minimum of the loss function in closed form by setting the expression for the derivatives from problem 2.1 to zero and solving for *ϕ*<sub>0</sub> and *ϕ*<sub>1</sub>. Note that this works for linear regression but not for more complex models; this is why we use iterative model fitting methods like gradient descent (figure 2.4).

**Problem 2.3\*** Consider reformulating linear regression as a generative model, so we have *x* = g\[<em>y,</em> <strong>*ϕ*</strong>\] = *ϕ*<sub>0</sub> + *ϕ*<sub>1</sub>*y*. What is the new loss function? Find an expression for the inverse function *y* = g<em><sup>−</sup></em><sup>1</sup>\[<em>x,</em> <strong>*ϕ*</strong>\] that we would use to perform inference. Will this model make the same predictions as the discriminative version for a given training dataset {<em>x<sub>i</sub>, y<sub>i</sub></em>}? One way to establish this is to write code that fits a line to three data points using both methods and see if the result is the same.

## Endnotes

> **1.** More properly, the loss function also depends on the training data {**x**<em><sub>i</sub>,</em> **y**<em><sub>i</sub></em>}, so we should write L \[{**x**<em><sub>i</sub>,</em> **y**<em><sub>i</sub></em>}, <strong>*ϕ*</strong>\], but this is rather cumbersome.

> **2.** This iterative approach is not actually necessary for the linear regression model. Here, it's possible to find closed-form expressions for the parameters. However, this *gradient descent* approach works for more complex models where there is no closed-form solution and where there are too many parameters to evaluate the loss for every combination of values.
