# Appendix A Notation

This appendix details the notation used in this book. This mostly adheres to standard conventions in computer science, but deep learning is applicable to many different areas, so it is explained in full. In addition, there are several notational conventions that are unique to this book, including notation for functions and the systematic distinction between parameters and variables.

#### Scalars, vectors, matrices, and tensors

Scalars are denoted by either small or capital letters *a*, *A*, *α*. Column vectors (i.e., 1D arrays of numbers) are denoted by small bold letters **a**, <strong>*ϕ*</strong>, and row vectors as the transpose of column vectors **a**<em><sup>T</sup></em>, <strong>*ϕ*</strong><em><sup>T</sup></em> . Matrices and tensors (i.e., 2D and ND arrays of numbers, respectively) are both represented by bold capital letters **B**, **Φ**.

#### Variables and parameters

Variables (usually the inputs and outputs of functions or intermediate calculations) are always denoted by Roman letters <em>a,</em> **b**, **C**. Parameters (which are internal to functions or probability distributions) are always denoted by Greek letters <em>α,</em> <strong>*β*</strong>, **Γ**. Generic, unspecified parameters are denoted by <strong>*ϕ*</strong>. This distinction is retained throughout the book except for the policy in reinforcement learning, which is denoted by *π* according to the usual convention.

#### Sets

Sets are denoted by curly brackets, so {0, 1, 2} denotes the numbers 0, 1, and 2. The notation {0, 1, 2, …} denotes the set of positive integers. Sometimes, we want to specify a set of variables and ![b1-fig-5001.jpg](./images/b1-fig-5001.jpg) denotes the *I* variables **x**<sub>1</sub>, … **x**<em><sub>I</sub></em>. When it's not necessary to specify how many items are in the set, this is shortened to {**x**<em><sub>i</sub></em>}. The notation ![b1-fig-5002.jpg](./images/b1-fig-5002.jpg) denotes the set of *I* pairs **x**<em><sub>i</sub>,</em> **y**<em><sub>i</sub></em>. The convention for naming sets is to use calligraphic letters. Notably, <em>𝓑<sub>t</sub></em> is used to denote the set of indices in a batch at iteration *t* during training. The number of elements in a set 𝒮 is denoted by|𝒮|.

The set ℝ denotes the set of real numbers. The set ℝ<sup>+</sup> denotes the set of non-negative real numbers. The notation ℝ<em><sup>D</sup></em> denotes the set of D-dimensional vectors containing real numbers. The notation ![b1-fig-5003.jpg](./images/b1-fig-5003.jpg) denotes the set of matrices of dimension *D*<sub>1</sub> × *D*<sub>2</sub>. The notation ![b1-fig-5004.jpg](./images/b1-fig-5004.jpg) denotes the set of tensors of size *D*<sub>1</sub> × *D*<sub>2</sub> × *D*<sub>3</sub> and so on.

The notation \[*a, b*\] denotes the real numbers from *a* to *b*, including *a* and *b* themselves. When the square brackets are replaced by round brackets, this means that the adjacent value is not included in the set. For example, the set (−*π*, *π*\] denotes the real numbers from −*π* to *π*, but excluding −*π*.

Membership of sets is denoted by the symbol ∈, so *x* ∈ ℝ<sup>+</sup> means that the variable *x* is a non-negative real number, and the notation **Σ** ∈ ℝ<em><sup>D×D</sup></em> denotes that **Σ** is a matrix of size *D* × *D*. Sometimes, we want to work through each element of a set systematically, and the notation ∀ {1, …, *K*} means “for all” the integers from 1 to *K*.

#### Functions

Functions are expressed as a name, followed by square brackets that contain the arguments of the function. For example, log\[*x*\] returns the logarithm of the variable *x*. When the function returns a vector, it is written in bold and starts with a small letter. For example, the function **y** = **mlp**\[**x**, <strong>*ϕ*</strong>\] returns a vector **y** and has vector arguments **x** and <strong>*ϕ*</strong>. When a function returns a matrix or tensor, it is written in bold and starts with a capital letter. For example, the function **Y** = **Sa**\[**X**, <strong>*ϕ*</strong>\] returns a matrix **Y** and has arguments **X** and <strong>*ϕ*</strong>. When we want to leave the arguments of a function deliberately ambiguous, we use the bullet symbol (e.g., **mlp**\[•, <strong>*ϕ*</strong>\]).

#### Minimizing and maximizing

Some special functions are used repeatedly throughout the text:

- The function min <em><sub>x</sub></em> \[f\[ *x* \]\] returns the minimum value of the function f\[ *x* \] over all possible values of the variable *x* . This notation is often used without specifying the details of how this minimum might be found.
- The function argmin <em><sub>x</sub></em> \[f\[ *x* \]\] returns the value of *x* that minimizes f\[ *x* \], so if *y* = argmin <em><sub>x</sub></em> \[f\[ *x* \]\], then min <em><sub>x</sub></em> \[f\[ *x* \]\] = f\[ *y* \].
- The functions max <em><sub>x</sub></em> \[f\[ *x* \]\] and argmax <em><sub>x</sub></em> \[f\[ *x* \]\] perform the equivalent operations for maximizing functions.

#### Probability distributions

Probability distributions should be written as *Pr*(*x* = *a*), denoting that the random variable *x* takes the value of *a*. However, this notation is cumbersome. Hence, we usually simplify this and just write *Pr*(*x*), where *x* denotes either the random variable or the value it takes according to the sense of the equation. The conditional probability of *y* given *x* is written as *Pr*(*y|x*). The joint probability of *y* and *x* is written as *Pr*(*y*, *x*). These two forms can be combined, so *Pr*(**y|x**, <strong>*ϕ*</strong>) denotes the probability of the variable **y**, given that we know **x** and <strong>*ϕ*</strong>. Similarly, *Pr*(**y**, <strong>x|*ϕ*</strong>) denotes the probability of variables **y** and **x** given that we know <strong>*ϕ*</strong>. When we need two probability distributions over the same variable, we write *Pr*(*x*) for the first distribution and *q*(*x*) for the second. More information about probability distributions can be found in appendix C.

#### Asymptotic notation

*Asymptotic notation* is used to compare the amount of work done by different algorithms as the size *D* of the input increases. This can be done in various ways, but this book only uses *big-O* notation, which represents a tight upper bound on the growth of computation in an algorithm. A function f\[*n*\] is 𝒪\[g\[*n*\]\] if there exists a constant <em>c ></em> 0 and integer *n*<sub>0</sub> such that f\[*n*\] &lt; *c* \* g\[*n*\] for all *n* > *n*<sub>0</sub>.

This notation provides a bound on the worst-case running time of an algorithm. For example, when we say that inversion of a *D* × *D* matrix is 𝒪\[*D*<sup>3</sup>\], we mean that the computation will increase no faster than some constant times *D*<sup>3</sup> once *D* is large enough. This gives us an idea of how feasible it is to invert matrices of different sizes. If *D* = 10<sup>3</sup>, then it may take of the order of 10<sup>9</sup> operations to invert it.

#### Miscellaneous

A small dot in a mathematical equation is intended to improve ease of reading and has no real meaning (or just implies multiplication). For example, *α* ⸱ f\[*x*\] is the same as *α*f\[*x*\] but is easier to read. To avoid ambiguity, dot products are written as **a**<em><sup>T</sup></em>**b** (see appendix B.3.4). A left arrow symbol ← denotes assignment, so *x* ← *x* + 2 means that we are adding two to the current value of *x*.
