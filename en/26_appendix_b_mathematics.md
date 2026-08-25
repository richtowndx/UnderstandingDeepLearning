# Appendix B Mathematics

This appendix reviews mathematical concepts that are used in the main text.

## B.1 Functions

A *function* defines a mapping from a set 𝒳 (e.g., the set of real numbers) to another set 𝒴. An *injection* is a one-to-one function where *every* element in the first set maps to a unique position in the second set (but there may be elements of the second set that are not mapped to). A *surjection* is a function where every element in the second set receives a mapping from the first (but there may be elements of the first set that are not mapped). A *bijection* or *bijective mapping* is a function that is both injective and surjective. It provides a one-to-one correspondence between all members of the two sets. A *diffeomorphism* is a special case of a bijection where both the forward and reverse mapping are differentiable.

### B.1.1 Lipschitz constant

A function f\[*z*\] is *Lipschitz continuous* if for all *z*<sub>1</sub>, *z*<sub>2</sub>:

![b2-fig-5001.jpg](./images/b2-fig-5001.jpg)

(B.1)

where *β* is known as the Lipschitz constant and determines the maximum gradient of the function (i.e., how fast the function can change) with respect to the distance metric. If the Lipschitz constant is less than one, the function is a contraction mapping, and we can use Banach's theorem to find the inverse for any point (see figure 16.9).

Composing two functions with Lipschitz constants *β*<sub>1</sub> and *β*<sub>2</sub> creates a new Lipschitz continuous function with a constant that is less than or equal to *β*<sub>1</sub>*β*<sub>2</sub>. Adding two functions with Lipschitz constants *β*<sub>1</sub> and *β*<sub>2</sub> creates a new Lipschitz continuous function with a constant that is less than or equal to *β*<sub>1</sub> + *β*<sub>2</sub>. The Lipschitz constant of a linear transformation **f**\[**z**\] = **Az** + **b** with respect to a Euclidean distance measure is the maximum eigenvalue of **A**.

### B.1.2 Convexity

A function is *convex* if we can draw a straight line between any two points on the function, and this line always lies above the function. Similarly, a function is *concave* if a straight line between any two points always lies below the function. By definition, convex (concave) functions have at most one minimum (maximum).

A region of ℝ<em><sup>D</sup></em> is convex if we can draw a straight line between any two points on the boundary of the region without intersecting the boundary in another place. Gradient descent guarantees to find the global minimum of any function that is both convex and defined on a convex region.

### B.1.3 Special functions

The following functions are used in the main text:

- The *exponential function y* = exp\[ *x* \] ( figure B.1a ) maps a real variable *x* ∈ ℝ to a non-negative number *y* ∈ ℜ <sup>+</sup> as *y* = <em>e<sup>x</sup></em> .
- The *logarithm x* = log\[ *y* \] ( figure B.1b ) is the inverse of the exponential function and maps a non-negative number *y* ∈ ℜ <sup>+</sup> to a real variable *x* ∈ ℝ. Note that all logarithms in this book are natural (i.e., in base *e* ).
- The *gamma function* Γ\[ *x* \] ( figure B.1c ) is defined as:
 ![b2-fig-5002.jpg](./images/b2-fig-5002.jpg) (B.2) This extends the factorial function to continuous values so that Γ\[*x*\] = (*x* − 1)! for *x* ∈ {1, 2, …}.
- The *Dirac delta function δ* \[ **z** \] has a total area of one, all of which is at position **z** = **0** . A dataset with *N* elements can be thought of as a probability distribution consisting of a sum of *N* delta functions centered at each data point **x** <em><sub>i</sub></em> and scaled by 1 <em>/N</em> . The delta function is usually drawn as an arrow (e.g., figure 5.12). The delta function has the key property that:
 ![b2-fig-5003.jpg](./images/b2-fig-5003.jpg) (B.3)

![b2-fig-0001.jpg](./images/b2-fig-0001.jpg)

<em>Figure B.1 Exponential, logarithm, and gamma functions. a) The exponential function maps a real number to a positive number. It is a convex function. b) The logarithm is the inverse of the exponential and maps a positive number to a real number. It is a concave function. c) The Gamma function is a continuous extension of the factorial function so that Γ\[*x*\] = (*x* − 1)! for *x* ∈ {1, 2, …}.</em>

### B.1.4 Stirling's formula

Stirling's formula (figure B.2) approximates the factorial function (and hence the Gamma function) using the formula:

![b2-fig-5004.jpg](./images/b2-fig-5004.jpg)

(B.4)

![b2-fig-0002.jpg](./images/b2-fig-0002.jpg)

<em>Figure B.2 Stirling's formula. The factorial function *x*! can be approximated by Stirling's formula Stir\[*x*\] which is defined for every real value.</em>

## B.2 Binomial coefficients

*Binomial coefficients* are written as ![b2-fig-5005.jpg](./images/b2-fig-5005.jpg) and pronounced as “n choose k.” They are positive integers that represent the number of ways of choosing an unordered subset of *k* items from a set of *n* items without replacement. Binomial coefficients can be computed using the simple formula:

![b2-fig-5006.jpg](./images/b2-fig-5006.jpg)

(B.5)

### B.2.1 Autocorrelation

The autocorrelation *r*\[*τ*\] of a continuous function f\[*z*\] is defined as:

![b2-fig-5007.jpg](./images/b2-fig-5007.jpg)

(B.6)

where *τ* is the time lag. Sometimes, this is normalized by *r*\[0\] so that the autocorrelation at time lag zero is one. The autocorrelation function is a measure of the correlation of the function with itself as a function of an offset (i.e., the time lag). If a function changes slowly and predictably, then the autocorrelation function will decrease slowly as the time lag increases from zero. If the function changes fast and unpredictably, then it will decrease quickly to zero.

## B.3 Vector, matrices, and tensors

In machine learning, a vector **x** ∈ ℝ<em><sup>D</sup></em> is a one-dimensional array of *D* numbers, which we will assume are organized in a column. Similarly, a matrix ![b2-fig-5008.jpg](./images/b2-fig-5008.jpg) is a two-dimensional array of numbers with *D*<sub>1</sub> rows and *D*<sub>2</sub> columns. A tensor ![b2-fig-5009.jpg](./images/b2-fig-5009.jpg) is an N-dimensional array of numbers. Confusingly, all three of these quantities are stored in objects known as “tensors” in deep learning APIs such as PyTorch and TensorFlow.

### B.3.1 Transpose

The transpose ![b2-fig-5010.jpg](./images/b2-fig-5010.jpg) of a matrix ![b2-fig-5011.jpg](./images/b2-fig-5011.jpg) is formed by reflecting it around the principal diagonal so that the <em>k<sup>th</sup></em> column becomes the <em>k<sup>th</sup></em> row and vice-versa. If we take the transpose of a matrix product **AB**, then we take the transpose of the original matrices but reverse the order so that

![b2-fig-5012.jpg](./images/b2-fig-5012.jpg)

(B.7)

The transpose of a column vector **a** is a row vector **a**<em><sup>T</sup></em> and vice-versa.

### B.3.2 Vector and matrix norms

For a vector **z**, the <em>ℓ<sub>p</sub></em> norm is defined as:

![b2-fig-5013.jpg](./images/b2-fig-5013.jpg)

(B.8)

When *p* = 2, this returns the length of the vector, and this is known as the *Euclidean norm*. It is this case that is most commonly used in deep learning, and often the exponent *p* is omitted, and the Euclidean norm is just written as ‖**z**‖. When *p* = ∞, the operator returns the maximum absolute value in the vector.

Norms can be computed in a similar way for matrices. For example, the *ℓ*<sub>2</sub> norm of a matrix **Z** (known as the *Frobenius norm*) is calculated as:

![b2-fig-5014.jpg](./images/b2-fig-5014.jpg)

(B.9)

### B.3.3 Product of matrices

The product **C** = **AB** of two matrices ![b2-fig-5015.jpg](./images/b2-fig-5015.jpg) and ![b2-fig-5016.jpg](./images/b2-fig-5016.jpg) is a third matrix ![b2-fig-5017.jpg](./images/b2-fig-5017.jpg) where:

![b2-fig-5018.jpg](./images/b2-fig-5018.jpg)

(B.10)

### B.3.4 Dot product of vectors

The dot product **a**<em><sup>T</sup></em> **b** of two vectors **a** ∈ ℝ<em><sup>D</sup></em> and **b** ∈ ℝ<em><sup>D</sup></em> is a scalar and is defined as:

![b2-fig-5019.jpg](./images/b2-fig-5019.jpg)

(B.11)

It can be shown that the dot product is proportional to the Euclidean norm of the first vector times the Euclidean norm of the second vector times the angle *θ* between them:

![b2-fig-5020.jpg](./images/b2-fig-5020.jpg)

(B.12)

### B.3.5 Inverse

A square matrix **A** may or may not have an inverse **A**<em><sup>−</sup></em><sup>1</sup> such that **A**<em><sup>−</sup></em><sup>1</sup>**A** = **AA**<em><sup>−</sup></em><sup>1</sup> = **I**. If a matrix does not have an inverse, it is called *singular*. If we take the inverse of a matrix product **AB** then we can equivalently take the inverse of each matrix individually and reverse the order of multiplication.

![b2-fig-5021.jpg](./images/b2-fig-5021.jpg)

(B.13)

In general, it takes 𝒪\[*D*<sup>3</sup>\] operations to invert a *D* × *D* matrix. However, inversion is more efficient for special types of matrices, including diagonal, orthogonal, and triangular matrices (see section B.4).

### B.3.6 Subspaces

Consider a matrix ![b2-fig-5022.jpg](./images/b2-fig-5022.jpg). If the number of columns *D*<sub>2</sub> of the matrix is greater than the number of rows *D*<sub>1</sub> (i.e., the matrix is “portrait”), the product **Ax** cannot reach all possible positions in the *D*<sub>1</sub>-dimensional output space. This product consists of the *D*<sub>2</sub> columns of **A** weighted by the *D*<sub>2</sub> elements of **x** and can only reach the *linear subspace* that is spanned by these columns. This is known as the *column space* of the matrix. The remaining part of space that cannot be reached (i.e., where **Ax** = 0 for all **x**) is termed the *nullspace* of the matrix.

### B.3.7 Eigenspectrum

If we multiply the set of 2D points on a unit circle by a 2×2 matrix **A**, they map to an ellipse (figure B.3). The radii of the major and minor axes of this ellipse (i.e., the longest and shortest directions) correspond to the magnitude of the *eigenvalues λ*<sub>1</sub> and *λ*<sub>2</sub> of the matrix. The eigenvalues also have a sign, which relates to whether the matrix reflects the inputs about the origin. The same idea applies in higher dimensions. A *D*–dimensional spheroid is mapped by a *D* × *D* matrix **A** to a *D*-dimensional ellipsoid. The radii of the *D* principal axes of this ellipsoid determine the magnitude of the eigenvalues.

![b2-fig-0003.jpg](./images/b2-fig-0003.jpg)

<em>Figure B.3 Eigenvalues. When the points {**x**<em><sub>i</sub></em>} on the unit circle are transformed to points ![b2-fig-5023.jpg](./images/b2-fig-5023.jpg) by a linear transformation ![b2-fig-5024.jpg](./images/b2-fig-5024.jpg), they are mapped to an ellipse. For example, the light blue point on the unit circle is mapped to the light blue point on the ellipse. The length of the major (longest) axis of the ellipse (long gray arrow) is the magnitude of the first eigenvalue of the matrix, and the length of the minor (shortest) axis of the ellipse (short gray arrow) is the magnitude of the second eigenvalue.</em>

The spectral norm of a square matrix is the largest absolute eigenvalue. It captures the largest possible change in magnitude when the matrix is applied to a vector of unit length. As such, it tells us about the Lipschitz constant of the transformation. The set of eigenvalues is sometimes called the *eigenspectrum* and tells us about the magnitude of the scaling applied by the matrix across all directions. This information can be summarized using the *determinant* and *trace* of the matrix.

### B.3.8 Determinant and trace

Every square matrix **A** has a scalar associated with it called the determinant and denoted by |**A**| or det\[**A**\], which is the product of the eigenvalues. It is hence related to the average scaling applied by the matrix for different inputs. Matrices with small absolute determinants tend to decrease the norm of vectors upon multiplication. Matrices with large absolute determinants tend to increase the norm. If a matrix is *singular*, the determinant will be zero, and there will be at least one direction in space that is mapped to the origin when the matrix is applied. Determinants of matrix expressions obey the following rules:

![b2-fig-5025.jpg](./images/b2-fig-5025.jpg)

(B.14)

The trace of a square matrix is the sum of the diagonal values (the matrix itself need not be diagonal) or the sum of the eigenvalues. Traces obey these rules:

![b2-fig-5026.jpg](./images/b2-fig-5026.jpg)

(B.15)

where in the last relation, the trace is invariant for cyclic permutations only, so in general, trace\[**ABC**\] ≠ trace\[**BAC**\].

## B.4 Special types of matrix

Calculating the inverse of a square matrix **A** ∈ ℝ<em><sup>D×D</sup></em> has a complexity of \[*D*<sup>3</sup>\], as does the computation of the determinant. However, for some matrices with special properties, these computations can be more efficient.

### B.4.1 Diagonal matrices

A *diagonal matrix* has zeros everywhere except on the principal diagonal. If these diagonal entries are all non-zero, the inverse is also a diagonal matrix, with each diagonal entry <em>d<sub>ii</sub></em> replaced by 1<em>/d<sub>ii</sub></em>. The determinant is the product of the values on the diagonal. A special case of this is the *identity matrix*, which has ones on the diagonal. Consequently, its inverse is also the identity matrix, and its determinant is one.

### B.4.2 Triangular matrices

A *lower triangular matrix* contains only non-zero values on the principal diagonal and the positions below this. An *upper* triangular matrix contains only non-zero values on the principal diagonal and the positions above this. In both cases, the matrix can be inverted in 𝒪\[*D*<sup>2</sup>\] (see problem 16.4), and the determinant is just the product of the values on the diagonal.

### B.4.3 Orthogonal matrices

*Orthogonal matrices* represent rotations and reflections around the origin, so in figure B.3, the circle would be mapped to another circle of unit radius but rotated and possibly reflected. Accordingly, the eigenvalues must all have magnitude one, and the determinant must be either one or minus one. The inverse of an orthogonal matrix is its transpose, so **A**<em><sup>−</sup></em><sup>1</sup> = **A**<em><sup>T</sup></em>.

### B.4.4 Permutation matrices

A permutation matrix has exactly one non-zero entry in each row and column, and all of these entries take the value one. It is a special case of an orthogonal matrix, so its inverse is its own transpose, and its determinant is always one. As the name suggests, it has the effect of permuting the entries of a vector. For example:

![b2-fig-5027.jpg](./images/b2-fig-5027.jpg)

(B.16)

### B.4.5 Linear algebra

Linear algebra is the mathematics of linear functions, which have the form:

![b2-fig-5028.jpg](./images/b2-fig-5028.jpg)

(B.17)

where *ϕ*<sub>1</sub>, …, <em>ϕ<sub>D</sub></em> are parameters that define the function. We often add a constant term *ϕ*<sub>0</sub> to the right-hand side. This is technically an *affine* function but is commonly referred to as linear in machine learning. We adopt this convention throughout.

### B.4.6 Linear equations in matrix form

Consider a collection of linear functions:

![b2-fig-5029.jpg](./images/b2-fig-5029.jpg)

(B.18)

These can be written in matrix form as:

![b2-fig-5030.jpg](./images/b2-fig-5030.jpg)

(B.19)

or as **y** = <strong>*ϕ*</strong><sub>0</sub> + **Φz** for short, where ![b2-fig-5031.jpg](./images/b2-fig-5031.jpg).

## B.5 Matrix calculus

Most readers of this book will be accustomed to the idea that if we have a function *y* = f\[*x*\], we can compute the derivative *∂y/∂x*, and this represents how *y* changes when we make a small change in *x*. This idea extends to functions *y* = f\[**x**\] mapping a vector **x** to a scalar *y*, functions **y** = **f**\[**x**\] mapping a vector **x** to a vector **y**, functions **y** = **f**\[**X**\] mapping a matrix **X** to a vector **y**, and so on. The rules of *matrix calculus* help us compute derivatives of these quantities. The derivatives take the following forms:

- For a function *y* = f\[ **x** \] where *y* ∈ ℝ and **x** ∈ ℝ <em><sup>D</sup></em> , the derivative *∂y/∂* **x** is also a *D* -dimensional vector, where the <em>i<sup>th</sup></em> element is computed as <em>∂y/∂x<sub>i</sub></em> .
- For a function **y** = **f** \[ **x** \] where ![b2-fig-5032.jpg](./images/b2-fig-5032.jpg) and ![b2-fig-5033.jpg](./images/b2-fig-5033.jpg) , the derivative ∂ **y** /∂ **x** is a <em>D<sub>x</sub></em> × <em>D<sub>y</sub></em> matrix where element ( *i* , *j* ) contains the derivative <em>∂y<sub>j</sub>/∂x<sub>i</sub></em> . This is known as a *Jacobian* and is sometimes written as ∇ <strong><sub>x</sub>y</strong> in other documents.
- For a function **y** = **f** \[ **X** \] where ![b2-fig-5034.jpg](./images/b2-fig-5034.jpg) and ![b2-fig-5035.jpg](./images/b2-fig-5035.jpg) , the derivative ∂ **y** /∂ **X** is a 3D tensor containing the derivatives <em>∂y<sub>i</sub>/∂x<sub>jk</sub></em> .

Often these matrix and vector derivatives have superficially similar forms to the scalar case. For example, we have:

![b2-fig-5036.jpg](./images/b2-fig-5036.jpg)

(B.20)

and

![b2-fig-5037.jpg](./images/b2-fig-5037.jpg)

(B.21)
