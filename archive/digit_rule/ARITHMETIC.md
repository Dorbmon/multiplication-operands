# Does the measured interaction have a simple arithmetic interpretation?

In Qwen2.5 the first 128 channels give a useful leading-digit score.
A single linear vector times the centered numeric product explains
little of the score interaction on the development set. A linear fit
would miss even a quadratic code for that same product. This study
asks which nonlinear forms predict the interaction. We specify the
comparison after the Qwen2.5 results and the first single-anchor result
in Qwen3.5. No new split can make this investigation confirmatory.

Take the separately measured changes to the 128 selected channels,
on the original 24*5 prompt first. For all 90 by 9 inputs form each
channel's mixed effect K and center its rows and columns using the
30 development left operands and the nine multipliers. This gives
the exact mixed term of the compact score. The remaining 60 left
operands are used for evaluation, excluding the original demonstration.
Reuse the fixed channel ordering at the other three backgrounds.

## First model to test

Suppose, up to additive effects of either operand, the observed mixed
responses are a function of the product. A polynomial of degree j in
the product gives, after centering, precisely the following basis

    ((n/100)^k - mean_left) * ((b/10)^k - mean_right), k=1,...,j.

The left and right powers have the same exponent. The means are over
the same training inputs used for centering. Fit each of 128 channels
to these j columns by ordinary least squares using the development
grid. Test degrees 1, 2, 4, 6 and 8. For a competing hypothesis fit the
full 4 by 4 set of products of centered powers, allowing the exponents
to differ. Split this into its degree-two and degree-four cases, and
also test only the terms with distinct exponents at degree four.
Include a flexible categorical right factor with a polynomial left
(degrees 1, 2 and 4) and vice versa. The latter cannot extrapolate to a
new left operand, so report it descriptively on the **full** grid only.

## Alternatives

Center each candidate basis function the same way. Use individual
powers of the product of decimal tens and multiplier, the product
of units and multiplier, or both sets as separate regressors. Include
the floor of the units product divided by ten as its own term.
Include powers of n+10*b, and powers of n times the reversed
multiplier 10-b as controls. Use a categorical leading-digit
indicator and the hundreds bin separately (two-digit products have
hundreds bin zero). Use the first two and first four Fourier harmonics
of the true product divided by 1,000. Repeat the degree-four product
fit with a fixed sample of 128 permutations of the nine nonzero
multipliers, apart from the identity. Use these uniformly sampled permutations for a common control across models.

Also compute the best rank-one to rank-eight approximations of the
**left-by-right interaction in channel coordinates**. For each
right multiplier, stack all chosen channel values for the development
left operands. Learn an orthonormal right basis from this matrix by
SVD. Use its projector across the nine multipliers on the held-out
single-input tables. This compression only describes the signal. It
has access to the held-out left inputs, unlike a polynomial prediction.

## Scoring

Measure out-of-sample squared error relative to the zero interaction,
on channels and after the fixed digit readout. Report one minus this
ratio, allowing negative numbers. Use the full 539 test inputs as well
as the 398 three-digit subset. Inspect transfer of the predicted mixed
term when added to the unaltered additive score. Use no answers in
fitting coefficients. The numeric bases explicitly invoke mathematical
hypotheses, some including the answer or a digit. They test whether
signals agree with those hypotheses. Accuracy of a fitted response
does not establish that the model used the proposed computation.

Finally, isolate three-digit cases having the same exact product
but different factorizations. For centered fits evaluate the predicted
difference across these factorizations, with each candidate's
original one-input terms held fixed. The raw centered response can
vary at constant product even under the product-function hypothesis
because its row and column means vary. Measure the error in
differences, avoiding the incorrect test that the centered terms
themselves must agree. Also test these same candidate fits on the
actual recorded displacements of the selected activations in
TRANSPORT.md, without estimating new coefficients. Compare a fixed
additive plus predicted interaction to the directly measured
single-input formula.
