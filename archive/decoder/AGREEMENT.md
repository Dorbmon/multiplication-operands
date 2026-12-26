# Can we make the same partial-product edit two ways?

An isolated answer difference need not be a partial product in a
longer equation. The positive and negative examples in the earlier
experiments suggested another test. If a state represents the two
partial products additively, adding a change to one and removing a
change to the other from the opposite endpoint must agree. This
identity supplies a second construction and a check on the arithmetic
assumption without fitting weights. We wrote this plan before the
calculations below, after the other tests on the same equations.

## Two ways to predict a state

Consider the two requested answers 30 × 7 + 7 × 5 and 30 × 5 + 7 × 7.
For the first, begin at 37 × 5. Give it the change from 30 × 5 to
30 × 7. Alternatively begin at 37 × 7 and remove the change attributable
to the units. We can estimate that change entirely from other left
numbers. For example take the difference for 57 and subtract the
difference for 50. Both constructions predict 245. Reverse both
multipliers to predict 199. A competing split into 20 and 17 instead
predicts 225 and 219. The required tens digits distinguish all six
answers including the original products.

Let F(n,b) denote a natural residual before a given block for
the equation n × b, at the equals sign or following the first
generated digit. Whenever F is compared, every branch receives the
same preceding tokens after the equals sign. Write n = 10a + u
and Δ(n) = F(n,d) − F(n,b). Choose q = 0 for the decimal split
or q = 1 for its competitor. Every request has a nonzero units
digit. Under either split, treat exact multiples of ten as pure
high anchors with zero low contribution. Thus the alternative
split uses a low part of 10 + u only when u is nonzero. Define

    x = 10(a − q)
    high = Δ(x)
    low  = average over r of [Δ(10r + u) − Δ(10(r − q))]
    A = F(n,b) + high
    B = F(n,d) − low

The r values are 2, 5 and 8 excluding a. Thus no low estimate uses
the target tens. The answer hypothesis is xd + (n − x)b. In the
decimal case, if F(n,b) = C(n) + D(b) + f(10ab) + g(ub), then
A = B, with the common multiplier term D(d) assigned to the high
side. Equality can also hold with more general separable responses.
For example f(a,b) need not depend on ab alone. The two tested
splits may also have correlated errors.

## Intervene and score

Use the 382 development and 672 test directions defined by the
earlier channel comparison in Qwen2.5-0.5B. Use the original
demonstrations on development and both demonstration sets on test.
An unordered exchange comprises two directions. Report exact
successes in both, by construction, agreement of the two methods
on the entire requested pair, and the rate of producing the other
split's predictions. Also report success on all four requests
under the appropriate splits. Keep the same comparisons before and
after requiring both ordinary equations to succeed. Resample
complete left operands for paired contrasts.

Use the full, original weights and the ordinary prompt for n × b.
At the equals sign and the query predicting the tens digit replace
the residual at the chosen depth with A or B. Keep prefix memory
through the multiplier unchanged. At the second intervention use
the first token produced by the edit itself. Keep all earlier cache
entries of this run. On a non-digit first prediction the answer
already fails, so do not perform a second replacement. Run the
rest of the model as usual, including the last two queries that
predict the units digit and the newline. Require all four tokens
over the entire vocabulary. The second direction starts with the
ordinary prompt n × d. The arithmetic targets never enter the
generation of either direction.

Test all 25 boundaries. At each one include F(n,d) alone. Count
the first two digits of nd and the last digit of nb with newline
as a control for changing leading digits. Check recomputation
against the ordinary no-edit answer when inserting F(n,b).
Measure the root mean square norm of A − B relative to that of
Δ(n) at the equals sign. A small value is not sufficient for a
successful answer. A state independent of the left operand can
pass the algebraic check exactly.

For each split separately choose the depth maximizing the number
of eligible development pairs satisfying both constructions. Break
ties by the sum of the two success counts and then by shallower
depth. Keep these depths for test. Show all layers so an isolated
peak in either construction remains visible. This comparison
can test a particular additive interchange. It cannot establish
that an intermediate is absent, unique or explicitly represented.
