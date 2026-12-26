# Can the heads use a difference between other digits?

The value of a multiplier can be read at more than one query and
the units calculation uses information about residues. Can the
heads use the sum of two values minus a third in place of a digit
never used in this combination? We chose this question and design
after the notation, units and mixed-response studies. The following
plan precedes testing the combinations in the models.

## A balanced test of the arithmetic structure

Use the digits 1 through 9 except 5. For distinct x, y, z from this set
with x < y, put d = x + y - z. Require d in the set and different from
all three. Use all 72 such triples. For a value table v, compute

    v* = v(x) + v(y) - v(z).

This is a prediction of v(d) under any affine code for the digit.
The target code itself contributes nothing to the sum. We also test the
predictions of an encoding that adds independent terms for the number,
its parity and its residue modulo five. For example,

    1 + 8 - 6 = 3

preserves all three parts. Both even terms have opposite signs and
cancel in the parity table. The 1 and the 6 cancel in the residue
table. More generally define P by equality of the multisets of
parities of x,y and z,d. Define F analogously for residues modulo
five. Those equations are exactly the ones that give v* = v(d)
for all additive tables in the indicated residue. They make no
assumption that the terms occupy orthogonal subspaces. The number 5
has no partner modulo five in the alphabet, so keep it out of the
triples and use it as the original multiplier.

For each of the eight d there is one triple preserving both, one
preserving neither, two preserving F alone and four to six preserving
P alone. Average over triples **within** each n, d, P, F cell before
comparing conditions. These are a finite collection with geometric
differences between groups. Compare codes both with and without
length adjustment. Do not interpret a group difference by itself as
evidence for a literal modulus operation.

## Exact generations

Use Qwen2.5-0.5B H7,H8 in block 16 and Qwen3.5-0.8B H0,H3 in block
15, with the original demonstrations. Take each of the 60 left numbers
on evaluation tens, excluding 67 because 67 times 5 is a demonstration.
Start with n times 5. The primary intervention gives v* to the two
heads at the equals sign and every generated query. Use the group
mean at the multiplier over the 29 other left inputs from NOTATION
for each of the three source digits. Only the final multiplier positions
in those prompts are used. No equals sign follows the source digit.
For a second source use the values of individual digits after Item
and newline, with no demonstration or arithmetic. Keep the recipient
query, weights and the other value contributions unchanged.

Every condition generates freely over the whole vocabulary. Keep
four tokens, scoring the canonical two- or three-digit integer followed
by newline. Only exact nd counts as a complete transfer. Separate
the leading digit, final digit, parity and residue modulo five. Score
all 59 times eight answers and also the subset with both endpoints
correct. Keep the whole triple distribution for each cell. For the
last-digit comparisons include the subset with n coprime to 10,
where multiplication by n preserves all ten classes. Count outputs
that instead agree with nx, ny, nz or the ordinary n times five.
Only canonical answers of the target length count in the tests of
the last digit. Repeated generations for one n,d or one triple
are dependent. Use descriptive paired resampling of whole left
numbers and show variation over the eight requested digits.

## Controls

* Compare to supplying v(d) as a positive control, and to the average
  of v(x) and v(y) without z. For both sources also rescale v* around
  v(5) to the root mean square of the lengths of the three ingredient
  displacements from v(5). No matching uses v(d).
* With the first table only, allow just one of the two heads to
  read v*, leaving the other head unmodified. Also give v* at the
  equals sign and v(d) at the later queries or reverse the assignment.
  These last two conditions use the true code. They test where
  the approximate code is useful. Check the corresponding first-token
  identities.
* Include a sham replacing the recipient's own value with itself,
  and verify equal full-vocabulary logits. Check the ordinary inputs
  and isolated codes against the source data. Test prefix consistency
  and exact score reconstruction. Compare squared error in the
  unrounded code to the squared distance from v(5) to v(d).

The ordinary prompt with the actual digit d and runs using the
true code serve as positive controls. The membership of d in earlier
demonstrations, the left input, the model's training or other studies
is unrestricted. The aim is to remove this entry from the constructed
read. These tests do not establish how the code was learned or prove
that a successful calculation is the only one the model uses.

## Exploratory follow-up on the final digit

The first Qwen2.5 results showed very few exact whole answers.
Before reading Qwen3.5 completions we added counts for each of
the four possible sources of the last digit. Use the 23 multiplicands
coprime to 10 and the eight Both triples. The units digits for x, y,
z and d are all distinct after multiplication by n. Match each
request with the same two positive digits but with z and d exchanged.
A paired success needs both requested units digits and the correct
length and termination in both directions. This gives 92 pairs.
We also check that the mean without z always gives the same sequence
in both directions.
