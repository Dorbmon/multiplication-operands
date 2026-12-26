# Choosing which operator reads the right input

The comparison in links/factor.py finds that the two heads share a
value but the strength of each read changes markedly across operators.
Separate the two causes of a change in attention at E. Hold both operands
and all demonstrations identical and change only the operator character.
At the equals sign swap the rotated query and each of the three possible
changed keys independently. All tokens before the operator are identical.
Use the 261 development and 539 test inputs of the digit reconstruction.
Test all three pairs of operators. Evaluate the actual right-position
softmax weights separately in H7 and H8, without requiring a correct
answer or selecting on a large effect. Use absolute error normalized
by total absolute change for transfer, reporting both directions.
Decompose the mean difference into average marginal effects across
all orderings of the four factors. These are local effects on attention,
not yet effects on answers.

Based on the tensor that controls the read, investigate which upstream
blocks can convey a change of operation. Keep the language model frozen.
Test causal effects of switching attention on the predicted operation
by comparing with a full operator change and checking free generation.
Use held-out tens for evaluation and label any data-dependent choices.

## Which block lets the operator govern the right read?

The query at E accounted for most of the change in the H7 read when
switching multiplication to addition or subtraction. Trace the influence
of the operator position O on the weight given to R by H7. Change the
residual at O at the input to any subset of blocks 0 through 16.
At every other block take O from the base reference. Allow R and E to
respond freely. Include controls keeping R or E at its ordinary input
throughout. Check single blocks, all but one, and cumulative subsets.
Choose a block by mean absolute error relative to the sum of absolute
changes on the development grid, pooling the four directions of the
two comparisons with multiplication. Repeat the analysis for H8. Also
change just the M0 or attention write at the operator position.

## Which path through R controls H7 at the next position?

In the first operator scan both heads selected block 7. Holding R fixed
at each layer with a changed operator left relative errors of .92 and
.98 at H7 and H8 on test. Compare replacing the R input at successive
layers (then allowing it to continue changing normally), forcing it
throughout, and exchanging the attention or MLP write at R in that
block. Keep the visible operator unchanged. Also exchange each query
head output at R in the selected block and test the reverse interruption
before allowing all subsequent activations to respond. The objective
remains the effect on H7's read of R at E, averaged in absolute error
across changes of operator. No target output digit enters any stage.

## Which read at E responds to the operator?

When R takes the alternative state at all blocks from j onward, the
largest increase in error as j advances by one occurs at block 14
in development. This holds for both H7 and H8 at block 16. Between
these two runs the only new way R can reach E is through attention
at block 14. Keep R at the alternative input in both runs at all
later layers. Restore the attention response of every head at E
except one, then of each individual head. Also offer just the new
R key or just its value. Compare with the run changed from block
14 onward and separately with the target under the actual operator
change. The choice of head uses the first discrepancy in H7's
attention at E on development cases.

## Switching the operation on freely generated answers

The development crossing identifies B14.H13 for both B16 heads.
The earlier single-head read at R in block 7 is H3. We now test whether
a change in read strength can make the model actually switch operations.
Change only the final operator in the mixed prefix condition. Keep
operands fixed. Use the same 539 cases in both directions for each
comparison with multiplication. Report every case, clean agreement at
both endpoints, and the subset with matched answer length, two digits
on both sides. Exclude ties of the intended arithmetic results. A
complete answer must include the first newline.

Pair each intervention with unedited runs for both operators, forced to
see the exact sequence the intervention has generated thus far. Every
branch starts with the original operator unless indicated otherwise.
Test early writes at O, block 7 reads at R, block 14 reads from R and
block 16 head changes. Exchanging R keys or values at one layer affects
only E and subsequent queries of the requested heads. Exchanging
queries covers those same positions. Compare replacement of H7 and
H8 output vectors with swapping the variables that determine their
attention. Interrupt the changes induced by M0 at O with synchronized
original writes at each proposed relay. The operator-swapped branch
provides internal quantities, never a supplied answer token.

## Can the operator and right operand be recombined independently?

With all demonstrations fixed, M0 at O switched the decoded operation
in 2028 of 2028 eligible cases. Restoring B14.H7 and H13 reduced this
to 96, compared with 1598 for restoring B16.H7 and H8. We test a
composition of the two effects. Start from each of the 539 original
inputs and move the right digit four places forward cyclically in
its list of permitted multipliers. Test each of the four operator
changes * to +, + to *, * to -, - to *. Require the original, the
new operation alone, the new right digit alone and the joint answer
to be distinct. Use full greedy answers through the newline, including
the cases in which lengths differ. Check all four clean answers. No
clean joint activation is ever available in the edited forward pass.

Change O by supplying its M0 write or by changing the two B14 heads
at E and all later queries. Supply the right operand independently
via M0 at R or via its B16 value in H7, H8 or the pair. Use either
matched sources or a separate equation whose left input is always
different. A foreign operator source has neither the right nor
left operand of the intended joint computation. The foreign right
source is always from a multiplication. We exclude foreign prompts
whose answers coincide with any of the four responses. Test direct
transfer and addition of the difference between the foreign alternate
and original operators. Synchronize source prefixes with each tested
branch at every step. For M0(R) and B16.V at R we read the source
from an incomplete prompt ending before the equals sign.
Copy the foreign heads with the operator unchanged as a same-operation
control. Independently generate the four unedited answers after the
intervention. Report any layout disagreements for the original answer.
