# Are the two strongest routes into the identity effect interchangeable?

This is a Qwen3.5-0.8B follow-up. In the 208-request block screen,
block 15 scored 132 and block 12 scored 130. Changing block 12 alone
helps more, while reversing block 15 alone is more damaging. We set
this design after seeing those results and before scoring the new
152 left inputs. It uses the same three-digit requests as IDENTITY,
including the 2 vs 3 comparison. This is a replication within one
experiment. The equations will recur in other analyses.

## Factorial exchange

Use only the 1,064 and 912 requests in the two larger panels. Keep
the block 15 value at R fixed to that from the target n times d in
all heads downstream of R. Independently choose the R sources a or h
for the following four routes. a,h = 1,2 in the first panel, 2,3 in
the second. The earlier question tokens are invariant. Every layer's
state at R is assigned in the same way as in IDENTITY.

* C. The three projected Q, K and V inputs to the causal convolution
  at R in block 12. The leading token of the corresponding convolution
  output can affect the update at R. Explicitly override this update
  as described next. Thus C acts only through taps at later positions.
* H. The update at R of the gated delta state in block 12. Use the
  source's post-convolution query, key and value at R, and its two
  update coefficients. This determines the state sent to the next
  token in this recurrence, since no earlier state can differ.
  Any write to the residual at R will be replaced in the next block.
* K. The block 15 attention key at R. The direct value input at R
  here is fixed to that of n times d as described above.
* O. The R state supplied to all remaining blocks.

For all eight combinations in which C and H agree, verify that
exchanging the complete block 12 input at R gives identical tokens
and digit and newline logits. Check ordinary sources against themselves
at every step. Generate five unconstrained tokens per branch and use
the exact string through newline. Inspect changes among answers even
when the total rate changes little. Measure any discrepancy versus
the observations in IDENTITY, which may follow different rounding
patterns due to the batch layout.

Summarize each marginal change starting from a across all blocks and
ending with h across all blocks. For C,H,K compare their interactions
as second differences holding the remaining two sources fixed.
Also show C and H together as the effect of the entire recurrent block.
Evaluate exact nd, na and nh independently. Compare the two experiments
at the same n,d by restricting the first to d>3. Use 10,000 percentile
bootstrap draws of n, retaining all requests with each occurrence.
The O group bundles the other layers. Its effect cannot be interpreted
as a single mechanism.
