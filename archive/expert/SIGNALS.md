# How does a stored digit affect the next one in Qwen4?

We know the history endpoints on both layouts, and have seen the
complete history scan on the original examples only. With the prompt
and first two outputs fixed, changing the input at the hundreds
position H in only blocks 37 and 38 raises the number of desired
units from 112 to 313 on 502 requests with the desired prefix. These
are also the best two single changes in that scan. Here we ask
how this works inside the two gated delta networks.

## Two paths

In either block, changing just H can reach the output at the
following position T through a depthwise convolution, through
the state of the recurrence, or through both. In a fixed block,
keep the state entering T constant across the comparison. Earlier
inputs other than H come from Keep. Consider replacing H by its
counterpart from Reset. After the convolution, the following
variables can affect the output at T.

* Q, K and V at T receive the projection of H through a one-position
  lag. The scalar controls and the output gate at T are unchanged.
* K, V, log decay and the write coefficient at H update the
  recurrent state inherited by T. The query at H cannot affect
  later memory. The injected attention output at H does not enter
  T through an MLP in the same block.

Take every subset of these seven terms separately for block 37
and block 38. Keep or change H at the other block in full, giving
four comparisons of 128 conditions. In every case let T evolve
through the affected MLPs and the final attention block on its
own trajectory. Respect the ordering of the blocks. In particular,
when 37 is changed, recompute both versions at 38 on the resulting T.

Additionally, at each of the same four comparisons take the gated
head outputs at T just before output projection. Test each of the
32 value heads as the only one to get the change and as the only
one to retain its original value. Include all heads in the report.

## Outcomes

Check the endpoint winners and ten digit and newline logits
against all four corresponding masks of the original 8,192-way
intervention. Require exact agreement at stored precision. For
a check independent of that scan also test a whole layer on the
two H states. Keep the same cases, histories, scoring and separate
eligibility condition as in HISTORY.md. Compare correct units and
donor units for all cases, after requiring the two-token prefix,
and the number of groups in which all four requests succeed.
For the convolution, memory and their joint effect, give paired
differences from keeping H and the contrast between convolution
and memory. Resample left operands. Attribute effects averaged
over all orders of adding the seven terms. Select the best singleton
head under each original comparison, preferring the earlier one,
and check it with the new demonstrations. Report the full rankings.
Neither these choices nor the demonstration change constitutes a
sample of independent arithmetic questions.
