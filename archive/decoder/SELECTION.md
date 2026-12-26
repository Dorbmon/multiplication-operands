# Which input connections did the fixed prompt expose?

The first few examples of the composition in [CHAIN.md](CHAIN.md)
showed a large gap. With 24 × 5 as background, 34 × 6 gave 180 with
four reads and six later heads, 184 with four reads and all later heads,
and 204 with all 42 reads and all later heads. This follow-up uses
the same grid, after that development check and these illustrations.
We keep the earlier four-and-six result as specified. The grids have
already been used for related tests. No additional sample is claimed.

## Without fitting the answers

Use the 261 development questions on the original demonstration set.
For each constant background, let all 42 read connections from T, U and
R at 16 respond in the separate-input calculation. Let all subsequent
attention and MLP outputs respond. At each of the four answer queries,
evaluate all eight subsets of T, U and R within every block 16 head.
The ordinary query depends only on the constant question and preceding
generated tokens. The other positions stay fixed. Use the actual model
predictions for the next input. No target answer or score enters selection.

For the subset S in head h measure the sum over cases, backgrounds and
queries of the squared norm of the difference between that head's
projected output with S and with all three connections. The cost of
this choice is the size of S. Use dynamic programming to minimize the
sum of these errors over heads at each total cost 0 through 42.
Projection is by the corresponding columns of the frozen output matrix.
This proxy leaves out interference between the writes of different heads.

Use the smallest cost retaining 95% of this response, relative to the
error of holding every read fixed. Also examine 90%, 99%, 99.9% and
the best sets of sizes four and six. Freeze the choices across both
test prefixes and both constant questions. Compare the selected reads
to their complement, all 42, the original four and each single
omission from the 95% set. Compare allowing six or all subsequent
heads to respond. Test the same block 20 intervention and the cut
between T and U, as well as the construction of the right value using
only six lower MLPs. Compare the contribution of changing the R reads
with that of changing left reads. Verify head reconstructions in the
calibration pass and the global optimum by checking the ordered cost
recurrence and the selected masks. Retain every prediction.

The thresholds concern the measured write errors on the generated
histories. They carry no accuracy guarantee. Evaluating changes in
answers is a separate test. Selection can retain an apparently weak
read while discarding a crucial one. Conclusions concern this particular
constant-prompt construction and reference intervention.
