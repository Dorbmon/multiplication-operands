# Can one scalar explain part of the decoder's use of its history?

The independent pivot ranking chose channel 3533 first in M22.
We specified these checks after seeing the rankings, before the
first development-fitted decoder finished its test runs. The
earlier coordinate studies selected this same channel by a different
criterion and investigated it in the intact computation.

Use the 128-channel-per-MLP calculation with folded outputs, under
both example sets, keeping all choices fixed. The observations here
are conditional on that approximate computation.

* Disable channel 3533 everywhere by setting it to its development
  mean at the corresponding prediction step. Then disable just the
  first, second, third or fourth query in separate runs.
* At the second query, replace the four active block 22 attention
  heads by their constant outputs. Measure the effect of restoring
  just the activation of 3533, after the gate and up product. In
  the reciprocal test keep the heads active but replace just this
  activation with the value predicted without those heads. Do the
  same for H0, H4, H6 only. These changes cannot affect the previous
  generated digit.
* Compare the 128 single-channel removals at the second query.
  Use each calculation's own generated first digit and count
  correct second digits on paths with a correct first digit.
  On the same paths count changes to any second digit. Compare
  each channel's removal to the effect of giving it the value
  predicted without the four heads. Also test restoration of each
  channel in isolation. Score entire free answers with 3533.
* Compare the actual contribution and output vector with the folded
  version. Test how much of a scalar rescue comes from the original
  column, and how much from the correction term. Interventions on
  this channel are within the compressed decoder. They are separate
  from earlier experiments on the source model.
