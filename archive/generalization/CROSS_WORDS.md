# Arithmetic from another model's word for a number

This follow-up uses the BRIDGE checkpoints, prefix and 200 test
directions. We have seen the earlier candidate-scored results on the
same questions, the different sizes of the values, and results on
other spellings within two smaller models. The 4B and 9B-Base checkpoints
have highly correlated value projections, even before feeding them
arithmetic inputs. All six notations below are known to tokenize as one
token after the prefix in each model. Their values and the following
free-generation results have not yet been examined.

Can the 4B model use a word for a number from the 9B model, and vice
versa? Test three restrictions together.

1. Run the source model only on the label Item, a newline and a single
   token such as five. Take the final value at blocks 19 and 23.
   It has no arithmetic operator, first operand or answer context.
   Use the fixed lists from NOTATION in each model. The primary
   comparison uses English number words. Also include Chinese numbers,
   formal Chinese numbers, ASCII and full-width digits, and letters
   A through I in order, all representing the nine multipliers 1 to 9.
2. Use no digit, number word or equation for cross-model calibration.
   In each layer and key/value group take the mean and centered
   root-mean-square length of the first 512 alphabetic tokens in
   the source model and the next, disjoint 512 in the receiving model.
   Subtract the source mean, multiply by the ratio of recipient
   length to source length, and add the recipient mean. There is no
   paired information about the calibration tokens. Transfer the
   number values as they are and after this adjustment. Include a
   control cycling the requested digit before looking up its word
   with that adjustment. No scale is tuned on the results.
3. At 19 and 23 give every head these values at the multiplier.
   Queries through the multiplier retain the original output.
   Generate four tokens freely on each treated branch. Score the
   entire result with newline. Append the unrestricted argmax to
   each branch's own history. No clean target suffix is supplied.
   The native equations are generated separately within the batch.

For comparison include the source's digit averages over 29 development
operands from BRIDGE, raw or adjusted using the disjoint alphabetic
tokens. Also compare the one-site raw transfer and both the local
means and the centered and length-matched tables from BRIDGE (the
latter need local arithmetic data). Use a sham with the original
value. Report all results including each spelling, token identities,
clean and unfiltered counts, and paired gains and losses resampling
the left operand. Include the transfer when both sites use just the
receiving model's own word, with no adjustment. Where protocols
overlap count any changes in exact correctness relative to the
candidate scoring. The experiments assess portability between this
specific pair of checkpoints and cannot conclude that every model
uses an interchangeable code.

## Additional scoring

After inspecting the 4B recipient results we scored the shifted English
control against the product of the number actually supplied. We split
the records by whether that multiplier was the original one. For the
cycle from nine to one we require the two-digit left number followed
immediately by newline. The fourth token then does not count. We carry
the same comparison into the 9B analysis.
