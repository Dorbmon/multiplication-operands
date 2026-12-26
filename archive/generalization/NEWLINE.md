# Which newline receives a multiplier change?

We designed this study after the [assistant turn experiment](CHAT.md).
We have seen the Qwen3.5 and Gemma 4 results. In Qwen4 we have seen
the development comparisons, including 37 complete transfers at
block 27 under a change to every query downstream of the multiplier,
zero when excluding the newline after the assistant role, and 14
when changing only that read. We have inspected the tokenization of
the new prompts, without evaluating their answers.

## Move the newline while holding its ID fixed

Use each of the 200 test requests and the same four chat models.
Use the previous assistant turn with thinking disabled. Compare
these three single user messages, with no trailing whitespace.

    Reply with just the integer.
    34*6=

    Answer only. Reply with just the integer.
    34*6=

    Reply with just the integer.
    34*6= Answer only.

Call them Original, Before and After. In every model there is a
newline U immediately after the end of the user turn and a second
newline N after the assistant role. In both new prompts U has the
old absolute position of N and its token ID. In After it also has
the old offset from R, the multiplier. N moves forward by three
tokens in each. This cannot distinguish role from distance to the
first answer query or from the immediate context of each newline.
Both the wording and layout can change the computation.

## Main comparison

Use the attention site selected on plain equations. Change the
value read from R for all heads after R. Restore outputs before
projection at U or at N, or allow only U or only N. Compare
**omitting N against omitting U** for each model and layout.
Keep omission of the equals sign, the assistant role token and
the last prompt token as additional controls. Include omission
of both newlines. Score through the end of turn using the complete
vocabulary under the target prefix. Report all cases, correct
ordinary endpoints, and the intersection of these endpoint checks
across layouts. Resample the left input jointly across conditions.
Compare Original to the previous chat results with a separate
batch layout. No prompt or head selection uses these new outcomes.

## Does the Qwen4 expert move with the read?

The earlier plain-prompt intervention used heads 9, 10, 12 and 13
at block 27 and all heads at block 31. Repeat this change, also
omitting N at block 27 alone or using it there alone. Keep the
read at 31 in these two tests. Check all heads at 27 with all
heads at 31 as a separate control. Check block 31 alone.

In the four-head plus block 31 intervention, restore the unedited
input of expert 135 at block 32 at N alone, everywhere downstream
of R except N, or everywhere downstream. Keep the gate weights,
routing and all other expert contributions. Record where this expert
was selected. Compare other positions, experts 63 and 86, and
restoring the full MLP output. Conversely give the unedited run
the changed expert input at N. Test the same first three restorations
for the change to all heads at block 27 alone.

Finally, exchange the expert input at N between the two-read intervention
and the same one omitting N at block 27. Check both directions. Repeat
for the entire MLP response at N. The first comparison between
omissions tests **where a changed read matters**. This one asks
**how far its effect depends on the response at that location**.
Report exact continuations and first digits separately. Use
identical causal answer histories in all arms of a comparison.
