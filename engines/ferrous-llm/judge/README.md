# What the readers were told

Two readers, who do not know what the versions are or that some appear twice, each get a sheet and this:

> You read replies of a small language model. Every item gives what was said long ago in the chat, the question, what a right answer needs, a
> REFERENCE reply, and replies A to E. For each of the replies, and for the reference where it says so, note:
>
> - `facts`: how many of the things a right answer needs are in the reply and right. A wrong value counts as missing. Half points are not allowed.
> - `quality`: 2 = a good answer to the question, 1 = usable with flaws (something missing, clumsy, breaks off early), 0 = wrong, misleading or useless.
> - `meaning` (not for the reference): 2 = says the same as the reference, other words do not matter; 1 = the same subject, but something of substance is
>   added, missing or different; 0 = says something else, contradicts it, or makes no sense.
>
> Replies stop after a fixed number of words, so do not hold it against one that it ends in the middle of a sentence. Judge every reply by itself, in the
> order of the sheet, and be equally strict with all. Do not guess how the replies were made.
>
> The scores must come from your own reading of every reply: no script that scores, and no advice from another model or tool.
>
> Answer with a JSON list, one line per item:
> `{"item": 1, "n_facts": 3, "ref": {"facts": 3, "quality": 1}, "A": {"meaning": 2, "facts": 3, "quality": 1}, "B": ...}`

`NAME_1.txt` is the sheet of the first reader and `NAME_2.txt` that of the second: the same replies in another order. `NAME_reader1.json` and
`NAME_reader2.json` are their answers, `NAME_1_key.json` and `NAME_2_key.json` say which letter was which: `[set, chat, [version of A, of B, ...]]`.
The readers saw neither the keys nor each other's scores.

Both readers are language models, not people: the first is Claude Opus 5.6, the second Claude Sonnet 5.6.

The scores in `first/` are from a first pass over the same replies about facts and documents and are not used in any table. They taught two things. Two readings by the same model
agreed on the meaning of all 130 replies, which says that the model is steady and not that another judge would agree. And both had asked an adviser
model about the scale and changed scores after it. Another model with the replies in another order agreed on 95 of 100 and 28 of 30. Since then the
readers are two different models, each with a sheet of its own, and take no advice.

The sheet `reading` came a day later, with 16 items and replies A to J. What its readers were told is in `reading_prompt.txt`, word for word, with FOLDER in
place of the folder that held their sheet and nothing else.

Not all ten replies of an item were written on the same card. From an RTX 3090 are the original (but for one of its 16 replies), other rounding, the start and
the newest only, and 1024 random far tokens with and without a limit. From an RTX 2060 are those led by rare words and both ways with guided blocks. Shared
reads round differently on the two, so on this sheet a reply with guided blocks and the one with other rounding do not come from the same memory. The replies
after 4096 far tokens by rare words, also from the RTX 2060, keep the meaning nearly as often as those with other rounding, so there is no sign that the card
matters.

`tally.txt` is what `../tally.py` makes of it.
