# Why are language models bad at math, and what can you do about it?

Status: Guide

A language model predicts the next word. It can write steps that look right
without ever checking them.

One fix is to stop asking it to do the math. Let it read the question, then
hand the work to a program that can check its own answer.

## What happened when I tried it

I tested that with Aura, an AI system I designed that runs on one laptop. These
are 48 math problems that take five steps each.

| Who answered | Right out of 48 |
|---|---|
| Aura | 48 |
| Its language model by itself | 39 |
| The same model with time to think | 47 |
| The same model with Python | 48 |

So what Aura saves there is time.

## Where it doesn't help

On school competition math, the model by itself got 145 out of 150 and all of
Aura got 142. When Aura has to figure out a brand-new rule from three examples,
it does badly.

## Where the numbers come from

[The paper has every score](https://doi.org/10.5281/zenodo.25714286). It's a
preprint, and no one has peer reviewed it.

Bryan A. Young, [youngbryan97@gmail.com](mailto:youngbryan97@gmail.com)
