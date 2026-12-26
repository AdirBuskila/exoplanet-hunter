Written by Claude (AI), 17 Dec 2026, as study material for Adir. It explains the network; it is not text for the video or the report.

# How TransitUNet works, step by step

**In one sentence:** the network reads 7 days of a star's light, shrinks them to 64 short pieces, lets every piece look at every other piece, and then
says for each point whether a planet is in front of the star.

![One light curve on its way through the network](img/look_inside.png)

The picture is made with a trained network and a star it never saw. The dip is artificial: a clear one, with nothing missing around it. Most real cases are harder.

## The way of the data

The sizes are read from the running network, not from the plan. "Channels x length": how many numbers describe each piece, and how many pieces there are.

| Step | Code (`src/transit_hunter/model.py`) | Output | Parameters |
|---|---|---|---|
| Input | | 2 x 1,024 | |
| Encoder start | `stem` | 32 x 1,024 | 14,944 |
| Encoder, 4 steps | `down` | 48 x 512, 64 x 256, 96 x 128, 128 x 64 | 541,840 |
| Transformer, 4 layers | `transformer` | 64 pieces x 128 | 529,920 |
| Decoder, 4 steps | `up`, `up_block` | 96 x 128, 64 x 256, 48 x 512, 32 x 1,024 | 453,280 |
| Output 1: each point | `seg_head` | 1,024 scores | 33 |
| Output 2: the window | `win_head` | 1 score | 16,641 |
| Output 3: physics head | `phys_head` | 4 numbers | 21,124 |

Together 1,586,230 parameters (with 8,448 for the positions of the pieces and one normalization).

### 1. Input: two rows, not one
Row one is the brightness, one point every 10 minutes, divided by the noise of the star. So "-4" means "four times deeper than the usual noise". Row two says where
data is missing (1 = real point, 0 = gap). Without it, a filled gap would look like a very quiet star. In picture 2 some channels react only to the gap.

### 2. Encoder: local shapes
A convolution slides a small pattern along the light curve and reports how well it fits at every place. Each step also halves the length. After four steps one piece
stands for 2.7 hours, about the length of a transit. The network now has a short list of descriptions instead of 1,024 points.

*Why not only convolutions?* A convolution sees only its neighbourhood. It can say "here is a dip", but not "this star has such dips all the time".

### 3. Transformer: compare with the rest of the week
In every layer each piece asks all 64 pieces "how much do you matter for me?" and mixes in their content by that weight. This is called attention. It matters here
because one dip has no second dip to compare with; only the rest of the light curve tells if the star itself is restless.

Picture 4 shows the weights for the piece with the dip. In this example the first layer looks all over the week and the last layer mostly at the dip itself. Over all test windows
the same shift is there, but smaller. Share of the attention on light more than 12 hours away (five trained networks; an even spread would give 86%):

| Layer | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 501 windows with a clear dip | 86% | 80% | 74% | **61%** |
| 501 empty windows, at their deepest point | 80% | 77% | 75% | 77% |

So the first layer looks evenly over the week, and later layers give more and more weight to the dip, but only when there is one. Even the last layer still spends more than half on the far light. Careful: attention shows where the network *looks*, not
what it *uses*. The proof that it uses the far light is another test: mixing up that light costs 10 points more than a control ([context test](../results/context_use_2026-12-17.md)).

### 4. Decoder: back to full length
The decoder doubles the length four times, back to 1,024 points. At each step it also gets the encoder's output of the same length (a "skip connection"). The transformer knows
*that* there is a transit, the early encoder knows *exactly where* the edge of the dip is; the skip connection brings the two together. Encoder, decoder and skip
connections drawn on paper look like the letter U, hence U-Net.

### 5. Three outputs
1. **Each point:** is the planet in front of the star now? In the search this curve gives the place and the length of an event.
2. **The whole window:** is there a transit in these 7 days? It reads the 16 highest scores of output 1 and a summary of the 64 pieces. All numbers like "89.7% found" use this score.
3. **Physics head** (Adir's choice): planet size against star size, how central the path is, length, middle of the dip. A formula then draws the dip again.

"**Gradients can flow through the formula**" means this. During training the network needs to know for each of its numbers: up or down? Our transit formula is built only from steps
with a slope (a derivative). So the error between the drawn dip and the real data can be followed back through the formula to the four numbers, and from there into the network. With an ordinary
astronomy program in the middle this way would be blocked.

## What it is trained on
The loss (the number that training makes small) is a sum:

| Part | Asks | File |
|---|---|---|
| Window score | Transit in the window, yes or no? | `losses.py` |
| Point scores + overlap (Dice) | Are the right points marked? Dice is there because only about 3% of the points of such a window are inside a transit: "never a transit" would be 97% right | `losses.py` |
| Physics, weight 0.5 | Are the four numbers right, and does the drawn dip fit the data? | `losses.py` |

Training starts with strong dips and goes to the faint ones during the first 60% of the time. Every fourth window without a planet is turned upside down, as an example of noise.

## Which parts are worth it?
Each line compares five trained networks with five others (four for the flares and spots). Main number: clear dips found at 1% false alarms.

| Without ... | Result |
|---|---|
| the transformer | about 2 points fewer on the first test stars, only 0.6 on 7,074 new ones (range -0.2 to 1.5): not proven. It does mark the place of the dip more exactly, and a bigger network without it does not close that gap |
| the stop between physics head and output 1 | about 4 points fewer. This was our first design |
| the physics head | no change in finding dips. It is there for the length and the time |
| the drawn dip in the loss | no benefit that we could measure |
| artificial flares and spots | no benefit that we could measure |

**The stop.** The physics head uses output 1 to know where the dip is. At first its error also changed output 1, and that made output 1 worse at its own job. Now the error stops there
(`detach_locator`), but it still reaches the encoder, the transformer and the decoder. That helps the physics numbers: without it their errors grow from 6.9% to 9.6% for the length.

## Known faults
- **The depth from the physics head is not usable.** In picture 6 the drawn dip is in the right place, but only half as deep as it should be. The input is divided by the noise, and nobody tells the
  network how big the noise was. The repair (`model_kw: {depth_in_noise: true}`: the head gives the depth in units of the noise) was trained in run 20 (19 Dec, 5 copies):
  the planet-size error on artificial transits fell from 28.2% to 6.4%, and finding dips stayed the same (0.897). It is the recommended setting; the models of the
  searches were trained before it, so their size column is still not used (`results/physics_head_run20_2026-12-19.md`).
- **Long transits** (more than about 9 hours) are mostly missed; the training had almost none. Run 19 (19 Dec) trained with 30% of the artificial transits made longer:
  that cost 1 point on the M dwarf test set (0.897 -> 0.887; AstroNet -2.0), more than the rule allowed, so the normal training stays (`results/wide_transits_2026-12-19.md`).
- **Strange light far away** from the dip confuses this network more than AstroNet. That is the price of looking at the whole week.

## Questions to test yourself
1. Why does the network get a second row with the gaps?
2. After the encoder there are 64 pieces. How long is one, and why is that a good length?
3. What can the transformer do that a convolution cannot? Which test shows that it really does it?
4. Why is the picture of the attention alone not a proof?
5. What do the skip connections bring back?
6. Why did the physics head first hurt, and what exactly was stopped?
7. Why can the physics head not know the planet's size, although the dip is clearly visible?

<details><summary>Short answers</summary>

1. So that a filled gap is not taken for quiet, real data.
2. 2.7 hours: about one transit, so a piece can describe a whole dip, and 64 pieces are few enough to compare all with all.
3. Compare the dip with light days away. The context test: shuffled far light costs 10 points more than the same light played backwards; without a transformer there is no such difference.
4. It shows where the network looks, not whether the answer would change without it.
5. The exact position of the edges, which is lost when the length is halved.
6. Its error changed the point scores, which it uses to find the dip. Only that one path is stopped (`detach_locator`).
7. The light curve is divided by the noise. A small planet at a quiet star and a big planet at a noisy star give the same input.
</details>

Numbers: `results/look_inside_2026-12-17.json` (`scripts/46_look_inside.py`), [`model_results`](../results/model_results_2026-11-29.md), [`context_use`](../results/context_use_2026-12-17.md),
[`physics_head`](../results/physics_head_2026-12-17.md). Design with sources: [`design document`](superpowers/specs/2026-11-29-model-architecture-design.md).
