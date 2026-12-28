DRAFT by Claude (AI), 16 Dec 2026, parts 5 and 7 updated 26 Dec, for Adir to check, correct and rewrite in his own words. Not Adir's own words. Nothing here is final.

# Video script: One dip, no repeat

Course: the video must be 10-15 minutes. This draft has about 1,700 words to speak, 11-12 minutes at a calm pace, so your own parts have about 3 minutes. Too long? Shorten part 7 first. Every number comes from the
file named under "Source": open it before you say the number. `[ADIR: ...]` marks what only you can say.

| # | Part | Minutes | On screen |
|---|---|---|---|
| 1 | The question | 0.5 | Title slide, then one light curve with one dip |
| 2 | Why single dips are missed | 0.5 | Folding picture from the proposal deck |
| 3 | Data | 1 | Pipeline picture; injected planet before and after |
| 4 | The network | 1 + yours | Architecture picture |
| 5 | Results against the baselines | 3 | Table; "found by strength of the dip" figure from the notebook |
| 6 | What went wrong | 2 | Three short stories, one picture each |
| 7 | The real search | 3.5 | Funnel from events to candidates; noise test |
| 8 | Limits, next steps, use of AI | 1 | One slide |

## 1. The question
When a planet passes in front of its star, the star gets a little dimmer for a few hours. This is called a transit. The space telescope TESS
watches a patch of sky for about 27 days. If a planet needs 60 days for one orbit, TESS sees its transit once, or not at all.
My question is: can a neural network find a planet from one single dip?

I chose this project because I have a real fondness for both astronomy and AI, and I wanted to see how the two can be combined.

## 2. Why single dips are missed
The usual method looks for a dip that repeats. It folds the light curve on the period, so that all dips lie on top of each other and the
noise averages out. With one dip there is no period, and nothing to fold. The dip has to be recognised by its shape and by how it differs
from everything around it.

I look at M dwarfs: small, cool, red stars. The same planet hides a bigger part of a small star, so the dip is deeper.

## 3. Data
I use 17,284 light curves of M dwarfs from ten TESS sectors, 99 to 108. Every light curve is cleaned, averaged to one point every ten minutes, and
the slow changes of the star are removed. Then it is cut into windows of about seven days.

There are far too few real single transits to learn from. So I take real light curves, with their real noise, and put in artificial planets with a
physical transit model. The size of the dip fits each star's own radius and density. That way I know the correct answer for every example.
The split is by star: no star is in both training and test.

Source: `CLAUDE.md` ("What exists"), `src/transit_hunter/inject.py`, `dataset.py`.

## 4. The network
I call it TransitUNet. It has three parts. An encoder with convolutions finds local shapes and shrinks the window from 1,024 points to 64
tokens. A transformer with four layers then lets every part of the window look at every other part. This matters here: one dip has no second dip to
compare with, so the network has to compare it with the rest of the star's light. A decoder goes back to full length.

There are three outputs: is there a transit in this window, at which points, and a physics head. The physics head estimates the length and
the time of the dip and the size of the planet, and draws the dip again with a transit formula that gradients can flow through.

Why these parts? The convolutions learn the shape of a dip. The transformer compares it with the rest of the week, and the decoder brings back the exact time. "Gradients can flow through" means that the error of the drawn dip can be followed back into the network, so the network learns from it.

[ADIR: Claude wrote the paragraph above. Say it in your own words; this is where the video must show that you understand the network.]

To prepare: read `docs/MODEL_EXPLAINED.md` (every step with a picture, and seven questions to test yourself). Its picture also works on screen.

Source: `src/transit_hunter/model.py`, `docs/superpowers/specs/2026-11-29-model-architecture-design.md`.

## 5. Results against the baselines
I measure one main number: how many of the clear dips are found when only one in a hundred empty windows gives a false alarm. "Clear" means a
signal-to-noise ratio of at least 7.

There are two baselines. The first is a box search, the classical method. The second is AstroNet, a known convolutional network. It got the same
training data as my network, and I tried three versions of it, to be sure that it was not weak by accident.

On 7,000 stars that I had never used before, TransitUNet finds 93.2 percent. The best AstroNet finds 91.8 percent, the box search 67. My lead is 1.4 points, with a 95 percent range of 0.6 to 2.1.
So it is real, but small. On my first test stars it looked like 3.6 points. I had compared about twenty versions on those same stars, and that tends to make the winner look too good. So I tested once more on new stars, with the rule written down first. The lead comes from faint dips, between 6 and 8: there my network finds 51 percent, AstroNet 45, and the
box search 2. For strong dips the two networks do about the same. In false alarms my network has no advantage.

Those transits are artificial. So I also tested real ones: 272 clear single transits that other teams had already found, mostly around stars like the Sun. Here my
network has no measurable lead. For transits up to about nine hours it finds 80 percent, AstroNet 83, and the box search 36. Longer ones are mostly missed, because the
training had almost none. If the network looks a second time, with two points averaged into one, it finds half of the long ones, without new training. On small stars that costs three points, so I
did not use it there. Training with longer artificial transits also cost one to two points on small stars, so the normal training stays. So both networks work on real planets, but my lead over AstroNet is only shown for small stars and artificial planets.

I also removed parts of the network and trained again. Without the transformer it marks the place of the dip less exactly, and a bigger network
without it does not repair that. It also seemed to find about two points less. But on the new stars the difference is only 0.6 points, with a range of minus 0.2 to 1.5. So I cannot show that the transformer finds more dips.
I also checked that it does what it is there for. I mixed up the light curve farther than 12 hours from
the dip. My network then found 10 points fewer dips than in a control where that part only ran backwards. For the network without the transformer it made no difference which of the two I did. The loss for drawing the dip again, and the artificial flares, gave no
benefit that I could measure.

Source: `results/fresh_stars_2026-12-26.md`, `results/model_results_2026-11-29.md`, `results/known_single_transits_2026-12-16.md`, `results/two_scales_2026-12-16.md`,
`results/calibration_2026-12-16.md`, `results/context_use_2026-12-17.md`, notebook section 7.

## 6. What went wrong
**The physics head made detection worse.** Trained together, detection fell from about 91 to 87 percent. The reason was the path of its gradients into the
point-by-point output. I stopped the gradient only there. Detection came back, and the estimates of the length and time of the dip got better as well.
The head had a second fault, which showed only with real planets: it made them more than five times too deep. The network sees every light curve divided by its noise, and nobody told it the noise. So it could not know
the size. When it gives the depth in units of the noise, the size error on my test transits falls from 28 to about 6 percent, and it finds dips just as well.

**The network raised alarms on noise.** This was the open problem in my proposal, and it is solved now. To test the search I turned every light curve upside down. A planet cannot make a bump, so every alarm there is
false. The first version gave 3,230 strong alarms on the upside-down curves of clean stars and only 174 on the real ones. The network had never seen such
noise. I trained again with upside-down noise labelled "no transit": 314 were left, and the detection of clear dips fell by only about one point.

**The baseline did not start.** In small trainings AstroNet often learned nothing. The difference between two light curves shrank to about 0.00001 on its way through the
untrained network. With other starting weights it always learned. Without this check my lead might have come from a broken rival.

For me the hardest parts were choosing the right direction for the project, and the long waiting times for the trainings.

[ADIR: add one sentence: what did you learn from it?]

Source: `docs/AUTO_DECISIONS.md` (4, 10, 13, 15 and 16 Dec), `results/search_2026-12-09.md`, `results/search_2026-12-15.md`,
`results/physics_head_2026-12-17.md`, `results/physics_head_repair_2026-12-17.md`, `results/physics_head_run20_2026-12-19.md`.

## 7. The real search
Fifteen networks searched the light curves. No star was scored by a network that had trained on it. Above the score limit, 173 events were
left. Then came the checks. Is it a known planet or a known binary star? Is the object too big for a planet? Do many stars dim at the same moment? Then it is the
telescope. Do the pixels show that the light is missing on another star? Does the star fade without rhythm in other sectors?

One false alarm surprised me. A passing asteroid lights up the sky next to the star. The software subtracts too much light, and the star seems to dim for a few
hours. Upside-down light curves cannot show this, because asteroids only make dips. In the older sectors this was 22 of the 35 dips that had passed all
other checks. They lie close to the plane of the planets' orbits, where asteroids are.

11 dips on 10 stars pass the automatic checks. After looking at each one by eye, one star looks good and four are unclear.

A score of 0.96 does not mean 96 percent planet: the network learned in a world where every second window has a transit, and in the sky it is about
one in 170. And upside-down noise passes the light-curve checks more often than real dips do, so the list as a whole proves nothing. They are candidates, not discoveries. Another telescope has to confirm them.

I also searched older sectors, 73 to 98: about 32,600 more light curves. By eye, no good new candidate there, four unclear. The best-looking dip was not a planet at all: right after a gap in the data, stray light
made the whole image darker, also where there is no star. Now a check looks for that. Then sectors 25 to 36, 26,500 more: one good dip, which comes back about every 18 days, and four unclear.

Is that a lot or a little? From how common planets are around small stars, all searches together should find about 48 planets with one or two transits.
We found sixteen: fourteen known ones, two of them counted twice because two searches found them, and two good new dips. That is far too few to be bad luck, so I tested my own work.
First, the checks: 80 to 92 percent of artificial planets pass all of them. Second, the already known planets: my estimate promised about 19, and I found 13. Luck could just explain that, but the estimate may be too high, and I found one reason.
I trained the network with at most one dip per window. When two dips fall into the same week, it trusts both less: detection drops from 61 to 39 percent. I tested a cure: showing two dips in one training window out of ten. On test stars, detection next to a second dip rises from 23 to 58 percent, with no clear loss on single dips. On 154 real transits of known planets it rises from 39 to 67. Only my last search, sectors 31 to 36, used this training.
Third, a blind test of the look by eye: no artificial planet was thrown out, but 11 of 20 were called "unclear". One of my unclear dips has since turned out to be a known planet candidate.
What is left may mean that such planets are rarer around these stars than the Kepler numbers say, but I cannot claim that.
[ADIR: the judge in the blind test was a fresh Claude agent, not you: say so. Which explanation do you believe?]

[Do not show star names of candidates.]

Source: `results/candidates_search_2026-12-15_2026-12-15.md`, `results/candidates_search_2026-12-16_older_2026-12-16.md`,
`results/candidates_search_2026-12-17_s85_88_2026-12-17.md`, `results/background_known_2026-12-16.md`, `results/background_ecliptic_2026-12-16.md`,
`results/expected_yield_2026-12-17_all_checks_*.md`, `results/expected_yield_2026-12-20_all_checks_s79_84.md`, `results/sectors_73_78_2026-12-22.md`,
`results/sectors_25_30_2026-12-23.md`, `results/sectors_31_36_2026-12-26.md`, `results/real_vs_injected_2026-12-23.md`, `results/second_dip_2026-12-23.md`, `results/literature_2026-12-24.md`, `results/same_star_copies_2026-12-23.md`, `results/real_neighbours_2026-12-24.md`,
`results/blind_look_2026-12-20.md`, `results/full_chain_2026-12-17.md`, `results/known_planet_yield_2026-12-26.md`,
`results/calibration_2026-12-16.md`.

## 8. Limits, next steps, use of AI
Planets with periods under three days are mostly missed, because their dips are too short for this search. Stars that rotate in about a day are still difficult. One dip
gives only a rough orbital period: on 64 real planets my estimate is typically wrong by a factor of 1.25. The most
useful next step is to give the network the pixel images as a second input, because they show when a dip comes from a neighbour star.

The code was written with the AI tool Claude, which also ran many experiments on its own. Every decision is logged in the repository.
[ADIR: say honestly what you decided, what you checked, and what you would do differently.]

Thank you for watching. The notebook and all the code are public; the link is below the video.

## Before recording
- Run the notebook once yourself on Colab and record the screen for part 5.
- Choose the language. This draft is in simple English; the speaker notes of the proposal deck are in Hebrew.
- Check every number again: results may change until January.
