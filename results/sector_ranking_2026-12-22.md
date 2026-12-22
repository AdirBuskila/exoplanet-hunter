# Which older sectors are worth searching? - 2026-12-22

AI-assisted (Claude), daily task. Script: `scripts/56_sector_ranking.py`. No light curve of sectors 1-72 was looked at for this table.

**Answer.** Sectors 1-60 are much richer than 73-78. Searching all of 1-72 should find very roughly 119 planets with one or two transits, against 20.7 in everything searched so far (73-109).
Best per light curve: sectors 25-30.

| sectors | light curves of M dwarfs | of these brighter than magnitude 13 | typical magnitude | expected planets with 1-2 transits | per 1,000 light curves |
|---|---|---|---|---|---|
| 1-6 | 15,700 | 8,520 | 12.9 | 11.1 | 0.71 |
| 7-12 | 17,613 | 8,167 | 13.1 | 10.2 | 0.58 |
| 13-18 | 20,633 | 11,853 | 12.8 | 12.5 | 0.61 |
| 19-24 | 20,060 | 11,487 | 12.8 | 12.2 | 0.61 |
| 25-30 | 14,687 | 8,867 | 12.7 | 11.2 | 0.76 |
| 31-36 | 13,033 | 7,720 | 12.8 | 8.7 | 0.67 |
| 37-42 | 17,927 | 8,807 | 13.0 | 12.1 | 0.67 |
| 43-48 | 20,560 | 9,607 | 13.1 | 11.6 | 0.56 |
| 49-54 | 21,960 | 10,053 | 13.2 | 10.3 | 0.47 |
| 55-60 | 12,540 | 5,540 | 13.2 | 8.4 | 0.67 |
| 61-66 | 8,707 | 3,813 | 13.3 | 5.8 | 0.66 |
| 67-72 | 11,167 | 3,127 | 14.2 | 5.1 | 0.45 |

## How it was estimated
- From the star lists alone, with a random 15% of the stars, scaled up. Each star borrows the noise and usable share of a random, equally bright star from the sectors already searched. The rest is the calculation of script 33.
- **Check on the six searches already done**, each predicted from the other five with the full star lists: 18.5 planets in total, against 20.7 with the real noise. Five of six agree within 0.6. Sectors 85-88 came out at 2.7 instead of 5.9: about half of
  the gap is their lower score cut (0.93), part of the rest their lower noise. With the 15% sample the total is 19.3. So one block can be wrong by a factor of 2; the ranking between similar blocks is not certain.

## Reading
- **"Expected" does not mean "new".** Other teams have searched these sectors for years, so most of what we find there should already be listed. Fewer new candidates per find than in new sectors.
- What it does give is a much stronger test of the open question: we find about half the planets we should (10 of 20.7).
- It corrects the impression after sectors 73-78 that going back is not worth it. Those sectors, and 70-72, are the poor exception (few and faint M dwarfs).
- Blocks count a star seen in several blocks again, and a planet with one transit in each of two blocks counts in both. The total is therefore not a number of different planets.
