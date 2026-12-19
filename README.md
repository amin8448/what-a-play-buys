# What a play buys

Video: https://youtu.be/8U47AF0Dg0c

## What I did

I used the ten Liga ACB games in the SkillCorner open data. For every shot, I looked at the actions before it, like a pick, a handoff or a drive. Then I measured the space the shooter had at the catch, which shot he took, and what that shot was worth.

Sample: 10 games, 1,237 usable shots, 1,130 half-court shots valued, 494 shots after a catch.

## Why

Play-type numbers tell a coach how many points a play scores. They do not show how the play gets there. I think shot quality starts before the shot, with the space a play creates at the catch.

Earlier tracking work shows how movement creates open shots (D'Amour et al. 2015, Lucey et al. 2014), values pick coverages (McIntyre et al. 2016), studies how corner threes are generated (Pelechrinis and Goldsberry 2021) and how shots are allocated (Sandholtz et al. 2020). I found no open, reproducible work that links the labeled action to the space at the catch and the shot taken.

## How

SkillCorner labels the actions, and I join them into one chain for each shot. From the tracking data I measure the distance to the nearest defender at the catch. I call that the catch gap. After the catch it is a race. Either a defender gets within five feet, or the shot goes up first. One model links the catch gap to the shot taken, and a second model values that shot.

Pick and kick-out: the shooter was in no tracked action, and a pick happened earlier in the chance. About half of these shots come one pass after the pick. On about 3 in 10 the last pass comes from someone other than the pick's two players.

The 5 ft radius was chosen by balanced accuracy against SkillCorner's contestLevel.

The value of a play is split into shot mix and openness following Kitagawa (1955).

## Results

On threes after a pick and kick-out, the nearest defender is a median of 12.7 ft away at the catch. After a handoff, the median is 8.2 ft. Part of that is the handoff itself, because the catch happens at the exchange. 66% of pick and kick-out threes go up with no defender within five feet. For handoffs it is 38%.

Space also goes with the shot choice. Each extra foot of space multiplies the odds of a three by 1.44, and by 1.32 when I control for distance to the basket. On games it has not seen, the model tells threes from other shots with an AUC of 0.855.

The value of these shots is close across plays, from 0.97 to 1.11 points per shot. Putbacks after an offensive rebound are outside that range, at 1.24. After adjusting for the 44 comparisons, no other play differs clearly from the half-court average. Plays differ more in how they get the shot than in what it is worth.

![Figure 1](reports/figures/readme_1.png)

*Figure 1. Left: median nearest-defender distance before half-court threes. Dots mark median catches. Right: spline logistic model with 95% bands. Dots are observed terciles.*

![Figure 2](reports/figures/value_decomposition.png)

*Figure 2. Value by chain against the half-court average, 95% bootstrap intervals. Bars sum to the dot.*

[Animation](reports/figures/animations/pick_kick.gif) of a typical pick and kick-out.

## Limits

It is ten games, and value is counted per shot, so turnovers are not charged to a play.

445 of 1,575 usable half-court chances end without a valued shot, 186 of them turnovers. They are charged to no chain.

For 14 of the 28 handoff receivers the catch is the handoff exchange, so their catch gap is the gap at the exchange (`reports/design_05_components.md`, section D).

The other 14 are still caught about 3 ft tighter than pick and kick-outs.

My make model predicts makes less well than SkillCorner's shotQuality (Brier 0.235 against 0.219). I keep it because it is built from the catch gap, so value can be split into shot mix and openness.

All results are associations.

## Open source and how to use it

For a coach, this shows which actions get a shooter open, not only which ones score. Everything is open source under the MIT licence. One command takes any game in the SkillCorner format and writes six tables with the chain, the space and the value of every shot. One script rebuilds every number and figure.

```
uv run analytics-cup data/opendata-basketball/data/matches/191313 --cache data/cache --data-root data/opendata-basketball/data
```

Columns, units and sources: `docs/output_columns.md`.

The same steps are available as Python functions in `analytics_cup.api`.

Libraries, versions and licences: `docs/dependencies.md`.

## Reproduce

Requires uv and git-lfs.

```
git clone https://github.com/amin8448/what-a-play-buys
cd what-a-play-buys
git lfs install
git clone https://github.com/SkillCorner/opendata-basketball data/opendata-basketball
git -C data/opendata-basketball checkout 4bbed2e
uv sync --frozen
uv run python scripts/run_all.py
uv run pytest
```

The reports, figures and value model rebuild byte for byte.

## References

- D'Amour, A. et al. (2015). Move or die: how ball movement creates open shots in the NBA. MIT Sloan Sports Analytics Conference.
- Kitagawa, E. M. (1955). Components of a difference between two rates. Journal of the American Statistical Association 50, 1168-1194.
- Lucey, P. et al. (2014). How to get an open shot: analyzing team movement in basketball using tracking data. MIT Sloan Sports Analytics Conference.
- McIntyre, A. et al. (2016). Recognizing and analyzing ball screen defense in the NBA. MIT Sloan Sports Analytics Conference.
- Pelechrinis, K. and Goldsberry, K. (2021). The anatomy of corner 3s in the NBA: what makes them efficient, how are they generated and how can defenses respond? arXiv:2105.12785.
- Sandholtz, N. et al. (2020). Measuring spatial allocative efficiency in basketball. Journal of Quantitative Analysis in Sports 16(4), 271-289.
