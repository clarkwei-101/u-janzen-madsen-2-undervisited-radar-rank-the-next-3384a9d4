Undervisited Radar: Rank the Next Roblox Breakout

Usage:

    MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts

The program reads the single `.in` file from the input directory and writes
the ranked list of game ids into the output directory, named after the input
file with `.in` replaced by `.out`.

A week whose platform drift is at most 1.075 is answered with an empty list.
Otherwise the eligible games (under 25,000 total visits) are ranked by a
gradient-boosted tree fitted on the practice snapshots and their breakouts,
and up to ten of the highest-scoring games are listed.

The entry reads only from the repository and its environment: it does not use
a network, an API, a package, or anything outside the repository.

