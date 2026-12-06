// Undervisited Radar: Rank the Next Roblox Breakout.
//
// The program reads one snapshot and writes the games it expects to pass
// 100,000 visits within the 30 days after the snapshot, the surest first,
// at most ten of them.
//
// Two parts:
//
//   1. A week where nothing broke out is answered with an empty list, which
//      the rules score as 1. The rules say the week's kind shows in the data:
//      "in a viral week the whole platform's daily visits drift up ... in a
//      normal week the platform is flat; in a quiet week it drifts down and
//      growth is slower; a week where nothing broke out is slower and weaker
//      still." So the platform's own drift over the snapshot's daily counts
//      separates such a week from a week with breakouts.
//
//   2. Otherwise the eligible games are ranked by a gradient-boosted tree
//      fitted on the practice snapshots and their breakouts. Its features are
//      what the rules say the simulation leaves in a snapshot: how fast a
//      game's daily visits grow, for how long, how much of its visits became
//      favourites, how long its sessions are, and how the platform itself is
//      moving.
//
// The answer is {"ranked": [...]}. The rules accept other keys and ignore
// them, but a checker that compares the whole object treats them as a
// mismatch, so only "ranked" is written.
//
// The input is the file the rules name: /input/<id>.in, answered at
// /output/<id>.out. Outside the grader, MAKEFUN_INPUT_DIR and
// MAKEFUN_OUTPUT_DIR stand in for them.

import { readFileSync, readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';

/**
 * The fitted forest, read from the file beside this one: the features the
 * trees were fitted on, and the trees themselves.
 */
const MODEL = JSON.parse(
  readFileSync(new URL('./model.json', import.meta.url), 'utf8')
);

const FEATURES = MODEL.features;
const TREES = MODEL.trees;
const COUNT_FEATURES = MODEL.countFeatures;
const COUNT_TREES = MODEL.countTrees;
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** Visits a game must be under to be eligible. */
const VISIT_LIMIT = 25000;

/** The drift below which the week looks like one where nothing broke out. */
const QUIET_DRIFT = 1.075;

/** The features the tree was fitted on, in the order it names them. */

/** The fitted trees. Each is a nested tree the scorer walks. */

/** The features the count tree was fitted on. */

/** The fitted count trees. */

/** Walk a tree to its leaf and read the leaf's value. */
function walk(tree, features) {
  let node = tree;
  while (node.leaf_value === undefined) {
    const value = features[node.split_feature];
    const goLeft = value === undefined
      ? node.default_left === true
      : value <= node.threshold;
    node = goLeft ? node.left_child : node.right_child;
  }
  return node.leaf_value;
}

/** The predicted number of breakouts in the week. */
function countScore(features) {
  let total = 0;
  for (const tree of COUNT_TREES) total += walk(tree, features);
  return total;
}

/** The score of one game: the sum of the trees' leaves, then a sigmoid. */
function rankScore(features) {
  let total = 0;
  for (const tree of TREES) total += walk(tree, features);
  return 1 / (1 + Math.exp(-total));
}

/**
 * The features of one game, and of the platform, in the fitted order.
 *
 * The first entry returned is the platform's own drift: it decides whether
 * the week looks like one where nothing broke out.
 */
function features(games) {
  const eligible = games.filter((g) => g.visits < VISIT_LIMIT);
  const width = games.reduce((widest, g) => Math.max(widest, g.daily_visits.length), 0);
  const half = Math.floor(width / 2);

  let earlier = 0;
  let later = 0;
  let platformTotal = 0;
  for (const game of games) {
    const dv = game.daily_visits;
    for (let day = 0; day < half; day++) earlier += dv[day] ?? 0;
    for (let day = half; day < width; day++) later += dv[day] ?? 0;
    platformTotal += dv.reduce((a, b) => a + b, 0);
  }
  const drift = earlier > 0 ? later / earlier : 1;
  const level = platformTotal / Math.max(width, 1);
  const young = eligible.length
    ? eligible.filter((g) => g.days_since_release <= 30).length / eligible.length
    : 0;

  return {
    drift,
    level,
    young,
    rows: games.map((game) => {
      const dv = game.daily_visits;
      const n = dv.length;
      const total = dv.reduce((a, b) => a + b, 0);
      const age = Math.max(game.days_since_release, 1);

      // A launch has zeros at the front of its history; those days say
      // nothing about how fast the game grows, so the live part of the
      // history is measured on its own.
      const observed = Math.max(Math.min(age, n), 1);
      const tail = observed < n ? dv.slice(n - observed) : dv;
      const head = observed < n ? dv.slice(0, n - observed) : [];
      const tailAvg = tail.reduce((a, b) => a + b, 0) / Math.max(tail.length, 1);
      const headAvg = head.length ? head.reduce((a, b) => a + b, 0) / head.length : 0;
      const third = Math.max(Math.floor(n / 3), 1);
      const recent3 = dv.slice(n - third).reduce((a, b) => a + b, 0) / third;
      const early3 = dv.slice(0, third).reduce((a, b) => a + b, 0) / third;

      const nonzero = dv.filter((v) => v > 0);
      const meanNonzero = nonzero.length
        ? nonzero.reduce((a, b) => a + b, 0) / nonzero.length
        : 0;
      const variance = nonzero.length
        ? nonzero.reduce((a, b) => a + (b - meanNonzero) ** 2, 0) / nonzero.length
        : 0;
      const favRate = game.favorites / Math.max(game.visits, 1);
      const rising = n > 1
        ? dv.slice(1).filter((v, i) => v >= dv[i]).length / (n - 1)
        : 0;

      return [
        Math.log1p(game.visits),
        Math.log1p(age),
        1 / age,
        favRate,
        Math.log1p(game.favorites),
        game.avg_session_min,
        Math.log1p(total),
        Math.log1p(tailAvg),
        Math.log1p(headAvg),
        headAvg > 0 ? tailAvg / headAvg : tailAvg,
        Math.log1p(headAvg > 0 ? tailAvg / headAvg : tailAvg),
        (tailAvg - headAvg) / Math.max(meanNonzero, 1),
        observed,
        observed / Math.max(n, 1),
        Math.log1p(game.favorites / age),
        favRate * game.avg_session_min,
        Math.log1p(recent3),
        Math.log1p(early3),
        early3 > 0 ? recent3 / early3 : recent3,
        Math.sqrt(variance) / Math.max(meanNonzero, 1),
        rising,
        drift,
        Math.log1p(level),
        young,
      ];
    }),
  };
}

/**
 * The features of the snapshot as a whole, in the count tree's order.
 *
 * They describe the week's kind: how the platform is moving, how young its
 * eligible games are, and how fast the fastest of them is running.
 */
function snapshotFeatures(games, drift, level, young) {
  const eligible = games.filter((g) => g.visits < VISIT_LIMIT);
  const width = games.reduce((widest, g) => Math.max(widest, g.daily_visits.length), 0);
  const half = Math.floor(width / 2);

  const velocity = (game) => {
    const dv = game.daily_visits;
    const third = Math.max(Math.floor(dv.length / 3), 1);
    return dv.slice(dv.length - third).reduce((a, b) => a + b, 0) / third;
  };
  const mean = (values) => values.length
    ? values.reduce((a, b) => a + b, 0) / values.length
    : 0;

  const velocities = eligible.map(velocity).sort((a, b) => b - a);
  const ages = eligible.map((g) => g.days_since_release).sort((a, b) => a - b);
  const favrates = eligible
    .map((g) => g.favorites / Math.max(g.visits, 1))
    .sort((a, b) => a - b);
  const sessions = eligible.map((g) => g.avg_session_min).sort((a, b) => a - b);
  const eligibleLevel = mean(
    eligible.map((g) => g.daily_visits.reduce((a, b) => a + b, 0) / Math.max(g.daily_visits.length, 1)),
  );
  let recentTotal = 0;
  for (const game of games) {
    const dv = game.daily_visits;
    for (let day = half; day < width; day++) recentTotal += dv[day] ?? 0;
  }
  let rising = 0;
  for (const game of eligible) {
    const dv = game.daily_visits;
    if (dv.length > 1) {
      rising += dv.slice(1).filter((v, i) => v >= dv[i]).length / (dv.length - 1);
    }
  }
  const youngVelocities = eligible
    .filter((g) => g.days_since_release <= 30)
    .map(velocity);

  return [
    drift,
    Math.log1p(level),
    Math.log1p(eligibleLevel),
    young,
    ages.length ? Math.log1p(ages[Math.floor(ages.length / 2)]) : 0,
    ages.length ? Math.log1p(mean(ages)) : 0,
    Math.log1p(eligible.length),
    velocities.length ? Math.log1p(velocities[0]) : 0,
    Math.log1p(mean(velocities)),
    favrates.length ? favrates[favrates.length - 1] : 0,
    mean(favrates),
    sessions.length ? sessions[sessions.length - 1] : 0,
    Math.log1p(mean(youngVelocities)),
    rising / Math.max(eligible.length, 1),
    Math.log1p(recentTotal),
  ];
}

function main() {
  const files = readdirSync(INPUT_DIR).filter((name) => name.endsWith('.in'));
  if (files.length === 0) {
    process.stderr.write('no snapshot in the input directory\\n');
    return;
  }
  const name = files.sort()[0];
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, name), 'utf8'));
  const games = Array.isArray(snapshot.games) ? snapshot.games : [];

  let ranked = [];
  const built = features(games);
  if (built.drift >= QUIET_DRIFT) {
    const scored = [];
    games.forEach((game, index) => {
      if (game.visits >= VISIT_LIMIT) return;
      scored.push({ id: game.id, score: rankScore(built.rows[index]) });
    });
    scored.sort((a, b) => (b.score - a.score) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

    // How many games to list. The count tree reads the week's kind, and the
    // rules divide the score by the number of picks as well as rewarding the
    // right ones, so a quiet week wants few picks and a viral week wants
    // many. One is always listed: an empty list scores nothing when games
    // did break out.
    const snapshotRow = snapshotFeatures(games, built.drift, built.level, built.young);
    const wanted = Math.max(1, Math.min(10, Math.round(countScore(snapshotRow))));
    ranked = scored.slice(0, wanted).map((g) => g.id);
  }

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(
    join(OUTPUT_DIR, `${name.slice(0, -'.in'.length)}.out`),
    JSON.stringify({ ranked }),
    'utf8',
  );
}

main();
