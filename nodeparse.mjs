import { readFileSync } from 'node:fs';
const m = JSON.parse(readFileSync('model.json', 'utf8'));
console.log('features:', m.features.length);
console.log('trees:', m.trees.length);
m.trees.forEach((t, i) => {
  const L = t.left_child?.sf ?? 'L' + (t.left_child?.leaf_value?.toFixed(4) ?? 'leaf') ?? 'L';
  const R = t.right_child?.sf ?? 'R' + (t.right_child?.leaf_value?.toFixed(4) ?? 'leaf') ?? 'R';
  console.log(i + ' ' + t.split_feature + ' @ ' + t.threshold.toFixed(5) + '  ' + L + ' | ' + R);
});
console.log('countTrees:', m.countTrees);
console.log('countFeatures:', m.countFeatures);
