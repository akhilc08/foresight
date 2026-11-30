// Sample N random teams from Showdown's own generator and dump every set (species, level, ability, item, moves).
// usage: node engine/gen_randsets.js gen8randombattle 20000 > engine/randsets_gen8.json
const {Teams, Dex} = require('../pokemon-showdown/dist/sim');
const fmt = process.argv[2] || 'gen8randombattle', n = +(process.argv[3] || 20000);
const id = s => Dex.toID(s);
const out = {};
for (let i = 0; i < n; i++) {
  for (const s of Teams.generate(fmt)) {
    const sp = id(s.species);
    (out[sp] = out[sp] || []).push([s.level, id(s.ability), id(s.item), s.moves.map(id).sort(), id(s.teraType || '')]);
  }
}
process.stdout.write(JSON.stringify(out));
