// 🔁 THE CROSS-LANGUAGE GOLDEN — the wasm side. Plays the walk of
// `crates/gatherelay/examples/play_golden.rs` through the wasm package and
// compares, byte for byte, with what the native example printed (read on stdin).
//
//   cargo run -q -p gatherelay --example play_golden | node crates/gatherelay-wasm/golden.mjs
//
// Exit 0 when every cell matches; 1 with the first differing cell otherwise.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
const require = createRequire(import.meta.url);
const g = require("./pkg-node/gatherelay_wasm.js");

const TICKS = 120, SEED = "11";
const native = readFileSync(0, "utf8").trim().split("\n");
const cells = JSON.parse(g.cells()).map((c) => c.id);
if (native.length !== cells.length) {
  console.error(`expected ${cells.length} native replays, got ${native.length}`);
  process.exit(1);
}
cells.forEach((id, i) => {
  const game = new g.WasmGame(id, SEED);
  for (let t = 0; t < TICKS && !game.done(); t++) {
    const [s0, s1] = JSON.parse(game.observe_both());
    const out = JSON.parse(game.step(s0.legal[t % s0.legal.length], s1.legal[(t + 1) % s1.legal.length]));
    if (!out.ok) { console.error(`${id}: the walk was refused`, out); process.exit(1); }
  }
  if (game.replay() !== native[i]) {
    console.error(`${id}: wasm and native replays DIFFER`);
    process.exit(1);
  }
  console.log(`${id}: identical (${native[i].length} bytes)`);
});
