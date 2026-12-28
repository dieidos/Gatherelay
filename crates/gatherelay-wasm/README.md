# gatherelay-wasm

The Gatherelay world, one tick at a time, for the browser and for Workers. It wraps `gatherelay::play` and carries no rule
of its own. It is not published on npm: build it from this repository.

```bash
wasm-pack build crates/gatherelay-wasm --release --target web --out-dir pkg
```

```js
import init, { WasmGame, cells, verdict } from "./pkg/gatherelay_wasm.js";

await init();
const game = new WasmGame("C1", "11");          // seeds cross as decimal strings (u64)
const [me, mate] = JSON.parse(game.observe_both()); // each seat's local view
JSON.parse(game.run_plans(JSON.stringify([["right", "harvest"], ["left", "left"]])));
JSON.parse(game.score());                       // raw counts and the verdict
```

A cross-language golden holds Rust, wasm and Python to the same bytes:

```bash
wasm-pack build crates/gatherelay-wasm --release --target nodejs --out-dir pkg-node
cargo run -q -p gatherelay --example play_golden | node crates/gatherelay-wasm/golden.mjs
```
