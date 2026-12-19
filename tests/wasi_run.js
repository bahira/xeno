// Run a wasm32-wasi module under node's WASI implementation.
//
//   node tests/wasi_run.js <module.wasm> <arg...>
//
// The current directory is preopened as "." so relative paths passed as argv
// resolve inside the guest, argv[0] is the module name, and the guest's exit
// code becomes node's. This lets the same Python drivers run a native build
// and the wasm build of the same C tool.
const { WASI } = require("node:wasi");
const fs = require("node:fs");
const path = require("node:path");

const [wasmPath, ...args] = process.argv.slice(2);
if (!wasmPath) {
  console.error("usage: node tests/wasi_run.js <module.wasm> <arg...>");
  process.exit(2);
}
const wasi = new WASI({
  version: "preview1",
  args: [path.basename(wasmPath), ...args],
  env: {},
  preopens: { ".": process.cwd() },
});
const module_ = new WebAssembly.Module(fs.readFileSync(wasmPath));
const instance = new WebAssembly.Instance(module_, wasi.getImportObject());
process.exitCode = wasi.start(instance);
