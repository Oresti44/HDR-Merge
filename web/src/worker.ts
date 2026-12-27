// Runs in a background thread, so the page doesn't freeze while Python works.
import { loadPyodide, version } from "pyodide";
import hdrCode from "../../hdr-stacker/hdr.py?raw"; // the same file main.py uses

async function startPython() {
  const python = await loadPyodide({
    indexURL: `https://cdn.jsdelivr.net/pyodide/v${version}/full/`,
  });
  await python.loadPackage(["numpy", "opencv-python"]);
  python.FS.writeFile("hdr.py", hdrCode);
  return python;
}

let ready: ReturnType<typeof startPython> | null = null;

self.onmessage = async ({ data }: MessageEvent<Uint8Array[]>) => {
  try {
    ready ??= startPython();
    const python = await ready;
    python.globals.set("files", python.toPy(data));
    const output = python.runPython("import hdr\nhdr.merge_files(files)");
    const jpeg: Uint8Array = output.toJs();
    output.destroy();
    python.runPython("del files"); // free the memory
    self.postMessage({ jpeg });
  } catch (error) {
    ready = null; // start fresh next time
    // the last line of a Python error is the readable part
    const lines = String(error).trim().split("\n");
    self.postMessage({ error: lines[lines.length - 1] });
  }
};
