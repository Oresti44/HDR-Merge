import { useEffect, useRef, useState } from "react";

export default function App() {
  const [files, setFiles] = useState<File[]>([]);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState("");
  const worker = useRef<Worker | null>(null);

  // start the background thread once, when the page opens
  useEffect(() => {
    const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    w.onmessage = ({ data }) => {
      if (data.jpeg) {
        setResult(URL.createObjectURL(new Blob([data.jpeg], { type: "image/jpeg" })));
        setStatus("Done");
      } else {
        setStatus(data.error);
      }
      setBusy(false);
    };
    w.onerror = () => {
      setStatus("Something went wrong. Reload the page and try again.");
      setBusy(false);
    };
    worker.current = w;
    return () => w.terminate();
  }, []);

  async function merge() {
    setBusy(true);
    setResult("");
    setStatus("Merging… the first time takes longer, because Python has to download.");
    const buffers = await Promise.all(files.map((f) => f.arrayBuffer()));
    worker.current!.postMessage(buffers.map((b) => new Uint8Array(b)));
  }

  const rightCount = files.length >= 3 && files.length <= 5;

  return (
    <main>
      <h1>HDR Merge</h1>
      <p>Choose 3 to 5 photos of the same scene with different exposures. They never leave your device.</p>

      <input
        type="file"
        multiple
        accept="image/jpeg,image/png"
        disabled={busy}
        onChange={(e) => {
          setFiles(Array.from(e.target.files ?? []));
          setResult("");
          setStatus("");
        }}
      />
      <button onClick={merge} disabled={busy || !rightCount}>Merge</button>

      {files.length > 0 && !rightCount && <p>You picked {files.length}. Pick 3 to 5.</p>}
      <p>{status}</p>

      {result && (
        <>
          <img src={result} alt="Merged HDR result" />
          <a href={result} download="hdr.jpg">Download</a>
        </>
      )}
    </main>
  );
}
