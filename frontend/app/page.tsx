"use client";

import { useRef, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const WELCOME_TEXT =
  "Welcome! Ask a question about your documents, or add a new one below.";

export default function Home() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(WELCOME_TEXT);
  const [asking, setAsking] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");

  const canSend = question.trim().length > 0 && !asking;

  async function askQuestion() {
    if (!canSend) return;
    const q = question.trim();
    setAsking(true);
    setAnswer("Thinking...");
    try {
      const res = await fetch(`${API_URL}/api/v1/query/`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ q }),
      });
      if (!res.ok) throw new Error(`Server responded with ${res.status}`);
      const data = await res.json();
      setAnswer(data.response);
    } catch {
      setAnswer("Could not reach the server. Is the API running?");
    } finally {
      setAsking(false);
    }
  }

  function handleFilesPicked(e: React.ChangeEvent<HTMLInputElement>) {
    const picked = Array.from(e.target.files ?? []);
    const mdFiles = picked.filter((f) => f.name.endsWith(".md"));
    setSelectedFiles(mdFiles);
    setUploadStatus(
      picked.length > mdFiles.length
        ? "Skipped non-.md files — only .md files are allowed"
        : ""
    );
  }

  async function uploadFiles() {
    if (selectedFiles.length === 0 || uploading) return;
    setUploading(true);
    const results: string[] = [];
    // Files are sent one after another, not in parallel.
    for (const [i, file] of selectedFiles.entries()) {
      setUploadStatus(`Uploading ${file.name} (${i + 1}/${selectedFiles.length})...`);
      try {
        const form = new FormData();
        form.append("file", file);
        const res = await fetch(`${API_URL}/api/v1/ingest/`, {
          method: "POST",
          body: form,
        });
        if (!res.ok) throw new Error(`Server responded with ${res.status}`);
        const data = await res.json();
        results.push(
          data.duplicate
            ? `${data.fileName}: already ingested`
            : `${data.fileName}: ingested`
        );
      } catch {
        results.push(`${file.name}: upload failed`);
      }
    }
    setUploadStatus(results.join(" | "));
    setSelectedFiles([]);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setUploading(false);
  }

  return (
    <div className="flex flex-1 flex-col items-center bg-[radial-gradient(ellipse_120%_90%_at_50%_60%,#131a3d_0%,#0b102c_45%,#04060e_100%)] px-6 pt-[10vh] font-sans text-zinc-300">
      <h1 className="text-center text-5xl font-normal tracking-tight text-zinc-300 sm:text-6xl">
        Ask your documents.
      </h1>

      {/* Response readout */}
      <div className="mt-14 w-full max-w-3xl rounded-[2rem] bg-gradient-to-b from-white/10 to-white/5 px-10 py-6 text-center text-lg text-zinc-300 shadow-lg whitespace-pre-wrap">
        {answer}
      </div>

      {/* Question input + send */}
      <div className="mt-8 flex w-full max-w-3xl items-center rounded-full bg-white/5 pl-10 pr-3 shadow-lg focus-within:bg-white/10">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") askQuestion();
          }}
          placeholder="Ask a question"
          disabled={asking}
          className="flex-1 bg-transparent py-6 text-lg text-zinc-200 outline-none placeholder:text-zinc-500 disabled:opacity-60"
        />
        <button
          onClick={askQuestion}
          disabled={!canSend}
          title="Send"
          className="flex h-12 w-12 items-center justify-center rounded-full bg-white/10 text-xl text-zinc-200 transition-colors enabled:hover:bg-white/20 disabled:opacity-30"
        >
          &#10148;
        </button>
      </div>

      {/* Document upload */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".md"
        multiple
        onChange={handleFilesPicked}
        className="hidden"
      />
      <div className="mt-10 flex items-center gap-3">
        <button
          onClick={() => fileInputRef.current?.click()}
          disabled={uploading}
          className="flex items-center gap-3 rounded-full bg-white/10 px-7 py-4 text-lg text-zinc-200 shadow-lg transition-colors enabled:hover:bg-white/15 disabled:opacity-60"
        >
          <span className="text-2xl leading-none">+</span>
          Add documents
        </button>
        <button
          onClick={uploadFiles}
          disabled={selectedFiles.length === 0 || uploading}
          title={
            selectedFiles.length > 0
              ? `Upload ${selectedFiles.length} file(s)`
              : "Pick files first"
          }
          className="flex h-14 w-14 items-center justify-center rounded-full bg-white/10 text-2xl text-zinc-200 shadow-lg transition-colors enabled:hover:bg-white/15 disabled:opacity-30"
        >
          &#10003;
        </button>
      </div>
      <p className="mt-4 min-h-6 max-w-3xl text-center text-sm text-zinc-400">
        {selectedFiles.length > 0 && !uploading
          ? `Selected: ${selectedFiles.map((f) => f.name).join(", ")} — press the check to upload`
          : uploadStatus}
      </p>

      <span className="pointer-events-none fixed bottom-10 right-12 text-4xl text-zinc-500">
        &#10022;
      </span>
    </div>
  );
}
