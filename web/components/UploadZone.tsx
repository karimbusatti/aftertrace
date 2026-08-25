"use client";

import { useCallback, useEffect, useRef, useState } from "react";

interface UploadZoneProps {
  onFileSelect: (file: File) => void;
  /**
   * The currently selected file, owned by the parent. Displaying from this
   * rather than local state means clearing it upstream (e.g. after the trace
   * is destroyed) actually clears what the user sees.
   */
  file: File | null;
  disabled?: boolean;
  error?: string | null;
}

export function UploadZone({
  onFileSelect,
  file,
  disabled,
  error,
}: UploadZoneProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);

  // Release any probe URL still outstanding when this unmounts.
  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  /** Read the clip's dimensions locally so we can warn before a slow upload. */
  const inspectFile = useCallback((file: File) => {
    setNotice(null);

    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }

    let url: string;
    try {
      url = URL.createObjectURL(file);
    } catch {
      return; // probe is best-effort
    }
    objectUrlRef.current = url;

    const release = () => {
      if (objectUrlRef.current === url) {
        URL.revokeObjectURL(url);
        objectUrlRef.current = null;
      }
    };

    const v = document.createElement("video");
    v.preload = "metadata";
    v.onloadedmetadata = () => {
      const longest = Math.max(v.videoWidth, v.videoHeight);
      const dur = v.duration || 0;
      const sizeMB = file.size / (1024 * 1024);
      const bits: string[] = [];
      if (longest >= 2000) bits.push("4K");
      else if (longest >= 1400) bits.push("1080p+");
      if (dur >= 15) bits.push(`${Math.round(dur)}s`);
      if (bits.length) {
        setNotice(
          `${bits.join(" · ")}, ${sizeMB.toFixed(0)}MB. Larger clips take proportionally longer to render.`
        );
      }
      release();
    };
    v.onerror = release;
    v.src = url;
  }, []);

  const accept = useCallback(
    (candidate: File | undefined) => {
      if (!candidate || !candidate.type.startsWith("video/")) return;
      inspectFile(candidate);
      onFileSelect(candidate);
    },
    [inspectFile, onFileSelect]
  );

  // Clear the local probe notice when the parent drops the selection.
  useEffect(() => {
    if (!file) setNotice(null);
  }, [file]);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      if (disabled) return;
      accept(e.dataTransfer.files[0]);
    },
    [disabled, accept]
  );

  return (
    <div>
      {/*
        A label wrapping a real file input: keyboard reachable, announced by
        screen readers, and activated by Enter/Space with no JS shim.
      */}
      <label
        htmlFor="video-upload-input"
        onDrop={handleDrop}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setIsDragging(false);
        }}
        className={`
          relative flex min-h-[8.5rem] cursor-pointer flex-col justify-end
          border border-dashed p-6 transition-colors duration-200
          focus-within:outline focus-within:outline-2 focus-within:outline-white
          md:min-h-[11rem]
          ${disabled ? "cursor-not-allowed opacity-40" : ""}
          ${isDragging ? "border-white bg-surface" : "border-line hover:border-white/40"}
          ${error ? "border-alert" : ""}
        `}
      >
        <input
          ref={inputRef}
          id="video-upload-input"
          type="file"
          accept="video/*"
          onChange={(e) => accept(e.target.files?.[0])}
          className="sr-only"
          disabled={disabled}
        />

        {file ? (
          <>
            <p className="meta-label">Selected</p>
            <p className="mt-3 truncate font-mono text-sm">{file.name}</p>
            <p className="meta mt-2">Choose another</p>
          </>
        ) : (
          <>
            <p className="meta-label">Source</p>
            <p className="mt-3 text-xl tracking-tightest md:text-2xl">
              Drop a clip, or browse
            </p>
            <p className="meta mt-2">Up to 4K · up to 60 seconds</p>
          </>
        )}
      </label>

      {notice && !error && (
        <p className="meta mt-3 leading-relaxed text-grey-1">{notice}</p>
      )}

      {error && (
        <p className="mt-3 text-sm leading-relaxed text-alert">{error}</p>
      )}
    </div>
  );
}
