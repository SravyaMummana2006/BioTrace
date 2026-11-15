import { useRef, useState, type DragEvent } from 'react';
import { UploadCloud } from 'lucide-react';
import type { UploadResponse } from '../api/types';
import { formatBytes } from '../lib/format';

interface FileDropzoneProps {
  file: File | null;
  upload: UploadResponse | null;
  uploading: boolean;
  uploadPercent: number;
  error: string | null;
  disabled?: boolean;
  onSelect: (file: File) => void;
}

export function FileDropzone({
  file,
  upload,
  uploading,
  uploadPercent,
  error,
  disabled,
  onSelect,
}: FileDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const accept = (selected: File | undefined) => {
    if (selected && !disabled) onSelect(selected);
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    accept(event.dataTransfer.files?.[0]);
  };

  return (
    <div>
      <div
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(event) => event.key === 'Enter' && inputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-6 text-center transition-colors ${
          dragging ? 'border-teal bg-teal-light/40' : 'border-border-strong bg-panel hover:bg-hover'
        } ${disabled ? 'cursor-not-allowed opacity-60' : ''}`}
      >
        <UploadCloud className="mb-2 h-6 w-6 text-teal" />
        <div className="text-[12px] font-semibold text-ink-900">
          {file ? file.name : 'Drop a video here or click to select'}
        </div>
        <div className="mt-1 text-[11px] text-ink-500">
          MP4, AVI, MOV, MKV or WEBM · up to 500 MB
        </div>
        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,video/x-msvideo,video/quicktime,video/x-matroska,video/webm,.mp4,.avi,.mov,.mkv,.webm"
          className="hidden"
          disabled={disabled}
          onChange={(event) => {
            accept(event.target.files?.[0]);
            // Allow re-selecting the same file after a completed upload.
            event.target.value = '';
          }}
        />
      </div>

      {uploading && (
        <div className="mt-2">
          <div className="flex justify-between text-[11px] text-ink-500">
            <span>Uploading evidence…</span>
            <span>{uploadPercent}%</span>
          </div>
          <div className="mt-1 h-1.5 overflow-hidden rounded bg-panel">
            <div className="h-full bg-teal transition-all" style={{ width: `${uploadPercent}%` }} />
          </div>
        </div>
      )}

      {upload && !uploading && (
        <div className="mt-2 rounded-md border border-border-subtle bg-panel px-3 py-2 text-[11px] text-ink-500">
          <span className="font-semibold text-ink-700">{upload.file_name}</span> · {formatBytes(upload.size_bytes)}
          <div className="mono mt-0.5 break-all text-ink-400">{upload.video_path}</div>
        </div>
      )}

      {error && <div className="mt-2 text-[11px] font-medium text-alert">{error}</div>}
    </div>
  );
}
