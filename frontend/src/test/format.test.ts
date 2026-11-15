import { describe, expect, it } from 'vitest';
import { basename, displayFileName } from '../lib/format';

describe('displayFileName', () => {
  it('strips the internal upload uuid prefix', () => {
    expect(displayFileName('6590ef44f866_clip.mp4')).toBe('clip.mp4');
  });

  it('keeps ordinary file names unchanged', () => {
    expect(displayFileName('interview.mov')).toBe('interview.mov');
  });

  it('handles missing names', () => {
    expect(displayFileName(null)).toBe('unknown_media');
    expect(displayFileName('')).toBe('unknown_media');
  });
});

describe('basename', () => {
  it('extracts the final path segment for posix and windows paths', () => {
    expect(basename('/tmp/uploads/clip.mp4')).toBe('clip.mp4');
    expect(basename('C:\\videos\\clip.mp4')).toBe('clip.mp4');
  });
});
