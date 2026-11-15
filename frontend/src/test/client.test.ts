import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, api } from '../api/client';

afterEach(() => {
  vi.unstubAllGlobals();
});

function fetchResponse(status: number, body: string): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: '',
    json: async () => JSON.parse(body),
    text: async () => body,
    blob: async () => new Blob([body]),
  } as unknown as Response;
}

type XhrBehavior = (xhr: FakeXhr) => void;
let behavior: XhrBehavior = () => {};

class FakeXhr {
  upload: {
    onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void;
  } = {};
  status = 0;
  statusText = '';
  responseText = '';
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onabort: (() => void) | null = null;
  ontimeout: (() => void) | null = null;
  open = vi.fn();
  setRequestHeader = vi.fn();
  send = () => {
    behavior(this);
  };
}

function stubUpload(handler: XhrBehavior) {
  behavior = handler;
  vi.stubGlobal('XMLHttpRequest', FakeXhr as unknown as typeof XMLHttpRequest);
}

function sampleFile() {
  return new File([new Uint8Array([1, 2, 3])], 'clip.mp4', { type: 'video/mp4' });
}

describe('api error mapping', () => {
  it('uses FastAPI detail strings', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => fetchResponse(404, JSON.stringify({ detail: 'Video file not found' }))),
    );
    await expect(api.getJob('missing')).rejects.toMatchObject({
      status: 404,
      message: 'Video file not found',
    });
  });

  it('flattens validation error arrays', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        fetchResponse(
          422,
          JSON.stringify({ detail: [{ msg: 'field required' }, { msg: 'bad value' }] }),
        ),
      ),
    );
    await expect(api.submitJob('/x', ['rppg'])).rejects.toMatchObject({
      status: 422,
      message: 'field required; bad value',
    });
  });
});

describe('api.uploadVideo', () => {
  it('resolves a stored upload response and reports progress', async () => {
    stubUpload((xhr) => {
      xhr.upload.onprogress?.({ lengthComputable: true, loaded: 50, total: 100 });
      xhr.status = 201;
      xhr.responseText = JSON.stringify({
        video_path: '/p/clip.mp4',
        file_name: 'clip.mp4',
        size_bytes: 3,
        uploaded_at: '',
      });
      xhr.onload?.();
    });

    const progress: number[] = [];
    const result = await api.uploadVideo(sampleFile(), (percent) => progress.push(percent));
    expect(result.video_path).toBe('/p/clip.mp4');
    expect(progress).toEqual([50]);
  });

  it('rejects with a mapped error for HTTP failures', async () => {
    stubUpload((xhr) => {
      xhr.status = 413;
      xhr.responseText = JSON.stringify({ detail: 'too large' });
      xhr.onload?.();
    });
    await expect(api.uploadVideo(sampleFile())).rejects.toMatchObject({
      status: 413,
      message: 'too large',
    });
  });

  it('rejects instead of hanging on a malformed 2xx body', async () => {
    stubUpload((xhr) => {
      xhr.status = 200;
      xhr.responseText = '<html>proxy error</html>';
      xhr.onload?.();
    });
    await expect(api.uploadVideo(sampleFile())).rejects.toBeInstanceOf(ApiError);
  });

  it('rejects on network error', async () => {
    stubUpload((xhr) => xhr.onerror?.());
    await expect(api.uploadVideo(sampleFile())).rejects.toMatchObject({ status: 0 });
  });
});
