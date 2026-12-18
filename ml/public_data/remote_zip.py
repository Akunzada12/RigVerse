"""Read single files out of a ZIP archive on a web server, without downloading the whole archive.

A ZIP file keeps its table of contents at the end. With HTTP "Range" requests we can ask the server
for just those bytes, then for the bytes of one video at a time. Python's zipfile module does the
rest, because RemoteFile below behaves like an ordinary file opened in binary mode.

    archive, remote = open_remote_zip("https://example.org/data.zip")
    print(archive.namelist())
    video_bytes = archive.read("RGB/a3_s1_t1_color.avi")
    print(remote.bytes_downloaded, "of", remote.size, "bytes were downloaded")
"""
import http.client
import io
import time
import urllib.error
import urllib.request
import zipfile

USER_AGENT = "RigVerse-dataset-reader/1.0 (Python urllib)"


class RangeNotSupported(RuntimeError):
    """The server ignores Range requests, so partial reading is impossible."""


class RemoteFile(io.RawIOBase):
    """A read-only, seekable file whose bytes are fetched on demand with HTTP Range requests."""

    def __init__(self, url, block_size=1 << 20, retries=4, timeout=60):
        super().__init__()
        self.url, self.block_size, self.retries, self.timeout = url, block_size, retries, timeout
        self.position = 0
        self.bytes_downloaded = 0
        self._block_start, self._block = -1, b""
        self.size = self._probe_size()

    # -- HTTP helpers ------------------------------------------------------------------------
    def _request(self, start, end):
        """Bytes start..end (inclusive), retrying on network errors with a growing pause."""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                            "User-Agent": USER_AGENT})
        for attempt in range(1, self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    if response.status != 206:
                        raise RangeNotSupported(f"{self.url} answered {response.status}, not 206 Partial Content")
                    data = response.read()
                    if len(data) != end - start + 1:
                        raise ConnectionError(f"got {len(data)} of {end - start + 1} bytes")
                    self.bytes_downloaded += len(data)
                    return data
            except RangeNotSupported:
                raise
            # IncompleteRead (a dropped connection mid-file) is an HTTPException, not an OSError.
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise ConnectionError(f"Could not read {self.url} after {attempt} tries: {exc}") from exc
                wait = 2 ** attempt
                print(f"    network problem ({exc}); retrying in {wait} s ...")
                time.sleep(wait)
        return b""

    def _probe_size(self):
        """Total size, read from the Content-Range header of a 1-byte request."""
        request = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise RangeNotSupported(f"{self.url} does not support partial downloads")
            content_range = response.headers.get("Content-Range", "")  # "bytes 0-0/1106885499"
            if "/" not in content_range:
                raise RangeNotSupported(f"{self.url} sent no Content-Range header")
            return int(content_range.rsplit("/", 1)[1])

    # -- file interface used by zipfile ------------------------------------------------------
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.position
        n = min(n, self.size - self.position)
        if n <= 0:
            return b""
        start, end = self.position, self.position + n
        # Small reads (ZIP headers) come from a cached block, so they cost one request, not dozens.
        if n < self.block_size:
            if not (self._block_start <= start and end <= self._block_start + len(self._block)):
                self._block_start = start
                self._block = self._request(start, min(start + self.block_size, self.size) - 1)
            offset = start - self._block_start
            data = self._block[offset:offset + n]
        else:
            data = self._request(start, end - 1)
        self.position += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def open_remote_zip(url, **kwargs):
    """Open a ZIP archive on a web server. Returns (zipfile.ZipFile, RemoteFile)."""
    remote = RemoteFile(url, **kwargs)
    return zipfile.ZipFile(remote), remote
