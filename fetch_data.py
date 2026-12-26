"""Fetch selected CT and organ mask files from the official ZIP using byte ranges."""

import io
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip"
SIZE = 23_581_218_285
ROOT = Path("data")


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.offset = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, SIZE)[whence] + offset
        return self.offset

    def read(self, size=-1):
        size = min(SIZE - self.offset, size if size >= 0 else SIZE)
        if size <= 0:
            return b""
        # Distinct query keys prevent intermediary caches from reusing a different range.
        start = self.offset
        end = start + size - 1
        request = urllib.request.Request(
            f"{URL}?download=1&slice={start}-{end}",
            headers={"Range": f"bytes={start}-{end}"},
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{SIZE}"
                    ):
                        raise OSError(
                            "Archive server did not return the requested range."
                        )
                    data = response.read()
                if len(data) != size:
                    raise OSError("Incomplete archive range.")
                self.offset += size
                return data
            except OSError:
                if attempt == 2:
                    raise


def main():
    ROOT.mkdir(exist_ok=True)
    with zipfile.ZipFile(RangeFile()) as archive:
        scans = sorted(
            name
            for name in archive.namelist()
            if name.endswith("/ct.nii.gz")
            and name.rsplit("/", 1)[0] + "/segmentations/spleen.nii.gz"
            in archive.NameToInfo
        )
        if len(scans) < 30:
            raise ValueError("Expected at least 30 CT and spleen pairs.")
        chosen = random.Random(42).sample(scans, 30)
        entries = [
            (
                group,
                f"{scan.rsplit('/', 2)[-2]}/{name.rsplit('/', 1)[-1]}",
                archive.getinfo(name),
            )
            for i, scan in enumerate(chosen)
            for group in ["train" if i < 18 else "validation" if i < 23 else "test"]
            for name in (scan, scan.rsplit("/", 1)[0] + "/segmentations/spleen.nii.gz")
        ]

        # Each worker uses the same parsed central directory with a separate read pointer.
        def download(entry):
            group, leaf, info = entry
            dest = ROOT / group / leaf
            if dest.exists():
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Read a single local member as a standalone ZIP by reusing its parsed offset.
            import struct
            import zlib

            source = RangeFile()
            source.seek(info.header_offset)
            fields = struct.unpack("<4s5H3I2H", source.read(30))
            if fields[0] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP local header.")
            source.seek(fields[-2] + fields[-1], 1)
            payload = source.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(payload, -15)
            elif info.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Unsupported ZIP format.")
            if zlib.crc32(payload) != info.CRC:
                raise ValueError("Archive member checksum mismatch.")
            partial = dest.with_suffix(".part")
            partial.write_bytes(payload)
            partial.replace(dest)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(download, entries))
    print("Downloaded 30 CT/mask pairs in three scan-level splits.")


if __name__ == "__main__":
    main()
