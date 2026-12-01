"""Extract typical surface reflectance spectra from the HAMSTER dataset.

HAMSTER: Hyperspectral Albedo Maps dataset with high Spatial and TEmporal Resolution
(Roccetti et al., 2024, https://doi.org/10.5194/amt-17-6025-2024). Data:
https://doi.org/10.57970/04zd8-7et52, licence CC BY 4.0.

Each daily file is a 2.6 GB global map (0.05°, 400–2500 nm in 10 nm steps). Instead
of downloading whole files, this script reads only the compressed chunks it needs,
with HTTP range requests. It needs h5py and numpy, and writes one text file per
surface to the shared data directory (``data/surface``):

    python extract_hamster.py
"""

import io
import urllib.request
from pathlib import Path

import h5py
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "surface"
URL = "https://opendata.physik.lmu.de/kXZksootPPjK6XC/DOY{:03d}.nc"

# One day in the middle of each season
DAYS = [15, 105, 196, 288]

# Regions (lat_min, lat_max, lon_min, lon_max) [deg]. Each box lies inside a single
# chunk of the files, which keeps the download small (about 80 MB per box and day).
REGIONS = {
    "vegetation": ("Amazon rainforest", (-8.0, -1.0, -70.0, -55.0)),
    "desert": ("Sahara", (25.0, 30.0, 0.0, 12.0)),
    "water": ("Atlantic Ocean", (0.0, 1.0, -25.0, -24.0)),
}


class HTTPFile(io.RawIOBase):
    """Read-only file object for a URL, using HTTP range requests and a block cache."""

    def __init__(self, url, block=4 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            start = i * self.block
            stop = min(start + self.block, self.size)
            request = urllib.request.Request(
                self.url, headers={"Range": f"bytes={start}-{stop - 1}"}
            )
            # The server reports the size of the whole file as Content-Length, so we
            # read exactly the requested number of bytes.
            with urllib.request.urlopen(request, timeout=120) as response:
                self.cache[i] = response.read(stop - start)
            if len(self.cache) > 256:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        data = bytearray()
        while len(data) < n:
            i, offset = divmod(self.pos + len(data), self.block)
            data += self._block(i)[offset : offset + n - len(data)]
        buffer[:n] = data
        self.pos += n
        return n


def regional_spectrum(h5, box):
    # Median over all valid pixels in the box
    lat, lon = h5["Latitude"][:], h5["Longitude"][:]
    i = np.where((lat >= box[0]) & (lat <= box[1]))[0]
    j = np.where((lon >= box[2]) & (lon <= box[3]))[0]
    albedo = h5["Black_Sky_Albedo"][i.min() : i.max() + 1, j.min() : j.max() + 1, :]
    albedo = albedo.reshape(-1, albedo.shape[-1])
    valid = np.all((albedo > 0.0) & (albedo <= 1.0), axis=1)
    return np.median(albedo[valid], axis=0), valid.mean()


spectra = {name: [] for name in REGIONS}
for day in DAYS:
    with h5py.File(HTTPFile(URL.format(day)), "r") as h5:
        wavelength = h5["Wavelength"][:]
        for name, (_, box) in REGIONS.items():
            spectrum, fraction = regional_spectrum(h5, box)
            spectra[name].append(spectrum)
            print(f"DOY {day:3d} {name:10s} valid pixels {100 * fraction:5.1f} %")

for name, (region, box) in REGIONS.items():
    seasons = np.array(spectra[name])
    mean = seasons.mean(axis=0)
    spread = (seasons.max(axis=0) - seasons.min(axis=0)).max()
    print(f"{name:10s} largest seasonal range {spread:.3f}")
    header = (
        f"HAMSTER black-sky albedo, {region}, lat {box[0]:g} to {box[1]:g} deg, "
        f"lon {box[2]:g} to {box[3]:g} deg\n"
        f"Median over the region, mean over DOY {', '.join(map(str, DAYS))}\n"
        "Roccetti et al. (2024), https://doi.org/10.5194/amt-17-6025-2024\n"
        "Data: https://doi.org/10.57970/04zd8-7et52, licence CC BY 4.0\n"
        "wavelength [nm]  albedo"
    )
    np.savetxt(
        OUT_DIR / f"hamster_{name}.dat",
        np.column_stack([wavelength, mean]),
        fmt=["%7.1f", "%8.5f"],
        header=header,
    )
