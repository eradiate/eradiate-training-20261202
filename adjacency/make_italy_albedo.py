# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "xarray", "netcdf4", "h5netcdf", "h5py", "pyproj"]
# ///
"""
Extract Italy from a HAMSTER daily albedo file, project it to a local
transverse Mercator grid and store the result as compressed NetCDF.

Regridding uses nearest-neighbour lookup: each target cell takes the spectrum
of the 0.05° source cell containing its centre, so spectra are never mixed.

The input is either a local file or a day of year (DOY) whose URL is looked
up in the LMU Open Data archive (https://doi.org/10.57970/04zd8-7et52).
Remote files are read with HTTP range requests: only the HDF5 chunks covering the region are
transferred (about 230 MB instead of 2.6 GB).

Usage: ``uv run make_italy_albedo.py [--doy 160 | --input PATH] [--output ...]``
"""

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyproj
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
HAMSTER_LIST_URL = "https://opendata.physik.lmu.de/04zd8-7et52/?list"

# Italy bounding box (lon_min, lat_min, lon_max, lat_max), islands included
BBOX = (6.6, 35.4, 18.6, 47.1)
LON_0 = 0.5 * (BBOX[0] + BBOX[2])
LAT_0 = 0.5 * (BBOX[1] + BBOX[3])
CRS = pyproj.CRS.from_proj4(
    f"+proj=tmerc +lat_0={LAT_0} +lon_0={LON_0} +k=1 +x_0=0 +y_0=0 "
    "+ellps=WGS84 +units=m +no_defs"
)


class HTTPRangeFile(io.RawIOBase):
    """
    Read-only, seekable file object fetching bytes from a URL with HTTP range
    requests, so that h5py can read a remote HDF5 file without downloading it.

    The LMU server answers range requests with a ``Content-Length`` header
    holding the full file size, which makes libcurl (used by netCDF-C) and
    aiohttp (used by fsspec) abort. This reader requests exactly ``n`` bytes
    and stops reading after them.

    Parameters
    ----------
    url : str
        URL of the remote file; the server must support range requests.
    """

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        self.transferred = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}
        self.pos = start[whence] + offset
        return self.pos

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        )
        with urllib.request.urlopen(req) as response:
            data = response.read(n)
        buffer[: len(data)] = data
        self.pos += len(data)
        self.transferred += len(data)
        print(
            f"\rDownloaded {self.transferred / 1e6:.1f} MB",
            end="",
            file=sys.stderr,
            flush=True,
        )
        return len(data)


def hamster_url(doy: int) -> str:
    """
    Look up the URL of the HAMSTER file for a day of year in the archive file list.

    Raises
    ------
    ValueError
        If no file matches ``doy``.
    """
    name = f"/DOY{doy:03d}.nc"
    with urllib.request.urlopen(HAMSTER_LIST_URL) as response:
        urls = response.read().decode().split()
    for url in urls:
        if url.endswith(name):
            return url
    raise ValueError(f"no HAMSTER file for DOY {doy} in {HAMSTER_LIST_URL}")


def open_source(input: str) -> xr.Dataset:
    """Open a HAMSTER file lazily from a local path or a URL."""
    if input.startswith(("http://", "https://")):
        # Buffering groups the many small HDF5 metadata reads into fewer requests
        f = io.BufferedReader(HTTPRangeFile(input), buffer_size=2**20)
        return xr.open_dataset(f, engine="h5netcdf")
    return xr.open_dataset(input)


def projected_extent(res: float) -> tuple[float, float, float, float]:
    """
    Smallest projected rectangle, snapped outward to multiples of ``res``,
    containing the geographic bounding box. Edges are densified because
    meridians and parallels are curved in transverse Mercator.

    Returns
    -------
    tuple
        ``(x_min, x_max, y_min, y_max)`` cell edge coordinates in metres.
    """
    lon_min, lat_min, lon_max, lat_max = BBOX
    t = np.linspace(0.0, 1.0, 1001)
    lon = np.concatenate(
        [lon_min + t * (lon_max - lon_min)] * 2
        + [np.full_like(t, lon_min), np.full_like(t, lon_max)]
    )
    lat = np.concatenate(
        [np.full_like(t, lat_min), np.full_like(t, lat_max)]
        + [lat_min + t * (lat_max - lat_min)] * 2
    )
    x, y = pyproj.Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(
        lon, lat
    )
    return (
        np.floor(x.min() / res) * res,
        np.ceil(x.max() / res) * res,
        np.floor(y.min() / res) * res,
        np.ceil(y.max() / res) * res,
    )


def main(input: str, output: Path, res: float) -> None:
    x_min, x_max, y_min, y_max = projected_extent(res)
    x = np.arange(x_min + 0.5 * res, x_max, res)
    y = np.arange(y_max - 0.5 * res, y_min, -res)  # north-up
    xx, yy = np.meshgrid(x, y)
    lon, lat = pyproj.Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(
        xx, yy
    )

    src = open_source(input)
    src_lon = src["Longitude"].values.astype(np.float64)
    src_lat = src["Latitude"].values.astype(np.float64)
    dlon = (src_lon[-1] - src_lon[0]) / (src_lon.size - 1)
    dlat = (src_lat[-1] - src_lat[0]) / (src_lat.size - 1)  # negative: lat descending

    # Index of the source cell containing each target centre (regular grid)
    i_lon = np.clip(np.rint((lon - src_lon[0]) / dlon).astype(int), 0, src_lon.size - 1)
    i_lat = np.clip(np.rint((lat - src_lat[0]) / dlat).astype(int), 0, src_lat.size - 1)
    assert np.all(np.abs(src_lon[i_lon] - lon) <= 0.5 * abs(dlon) + 1e-6)
    assert np.all(np.abs(src_lat[i_lat] - lat) <= 0.5 * abs(dlat) + 1e-6)

    # Load only the slab covering the target, then pick cells in memory
    lon_sl = slice(i_lon.min(), i_lon.max() + 1)
    lat_sl = slice(i_lat.min(), i_lat.max() + 1)
    slab = src["Black_Sky_Albedo"].isel(lon=lon_sl, lat=lat_sl).load()
    if input.startswith(("http://", "https://")):
        print(file=sys.stderr)  # end progress line
    albedo = slab.isel(
        lon=xr.DataArray(i_lon - lon_sl.start, dims=("y", "x")),
        lat=xr.DataArray(i_lat - lat_sl.start, dims=("y", "x")),
    )

    ds = xr.Dataset(
        {
            "albedo": albedo.transpose("y", "x", "wvl").assign_attrs(
                long_name="black-sky albedo", units="", grid_mapping="crs"
            ),
            "crs": xr.DataArray(0, attrs={"crs_wkt": CRS.to_wkt(), **CRS.to_cf()}),
        },
        coords={
            "x": ("x", x, {"standard_name": "projection_x_coordinate", "units": "m"}),
            "y": ("y", y, {"standard_name": "projection_y_coordinate", "units": "m"}),
            "wvl": (
                "wvl",
                src["Wavelength"].values,
                {"long_name": "wavelength", "units": "nm"},
            ),
            "lon": (
                ("y", "x"),
                lon,
                {"standard_name": "longitude", "units": "degree_east"},
            ),
            "lat": (
                ("y", "x"),
                lat,
                {"standard_name": "latitude", "units": "degree_north"},
            ),
        },
        attrs={
            "title": f"HAMSTER black-sky albedo, Italy, {Path(input).stem}",
            "source": src.attrs.get("description", ""),
            "regridding": "nearest neighbour (source cell containing target cell centre)",
            "resolution_m": res,
            # Cell edges, not centres
            "extent_x_min_m": x_min,
            "extent_x_max_m": x_max,
            "extent_y_min_m": y_min,
            "extent_y_max_m": y_max,
            "bbox_lon_min": BBOX[0],
            "bbox_lat_min": BBOX[1],
            "bbox_lon_max": BBOX[2],
            "bbox_lat_max": BBOX[3],
        },
    )
    encoding = {
        "albedo": {
            "zlib": True,
            "complevel": 6,
            "dtype": "float32",
            "least_significant_digit": 5,  # same as HAMSTER source
            "chunksizes": (min(256, y.size), min(256, x.size), ds.sizes["wvl"]),
        },
        "lon": {"zlib": True, "complevel": 6},
        "lat": {"zlib": True, "complevel": 6},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(output, encoding=encoding)
    print(f"Wrote {output} ({y.size} x {x.size} x {ds.sizes['wvl']})")
    print(f"Extent [m]: x [{x_min}, {x_max}], y [{y_min}, {y_max}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--doy", type=int, default=160, help="day of year, fetched from LMU archive"
    )
    source.add_argument("--input", type=Path, help="local HAMSTER file")
    parser.add_argument(
        "--output",
        type=Path,
        help="output file [default: data/surface/italy_<input stem>_tmerc.nc]",
    )
    parser.add_argument(
        "--resolution", type=float, default=5000.0, help="cell size [m]"
    )
    args = parser.parse_args()
    if args.input is not None and not args.input.is_file():
        parser.error(f"--input: no such file: {args.input}")
    stem = args.input.stem if args.input else f"DOY{args.doy:03d}"
    output = args.output or ROOT / "data" / "surface" / f"italy_{stem}_tmerc.nc"
    if output.exists():
        print(f"{output} exists, skipping")
        sys.exit(0)
    input = str(args.input) if args.input else hamster_url(args.doy)
    main(input, output, args.resolution)
