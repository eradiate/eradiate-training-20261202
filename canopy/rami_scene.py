"""
Load RAMI scene folders and build their Mitsuba scene dictionary entries for
Eradiate's expert interface.

A scene folder holds:

* ``scene.toml``: bounds, illumination geometries, THP locations, objects
  (meshes and materials), ground material;
* ``positions.csv``: one row per instance, columns ``object``, ``x``, ``y``,
  ``z`` [m] and ``rotation`` [deg, counter-clockwise about z], RAMI frame;
* ``materials_rami.csv``: RAMI band properties, columns ``material``,
  ``band``, ``wmin``, ``wmax`` [nm], ``reflectance``, ``transmittance``;
* ``materials_spectral.csv``: spectral properties indexed by ``wavelength``
  [nm], columns ``<material>_r`` and ``<material>_t``;
* the meshes (PLY), in RAMI's orientation.

Scene folders are distributed with the training data (``data/canopy``).

Example
-------
>>> scene = RAMIScene.load("data/HET14_WCO_UND")
>>> experiment = AtmosphereExperiment(
...     surface={"type": "lambertian", "reflectance": scene.ground_reflectance()},
...     kdict=scene.kdict(padding=1),
...     kpmap=scene.kpmap(),
...     ...
... )
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import mitsuba as mi
import numpy as np
import pandas as pd
from eradiate.kernel import (
    KernelSceneParameterFlags,
    SceneParameter,
    SearchSceneParameter,
)

PROPERTIES = ("rami", "spectral", "black")
EMITTERS = ("directional", "astro_object")


@dataclass
class RAMIScene:
    """
    RAMI scene: geometry, instances and optical properties.

    Optical property sets (``properties`` arguments):

    * ``"rami"``: RAMI value of the band containing the wavelength (use the
      band centres, *e.g.* ``rami_centres``);
    * ``"spectral"``: spectral properties, interpolated at the wavelength;
    * ``"black"``: black canopy (reflectance and transmittance 0), white ground
      (reflectance 1), for gap fraction computations.

    Attributes
    ----------
    path : Path
        Scene folder.

    info : dict
        Contents of ``scene.toml``.

    positions : DataFrame
        Instance positions and rotations.

    materials_rami : DataFrame
        RAMI band properties.

    materials_spectral : DataFrame
        Spectral properties, indexed by wavelength [nm].
    """

    path: Path
    info: dict
    positions: pd.DataFrame
    materials_rami: pd.DataFrame
    materials_spectral: pd.DataFrame

    @classmethod
    def load(cls, path: str | Path) -> RAMIScene:
        """
        Load a scene folder.

        Parameters
        ----------
        path : path-like
            Folder holding ``scene.toml``, the CSV files and the meshes.

        Returns
        -------
        RAMIScene
        """
        path = Path(path)
        if not (path / "scene.toml").exists():
            raise FileNotFoundError(
                f"scene data not found in '{path}': prepare or download them first"
            )
        with open(path / "scene.toml", "rb") as f:
            info = tomllib.load(f)
        # keep_default_na: object identifiers such as "NA" (HET51) must stay strings
        positions = pd.read_csv(
            path / "positions.csv", dtype={"object": str}, keep_default_na=False
        )
        if "rotation" not in positions:
            positions["rotation"] = 0.0
        return cls(
            path=path,
            info=info,
            positions=positions,
            materials_rami=pd.read_csv(path / "materials_rami.csv"),
            materials_spectral=pd.read_csv(
                path / "materials_spectral.csv", comment="#", index_col="wavelength"
            ),
        )

    # --------------------------------------------------------------------------
    #                                  Geometry
    # --------------------------------------------------------------------------

    @property
    def id(self) -> str:
        """RAMI scene identifier."""
        return self.info["id"]

    @property
    def bounds(self) -> dict:
        """Scene bounds ``xmin``, ``xmax``, ``ymin``, ``ymax``, ``zmin``, ``zmax`` [m]."""
        return self.info["bounds"]

    @property
    def lx(self) -> float:
        """Period along x [m]."""
        return self.bounds["xmax"] - self.bounds["xmin"]

    @property
    def ly(self) -> float:
        """Period along y [m]."""
        return self.bounds["ymax"] - self.bounds["ymin"]

    @property
    def centre(self) -> np.ndarray:
        """Horizontal centre of the scene ``(x, y)`` [m]."""
        b = self.bounds
        return np.array([0.5 * (b["xmin"] + b["xmax"]), 0.5 * (b["ymin"] + b["ymax"])])

    @property
    def reference_plane(self) -> dict:
        """
        Eradiate ``rectangle`` target covering the scene at the top of canopy
        height (RAMI reference plane).
        """
        b = self.bounds
        return {
            "type": "rectangle",
            "xmin": b["xmin"],
            "xmax": b["xmax"],
            "ymin": b["ymin"],
            "ymax": b["ymax"],
            "z": b["zmax"],
        }

    @property
    def materials(self) -> list[str]:
        """Names of the canopy materials (ground excluded)."""
        return sorted(
            {c["material"] for obj in self.info["objects"] for c in obj["components"]}
        )

    def instance_transforms(self, padding: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """
        Object-to-world matrices of all instances.

        Parameters
        ----------
        padding : int, optional
            Number of copies of the scene added on each side.

        Returns
        -------
        objects : ndarray of str, shape (n,)
            Object identifier of each instance.

        matrices : ndarray, shape (n, 4, 4)
            Instance rotation about z followed by the translation to the
            instance position, shifted by a whole number of periods.
        """
        p = self.positions
        angle = np.radians(p.rotation.values)
        cos, sin = np.cos(angle), np.sin(angle)
        base = np.zeros((len(p), 4, 4))
        base[:, 0, 0], base[:, 0, 1] = cos, -sin
        base[:, 1, 0], base[:, 1, 1] = sin, cos
        base[:, 2, 2] = base[:, 3, 3] = 1.0
        base[:, :3, 3] = p[["x", "y", "z"]].values

        shifts = [
            (i * self.lx, j * self.ly)
            for i in range(-padding, padding + 1)
            for j in range(-padding, padding + 1)
        ]
        matrices = np.tile(base, (len(shifts), 1, 1))
        offsets = np.repeat(np.array(shifts), len(p), axis=0)
        matrices[:, 0, 3] += offsets[:, 0]
        matrices[:, 1, 3] += offsets[:, 1]
        return np.tile(p.object.values, len(shifts)), matrices

    def kdict(self, padding: int = 1) -> dict:
        """
        Mitsuba scene dictionary entries for the canopy.

        Parameters
        ----------
        padding : int, optional
            Number of copies of the scene added on each side to approximate a
            periodic scene: 0 for the scene alone, 1 for 3 × 3 copies, etc.

        Returns
        -------
        dict
            One ``bilambertian`` BSDF per material, one ``shapegroup`` per
            object (its meshes) and one ``instance`` per instance and copy of
            the scene. Reflectance and transmittance hold placeholder values
            that ``kpmap()`` updates.
        """
        result = {}

        for material in self.materials:
            result[f"bsdf_{material}"] = {
                "type": "bilambertian",
                "id": f"bsdf_{material}",
                "reflectance": {"type": "uniform", "value": 0.5},
                "transmittance": {"type": "uniform", "value": 0.0},
            }

        for obj in self.info["objects"]:
            group = {"type": "shapegroup", "id": f"object_{obj['id']}"}
            for k, component in enumerate(obj["components"]):
                group[f"component_{k}"] = {
                    "type": "ply",
                    "filename": str(self.path / component["mesh"]),
                    "bsdf": {"type": "ref", "id": f"bsdf_{component['material']}"},
                }
            result[f"object_{obj['id']}"] = group

        objects, matrices = self.instance_transforms(padding)
        refs = {o: {"type": "ref", "id": f"object_{o}"} for o in np.unique(objects)}
        for n, (obj, matrix) in enumerate(zip(objects, matrices, strict=True)):
            result[f"instance_{n}"] = {
                "type": "instance",
                "group": refs[obj],
                "to_world": mi.ScalarTransform4f(matrix),
            }

        return result

    # --------------------------------------------------------------------------
    #                             Optical properties
    # --------------------------------------------------------------------------

    @property
    def rami_centres(self) -> pd.Series:
        """Centre wavelength of each RAMI band [nm], indexed by band name."""
        bands = self.materials_rami.groupby("band", sort=False)[
            ["wmin", "wmax"]
        ].first()
        return bands.mean(axis=1)

    def material_param(
        self, material: str, quantity: str, properties: str
    ) -> SceneParameter:
        """
        Scene parameter updating one optical property of one material at each
        iteration of the spectral loop.

        Parameters
        ----------
        material : str
            Material name.

        quantity : {"reflectance", "transmittance"}
            Optical property.

        properties : {"rami", "spectral", "black"}
            Set of optical properties.

        Returns
        -------
        SceneParameter
        """
        if properties == "rami":
            table = self.materials_rami[self.materials_rami.material == material]

            def evaluate(ctx):
                w = ctx.si.w.m_as("nm")
                band = table[(table.wmin <= w) & (w <= table.wmax)]
                if band.empty:
                    raise ValueError(f"{w} nm is not in a RAMI band")
                return float(band[quantity].iloc[0])  # Mitsuba rejects NumPy scalars

        elif properties == "spectral":
            values = self.materials_spectral[f"{material}_{quantity[0]}"]

            def evaluate(ctx):
                w = ctx.si.w.m_as("nm")
                return float(np.interp(w, values.index, values.values))

        elif properties == "black":

            def evaluate(ctx):
                return 0.0

        else:
            raise ValueError(f"unknown properties {properties!r}")

        return SceneParameter(
            evaluate,
            KernelSceneParameterFlags.SPECTRAL,
            search=SearchSceneParameter(
                mi.BSDF, f"bsdf_{material}", f"{quantity}.value"
            ),
        )

    def kpmap(self, properties: str = "spectral") -> dict:
        """
        Scene parameter updates for the reflectance and transmittance of all
        canopy materials.

        Parameters
        ----------
        properties : {"rami", "spectral", "black"}
            Set of optical properties.

        Returns
        -------
        dict
        """
        return {
            f"bsdf_{material}.{quantity}.value": self.material_param(
                material, quantity, properties
            )
            for material in self.materials
            for quantity in ["reflectance", "transmittance"]
        }

    def ground_reflectance(self, properties: str = "spectral") -> dict:
        """
        Ground reflectance spectrum, for the ``surface`` of an experiment.

        Parameters
        ----------
        properties : {"rami", "spectral", "black"}
            Set of optical properties (``"black"`` yields a white ground).

        Returns
        -------
        dict
            Eradiate spectrum specification.
        """
        material = self.info["ground"]["material"]
        if properties == "rami":
            rami = self.materials_rami[self.materials_rami.material == material]
            return {
                "type": "interpolated",
                "wavelengths": 0.5 * (rami.wmin + rami.wmax).values,
                "values": rami.reflectance.values,
            }
        elif properties == "spectral":
            values = self.materials_spectral[f"{material}_r"]
            return {
                "type": "interpolated",
                "wavelengths": values.index.values,
                "values": values.values,
            }
        elif properties == "black":
            return {"type": "uniform", "value": 1.0}
        else:
            raise ValueError(f"unknown properties {properties!r}")

    def illumination(
        self,
        name: str | None = None,
        *,
        zenith: float | None = None,
        azimuth: float | None = None,
        emitter: str = "directional",
    ) -> dict:
        """
        Eradiate illumination specification.

        The sun position is either named (``name``) or given by its angles
        (``zenith`` and ``azimuth``), not both.

        Parameters
        ----------
        name : str, optional
            A RAMI geometry of ``scene.toml`` (*e.g.* ``"apr"``), ``"zenith"``
            (sun at zenith) or ``"sky"`` (uniform sky radiance 1, no sun).

        zenith : float, optional
            Sun zenith angle [deg], if ``name`` is not given.

        azimuth : float, optional
            Sun azimuth angle [deg], counted from North, clockwise (RAMI
            convention); default 0. Requires ``zenith``.

        emitter : {"directional", "astro_object"}, optional
            Sun emitter: ``"directional"`` (infinitely distant point source,
            invisible to cameras) or ``"astro_object"`` (disc of finite
            apparent size, visible to cameras). Not used with ``"sky"``.

        Returns
        -------
        dict
            Sun illumination with ``azimuth_convention="north_left"``, or
            constant illumination.
        """
        if emitter not in EMITTERS:
            raise ValueError(f"emitter must be one of {EMITTERS}, got {emitter!r}")

        if name is None:
            if zenith is None:
                raise ValueError("give a geometry name or a zenith angle")
            azimuth = 0.0 if azimuth is None else azimuth
        elif zenith is not None or azimuth is not None:
            raise ValueError("give a geometry name or angles, not both")
        elif name == "sky":
            if emitter != "directional":
                raise ValueError(f"emitter {emitter!r} is not used with 'sky'")
            return {"type": "constant", "radiance": 1.0}
        elif name == "zenith":
            zenith, azimuth = 0.0, 0.0
        elif name in self.info["illumination"]:
            sun = self.info["illumination"][name]
            zenith, azimuth = sun["zenith"], sun["azimuth"]
        else:
            raise ValueError(f"unknown illumination {name!r}")

        return {
            "type": emitter,
            "zenith": zenith,
            "azimuth": azimuth,
            "azimuth_convention": "north_left",
        }
