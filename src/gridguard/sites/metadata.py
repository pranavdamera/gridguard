from dataclasses import dataclass

UTC_OFFSET_HOURS = -5

#: Shown wherever synthetic data is presented to a human.
SYNTHETIC_DISCLAIMER = (
    "Simulated demonstration data. Institution names and approximate locations "
    "are used for illustrative purposes. This is not measured operational data "
    "from these institutions."
)

#: Shown wherever measured data is presented to a human.
REAL_DATA_NOTE = (
    "Measured photovoltaic telemetry from NREL PVDAQ, distributed via the "
    "Open Energy Data Initiative (OEDI) data lake."
)


@dataclass(frozen=True)
class Site:
    """One monitored PV asset."""

    site_id: str
    name: str
    region: str
    data_mode: str  # "real" | "synthetic"
    latitude: float
    longitude: float
    capacity_kw: float
    elevation_m: float = 0.0
    capacity_basis: str = ""
    tilt_deg: float | None = None
    azimuth_deg: float | None = None
    source_system_id: int | None = None
    notes: str = ""

    @property
    def is_real(self) -> bool:
        return self.data_mode == "real"

    @property
    def disclaimer(self) -> str:
        """The provenance statement that must accompany this site in any UI."""
        return REAL_DATA_NOTE if self.is_real else SYNTHETIC_DISCLAIMER

    @property
    def has_mount_geometry(self) -> bool:
        """Whether tilt and azimuth are known, so a physics model can be run."""
        return self.tilt_deg is not None and self.azimuth_deg is not None
