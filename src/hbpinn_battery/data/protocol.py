"""Authoritative NASA Set #5 metadata for all 34 batteries across all 9 official batches.

No battery is pre-excluded by arbitrary legacy choices. Every cell is mapped to its
official NASA experimental batch (matching the 9 README files in Set #5), while
cycle-level quality control determines waveform validity (``is_valid_discharge``)
and 2.7 V reference-capacity validity (``is_valid_capacity_obs``) objectively.
"""

from dataclasses import dataclass

RATED_CAPACITY_AH = 2.0


@dataclass(frozen=True)
class BatteryProtocol:
    """Metadata describing the laboratory batch of one NASA Set #5 cell."""

    battery_id: str
    batch_id: str
    batch_label: str
    nominal_ambient_temp_c: str
    load_profile: str
    cutoff_voltage_v: float
    notes: str = ""


NASA_SET5_PROTOCOLS: dict[str, BatteryProtocol] = {
    # Batch 1: Room temperature (24 C), 2 A CC
    "B0005": BatteryProtocol("B0005", "Batch_1", "24C | 2A CC", "24C", "CC_2A", 2.7),
    "B0006": BatteryProtocol("B0006", "Batch_1", "24C | 2A CC", "24C", "CC_2A", 2.5),
    "B0007": BatteryProtocol("B0007", "Batch_1", "24C | 2A CC", "24C", "CC_2A", 2.2),
    "B0018": BatteryProtocol("B0018", "Batch_1", "24C | 2A CC", "24C", "CC_2A", 2.5),
    # Batch 2: Room temperature (24 C), 0.05 Hz 4 A square-wave pulsed load
    "B0025": BatteryProtocol("B0025", "Batch_2", "24C | 4A Pulse", "24C", "SquareWave_4A", 2.0),
    "B0026": BatteryProtocol("B0026", "Batch_2", "24C | 4A Pulse", "24C", "SquareWave_4A", 2.2),
    "B0027": BatteryProtocol("B0027", "Batch_2", "24C | 4A Pulse", "24C", "SquareWave_4A", 2.5),
    "B0028": BatteryProtocol("B0028", "Batch_2", "24C | 4A Pulse", "24C", "SquareWave_4A", 2.7),
    # Batch 3: High ambient (43 C), 4 A CC
    "B0029": BatteryProtocol("B0029", "Batch_3", "43C | 4A CC", "43C", "CC_4A", 2.0),
    "B0030": BatteryProtocol("B0030", "Batch_3", "43C | 4A CC", "43C", "CC_4A", 2.2),
    "B0031": BatteryProtocol("B0031", "Batch_3", "43C | 4A CC", "43C", "CC_4A", 2.5),
    "B0032": BatteryProtocol("B0032", "Batch_3", "43C | 4A CC", "43C", "CC_4A", 2.7),
    # Batch 4: Room temperature (24 C), 4 A / 2 A CC (long life, 197 cycles)
    "B0033": BatteryProtocol("B0033", "Batch_4", "24C | 4A & 2A CC", "24C", "CC_4A", 2.0),
    "B0034": BatteryProtocol("B0034", "Batch_4", "24C | 4A & 2A CC", "24C", "CC_4A", 2.2),
    "B0036": BatteryProtocol("B0036", "Batch_4", "24C | 4A & 2A CC", "24C", "CC_2A", 2.7),
    # Batch 5: Multi-temperature (24 & 44 C), multi-load (1, 2, 4 A)
    "B0038": BatteryProtocol("B0038", "Batch_5", "24/44C | Multi-Load", "24/44C", "MultiLoad_1_2_4A", 2.2),
    "B0039": BatteryProtocol("B0039", "Batch_5", "24/44C | Multi-Load", "24/44C", "MultiLoad_1_2_4A", 2.5),
    "B0040": BatteryProtocol("B0040", "Batch_5", "24/44C | Multi-Load", "24/44C", "MultiLoad_1_2_4A", 2.7),
    # Batch 6: Cold ambient (4 C), multi-load (4 A & 1 A / 2 A)
    "B0041": BatteryProtocol("B0041", "Batch_6", "4C | Multi-Load", "4C", "MultiLoad_4_1A", 2.0),
    "B0042": BatteryProtocol("B0042", "Batch_6", "4C | Multi-Load", "4C", "MultiLoad_4_2_1A", 2.2),
    "B0043": BatteryProtocol("B0043", "Batch_6", "4C | Multi-Load", "4C", "MultiLoad_4_2_1A", 2.5),
    "B0044": BatteryProtocol("B0044", "Batch_6", "4C | Multi-Load", "4C", "MultiLoad_4_2_1A", 2.7),
    # Batch 7: Cold ambient (4 C), 1 A CC
    "B0045": BatteryProtocol("B0045", "Batch_7", "4C | 1A CC", "4C", "CC_1A", 2.0),
    "B0046": BatteryProtocol("B0046", "Batch_7", "4C | 1A CC", "4C", "CC_1A", 2.2),
    "B0047": BatteryProtocol("B0047", "Batch_7", "4C | 1A CC", "4C", "CC_1A", 2.5),
    "B0048": BatteryProtocol("B0048", "Batch_7", "4C | 1A CC", "4C", "CC_1A", 2.7),
    # Batch 8: Cold ambient (4 C), 2 A CC (short run; B0052 failed early)
    "B0049": BatteryProtocol("B0049", "Batch_8", "4C | 2A CC (Short)", "4C", "CC_2A", 2.0),
    "B0050": BatteryProtocol("B0050", "Batch_8", "4C | 2A CC (Short)", "4C", "CC_2A", 2.2),
    "B0051": BatteryProtocol("B0051", "Batch_8", "4C | 2A CC (Short)", "4C", "CC_2A", 2.5),
    "B0052": BatteryProtocol("B0052", "Batch_8", "4C | 2A CC (Short)", "4C", "CC_2A", 2.7),
    # Batch 9: Cold ambient (4 C), 2 A CC (extended run)
    "B0053": BatteryProtocol("B0053", "Batch_9", "4C | 2A CC (Long)", "4C", "CC_2A", 2.0),
    "B0054": BatteryProtocol("B0054", "Batch_9", "4C | 2A CC (Long)", "4C", "CC_2A", 2.2),
    "B0055": BatteryProtocol("B0055", "Batch_9", "4C | 2A CC (Long)", "4C", "CC_2A", 2.5),
    "B0056": BatteryProtocol("B0056", "Batch_9", "4C | 2A CC (Long)", "4C", "CC_2A", 2.7),
}


def get_battery_protocol(battery_id: str) -> BatteryProtocol:
    """Return official batch metadata for a NASA Set #5 cell, or an unknown fallback."""
    if battery_id in NASA_SET5_PROTOCOLS:
        return NASA_SET5_PROTOCOLS[battery_id]
    return BatteryProtocol(
        battery_id=battery_id,
        batch_id="Unknown",
        batch_label="Unknown",
        nominal_ambient_temp_c="Unknown",
        load_profile="Unknown",
        cutoff_voltage_v=float("nan"),
        notes="Unregistered battery ID",
    )


def list_protocol_groups() -> dict[str, list[str]]:
    """Return mapping from official batch_id to sorted battery IDs."""
    groups: dict[str, list[str]] = {}
    for bid, proto in sorted(NASA_SET5_PROTOCOLS.items()):
        groups.setdefault(proto.batch_id, []).append(bid)
    return groups
