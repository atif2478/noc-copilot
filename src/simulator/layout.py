"""Where the towers stand in the made-up city, in city blocks from the centre."""
from src.simulator.generate import TOWERS

POSITIONS = {
    "TWR001": (0, 0), "TWR003": (2, -1), "TWR005": (-2, 0), "TWR007": (1, 2), "TWR009": (-1, -2),
    "TWR002": (-4, -3), "TWR004": (4, -3), "TWR006": (4, 2), "TWR008": (-4, 3), "TWR010": (-1, 4),
}


def city():
    return [{"tower_id": tower, "area": TOWERS[tower], "x": x, "z": z}
            for tower, (x, z) in sorted(POSITIONS.items())]
