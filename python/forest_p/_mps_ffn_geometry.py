"""Metal threadgroup tiling and fixed feed-forward product geometry."""

from typing import NamedTuple


class Tile(NamedTuple):
    rows: int
    cols: int
    simdgroups: int
    panel: int = 1

    def launch(self, rows, cols):
        lanes = 32 * self.simdgroups
        return {"threads": (rows // self.rows) * (cols // self.cols) * lanes, "group_size": lanes}


# The BF16 and scaled FP16 implementations use identical product geometry for this shape.
SHAPE = (4, 512, 512)
ROWS, WIDTH, HIDDEN = 2048, 512, 2048
PRODUCTS = {
    "up": (ROWS, HIDDEN, WIDTH, "nt", Tile(64, 64, 4)),
    "down": (ROWS, WIDTH, HIDDEN, "nt", Tile(32, 64, 2, 4)),
    "gate": (ROWS, HIDDEN, WIDTH, "nn", Tile(32, 64, 2, 4)),
    "input_grad": (ROWS, WIDTH, HIDDEN, "nn", Tile(32, 64, 2, 4)),
    "up_grad": (HIDDEN, WIDTH, ROWS, "tn", Tile(64, 32, 2)),
    "down_grad": (WIDTH, HIDDEN, ROWS, "tn", Tile(32, 128, 4, 4)),
}


def launch_product(library, name, left, right, output, *extra):
    rows, cols, _, _, tile = PRODUCTS[name]
    getattr(library, name)(left, right, output, *extra, **tile.launch(rows, cols))
