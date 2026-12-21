"""Bit-level file I/O utilities extracted from 52.ipynb."""


def write_bits(bits, path):
    """Pack a '0'/'1' string into bytes (8 bits per byte, padding the last byte with zeros),
    save the file to disk, and return the actual number of bits on disk.
    """
    if not bits:
        with open(path, "wb") as f:
            pass
        return 0

    pad = (-len(bits)) % 8
    if pad:
        bits = bits + ("0" * pad)

    data = bytearray(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))
    with open(path, "wb") as f:
        f.write(data)
    return len(data) * 8


def read_bits(path):
    """Read the binary file completely and return all its bits as a single '0'/'1' string."""
    with open(path, "rb") as f:
        data = f.read()
    return "".join(format(b, "08b") for b in data)
