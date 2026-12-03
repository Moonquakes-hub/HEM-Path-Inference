"""Export the original full-model weights from a TensorFlow checkpoint."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="TensorFlow checkpoint prefix without .index")
    parser.add_argument("output", type=Path, help="destination .npz")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("Choose a new .npz output file.")
    try:
        import tensorflow as tf
    except ImportError:
        parser.error("Install TensorFlow in the conversion environment.")
    reader = tf.train.load_checkpoint(args.checkpoint)
    variables = [
        key for key in reader.get_variable_to_shape_map()
        if key.startswith(("Encoder/encoder/", "Scale/Scale/", "Decoder/decoder/"))
        and key.endswith(("/kernel", "/bias"))
    ]
    if len(variables) != 38:
        parser.error(f"Expected 38 full RGB model tensors; found {len(variables)}.")
    weights = {key: reader.get_tensor(key) for key in sorted(variables)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez(output, **weights)
    print(args.output)


if __name__ == "__main__":
    main()
